"""Time train-plm and Transformers or PEFT on identical batches. See dev/grad.md for the A100 settings."""
import argparse
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
import time


def decode_batches(raw, steps):
    import numpy as np

    if steps < 0:
        raise ValueError(f"steps must be nonnegative, got {steps}")
    if len(raw) % 4 != 0:
        raise ValueError(f"batch data length {len(raw)} is not a multiple of 4 bytes")
    words = np.frombuffer(raw, np.int32)
    decoded = []
    i = 0
    for step in range(steps):
        if i + 2 > len(words):
            raise ValueError(f"truncated batch header at step {step + 1}")
        b, length = int(words[i]), int(words[i + 1])
        if b <= 0 or length <= 0:
            raise ValueError(f"invalid batch dimensions ({b}, {length}) at step {step + 1}")
        end = i + 2 + 2 * b * length
        if end > len(words):
            raise ValueError(f"truncated batch payload at step {step + 1}")
        pair = words[i + 2:end].reshape(2, b, length)
        decoded.append((b, length, pair))
        i = end
    if i != len(words):
        raise ValueError("unexpected trailing batch data")
    return decoded


def compute_throughput(total, elapsed):
    if not math.isfinite(elapsed) or elapsed <= 0.0:
        raise ValueError(f"elapsed time must be finite and positive, got {elapsed!r}")
    return total / elapsed


def reference(args):
    os.environ.update(HF_HUB_OFFLINE="1", DISABLE_KERNEL_MAPPING="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    import torch
    from transformers import AutoModelForMaskedLM

    # Prepare pinned batches before timing. Use the same C++ standard library as
    # train-plm so std::shuffle gives the same record order.
    raw = subprocess.check_output([args.batches, args.fasta, str(args.batch), str(args.max_length), str(args.steps)])
    batches = []
    for b, _, pair in decode_batches(raw, args.steps):
        ids, labels = torch.tensor(pair, dtype=torch.long)
        mask = ids.ne(1).long()
        batches.append((int(mask.sum()) - 2 * b, int(labels.ne(-100).sum()),
                        ids.pin_memory(), mask.pin_memory(), labels.pin_memory()))

    net = AutoModelForMaskedLM.from_pretrained(args.weights, local_files_only=True, dtype=torch.float32,
                                               attn_implementation="sdpa")
    if args.model.startswith("esm2-"):
        net.esm.contact_head.requires_grad_(False)
        embedding, blocks = net.esm.embeddings, net.esm.encoder.layer
    else:
        embedding, blocks = net.esmc.embed_tokens, net.esmc.layers
    if args.lora_targets:
        from peft import PeftModel
        net = PeftModel.from_pretrained(net, Path(args.batches).with_name("adapter"),
                                        is_trainable=True, local_files_only=True)
    elif args.train_layers is not None and args.train_layers < len(blocks):
        embedding.requires_grad_(False)
        for block in blocks[:len(blocks) - args.train_layers]:
            block.requires_grad_(False)
    net.cuda().train()
    params = [p for p in net.parameters() if p.requires_grad]
    print(sum(p.numel() for p in params), "trainable parameters")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, fused=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    total = 0
    for step, (residues, targets, ids, mask, labels) in enumerate(batches, 1):
        ids, mask, labels = [t.cuda(non_blocking=True) for t in (ids, mask, labels)]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = net(ids, attention_mask=mask, labels=labels).loss
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True, error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        print(f"step {step}  residues {residues}  targets {targets}  loss {loss.item():.9g}  grad {norm.item():.7g}")
        total += residues
    elapsed = time.perf_counter() - start
    rate = compute_throughput(total, elapsed)
    print(f"trained {total} residues in {elapsed:.3f} s, {rate:.0f} residues/s")


def measure(command):
    start = time.perf_counter()
    out = subprocess.check_output(command, text=True)
    wall = time.perf_counter() - start
    m_params = re.search(r"(\d+) trainable parameters", out)
    if m_params is None:
        raise ValueError("missing trainable parameters count in output")
    params = int(m_params.group(1))
    m_rate = re.search(r"(?:^|[\s,])([^\s,]+)\s+residues/s", out)
    if m_rate is None:
        raise ValueError("missing residues/s throughput in output")
    rate_tok = m_rate.group(1)
    try:
        rate_f = float(rate_tok)
    except ValueError as exc:
        raise ValueError(f"invalid residues/s value: {rate_tok!r}") from exc
    if not math.isfinite(rate_f) or rate_f <= 0.0:
        raise ValueError(f"non-positive or non-finite residues/s: {rate_tok!r}")
    rate = int(rate_tok) if rate_tok.isdigit() else rate_f
    steps = re.findall(r"^step \d+ +residues (\d+) +targets (\d+) +loss (\S+) +grad (\S+)", out, re.M)
    if not steps:
        raise ValueError("no training steps found in output")
    for row in steps:
        for tok in row[2:]:
            try:
                val = float(tok)
            except ValueError as exc:
                raise ValueError(f"invalid step metric: {tok!r}") from exc
            if not math.isfinite(val):
                raise ValueError("nonfinite loss or gradient norm")
    return params, steps, rate, wall


def benchmark(args, tmp):
    batches = Path(tmp) / "batches"
    subprocess.run(["c++", "-O2", "-std=c++17", Path(__file__).with_name("bench_plm_batches.cpp"),
                    "-o", batches], check=True)
    native = [args.binary.resolve(), "--bf16", f"--model={args.model}", f"--weights={args.weights}", f"--fasta={args.fasta}",
              f"--batch={args.batch}", f"--max-length={args.max_length}", f"--lr={args.lr}"]
    if args.train_layers is not None:
        native.append(f"--train-layers={args.train_layers}")
    if args.lora_targets:
        # Initialise once so both implementations start from the same factors on every repeat.
        adapter = Path(tmp) / "adapter"
        subprocess.run([*native, "--steps=0", "--lora-rank=8", "--lora-alpha=16",
                        f"--lora-targets={args.lora_targets}", f"--adapter-out={adapter}"], check=True)
        native.append(f"--adapter={adapter}")
    native.append(f"--steps={args.steps}")
    other = [sys.executable, __file__, *sys.argv[1:], f"--batches={batches}"]
    commands = [("train-plm", native), ("PEFT" if args.lora_targets else "Transformers", other)]
    runs = {name: [] for name, _ in commands}
    for i in range(args.repeats):
        # Fresh processes. Alternate which runs first.
        for name, command in commands:
            runs[name].append(measure(command))
        commands.reverse()
        (p, a, _, _), (q, b, _, _) = [values[-1] for values in runs.values()]
        if p != q or len(a) != args.steps or [r[:2] for r in a] != [r[:2] for r in b]:
            raise ValueError("different trainable parameter counts, batches or target counts")
        if not math.isclose(float(a[0][2]), float(b[0][2]), rel_tol=0.02, abs_tol=0.03):
            raise ValueError(f"first losses differ: {a[0][2]} and {b[0][2]}")
        if i == 0:
            print(p, "trainable parameters,", sum(int(r[0]) for r in a), "residues,",
                  sum(int(r[1]) for r in a), "targets")
    summary = "1 run" if args.repeats == 1 else f"median of {args.repeats} runs"
    for name, results in runs.items():
        print(f"{name}  {summary}  {median(r[2] for r in results):,.0f} residues/s  "
              f"{median(r[3] for r in results):.2f} s wall")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, default=Path(__file__).with_name("train-plm"))
    p.add_argument("--model", required=True)
    p.add_argument("--weights", required=True, type=Path, help="local Transformers model directory")
    p.add_argument("--fasta", required=True, type=Path)
    p.add_argument("--train-layers", type=int)
    p.add_argument("--lora-targets", help="compare rank 8, alpha 16 adapters, e.g. q,v or all")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--lr", type=float, help="default 3e-4 for LoRA, 1e-5 otherwise")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--batches", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.lr is None:
        args.lr = 3e-4 if args.lora_targets else 1e-5
    if not math.isfinite(args.lr) or args.lr <= 0.0:
        p.error("--lr must be finite and positive")
    if min(args.batch, args.max_length, args.steps, args.repeats) < 1:
        p.error("batch, max-length, steps and repeats must be positive")
    if args.train_layers is not None and args.train_layers < 0:
        p.error("--train-layers must be nonnegative")
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.batches:
        reference(args)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            benchmark(args, tmp)

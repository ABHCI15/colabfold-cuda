"""Small masked-LM training checks. Optionally compare one update with local Transformers models."""
import argparse
import filecmp
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

SEQ = ["AGLKMNITPYCPVSGYAVPKCT", "HLFQA", "WPCSSAVIAAKNCITLGQWPXHGSAPGRKLFT" * 9,
       "LMPAPAIY", "TTTHHH"]


def run(*args, fail=None):
    p = subprocess.run([str(binary), *(str(a) for a in args)], text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    if fail is None and p.returncode:
        raise AssertionError(p.stdout)
    if fail is not None and (p.returncode == 0 or fail not in p.stdout):
        raise AssertionError(f"expected refusal containing {fail!r}, got {p.stdout}")
    return p.stdout


def read_header(path):
    with path.open("rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n)), n + 8


def read_tensor(path, key):
    header, base = read_header(path)
    start, end = header[key]["data_offsets"]
    with path.open("rb") as f:
        f.seek(base + start)
        return f.read(end - start)


def field(log, name, step=r"\d+"):
    return float(re.search(rf"^step {step} .*?\b{name} (\S+)", log, re.M)[1])


def adapters(d, common, base, other, fasta):
    args = [*common, f"--weights={base}", "--lora-rank=5", "--lora-alpha=10",
            "--train-layers=2", "--lora-dropout=0.2"]
    adapter, state = d / "adapter", d / "lora-resume"
    merged, again = d / "merged", d / "merged-again"
    log = run(*args, "--steps=2", f"--val={fasta}", "--save-every=1", f"--save={state}",
              f"--adapter-out={adapter}", f"--out={merged}")
    assert "12800 trainable parameters" in log
    weights = adapter / "adapter_model.safetensors"
    names = read_header(weights)[0].keys() - {"__metadata__"}
    expected = {f"base_model.model.esm.encoder.layer.{i}.attention.self.{q}.lora_{p}.weight"
                for i in (4, 5) for q in ("query", "value") for p in ("A", "B")}
    assert names == expected
    assert read_header(state)[0].keys() - {"__metadata__"} == {p + k for p in ("", "adam.m.", "adam.v.") for k in names}
    assert not any("adam" in k for k in read_header(merged)[0])
    for key in read_header(base)[0].keys() - {"__metadata__"}:
        changed = read_tensor(base, key) != read_tensor(merged, key)
        assert changed == ("base_model.model." + key.replace(".weight", ".lora_A.weight") in names), key

    # No FASTA or optimizer needed for merging. Only the factors change the export.
    run("--model=esm2-8m", f"--weights={base}", f"--adapter={adapter}", "--steps=0", f"--out={again}")
    assert filecmp.cmp(merged, again, shallow=False)
    # Validation turns off dropout, including after training with a nonzero rate.
    loss = r"^val step \d+ .*?loss (\S+)"
    final = float(re.findall(loss, log, re.M)[-1])
    for source in ([f"--weights={base}", f"--adapter={adapter}"], [f"--weights={merged}"]):
        val = run(*common, *source, "--steps=0", f"--val={fasta}")
        assert math.isclose(float(re.search(loss, val, re.M)[1]), final, rel_tol=2e-5)

    # The restart supplies the rank, scale, dropout, target list and block count.
    resumed = run(*common, f"--weights={base}", f"--resume={state}", "--steps=1")
    assert "LoRA  rank 5  alpha 10  dropout 0.2  targets q,v" in resumed
    uninterrupted = run(*args, "--steps=3", "--remat", "--lora-targets=v,q", f"--val={fasta}", "--eval-every=1")
    for name in ("loss", "grad"):
        assert math.isclose(field(resumed, name), field(uninterrupted, name, 3), rel_tol=3e-4)
    plain = run(*common, f"--weights={base}", "--steps=1")
    assert field(plain, "loss") == field(log, "loss")  # B starts at zero
    no_drop = run(*args, "--steps=1", "--lora-dropout=0")
    assert field(log, "grad") > 0 and not math.isclose(field(log, "grad"), field(no_drop, "grad"), rel_tol=1e-3)
    run(*args, f"--resume={state}", "--lora-alpha=9", fail="settings")
    run(*args, f"--resume={state}", f"--adapter={adapter}", fail="one of")
    run(*common, f"--weights={base}", f"--resume={d / 'resume.safetensors'}", fail="LoRA restart")
    run(*args, f"--weights={other}", f"--resume={state}", fail="base weights")
    run(*common, f"--weights={other}", f"--adapter={adapter}", fail="base weights")
    run(*common, f"--weights={base}", f"--adapter={adapter}", "--train-layers=1", fail="train-layers")
    run(*common, "--init=random", "--lora-rank=2", fail="LoRA requires")
    run(*args, "--lora-targets=gate", fail="lora-targets")
    run(*args, "--lora-targets=q,q", fail="lora-targets")
    run(*args, "--lora-rank=0", fail="LoRA rank")
    run(*args, "--lora-dropout=1", fail="lora-dropout")
    run(*args, "--train-layers=0", fail="train-layers")
    run(*args, f"--adapter-out={adapter}", fail="already exists")
    cfg = adapter / "adapter_config.json"
    settings = json.loads(cfg.read_text())
    # PEFT may include unused options as null. Explicit unsupported values must still fail.
    cfg.write_text(json.dumps(dict(settings, bias=None, lora_dropout=None)))
    val = run(*common, f"--weights={base}", f"--adapter={adapter}", "--steps=0", f"--val={fasta}")
    assert math.isclose(float(re.search(loss, val, re.M)[1]), final, rel_tol=2e-5)
    for options, error in [({"bias": "all"}, "LoRA bias"), ({"lora_dropout": 1}, "adapter dropout")]:
        cfg.write_text(json.dumps(dict(settings, **options)))
        run(*common, f"--weights={base}", f"--adapter={adapter}", fail=error)
    # PEFT can name suffixes and list layer indices rather than use full module names.
    cfg.write_text(json.dumps(dict(settings, target_modules=["query", "value"], layers_to_transform=[4, 5])))
    cont = run(*common, f"--weights={base}", f"--adapter={adapter}", "--steps=1")
    assert "12800 trainable parameters" in cont and field(cont, "grad") > 0
    cfg.write_text(json.dumps(dict(settings, target_modules=["query"], layers_to_transform=[3, 5])))
    run(*common, f"--weights={base}", f"--adapter={adapter}", fail="same targets")
    cfg.write_text(json.dumps(dict(settings, use_dora=True)))
    run(*common, f"--weights={base}", f"--adapter={adapter}", fail="use_dora")
    print("PASS  LoRA, frozen base, dropout replay, adapter export, merge, compact restart and refusals")


def smoke(d, fasta):
    common = ["--model=esm2-8m", f"--fasta={fasta}", "--batch=2", "--accumulate=2", "--fp32",
              "--max-length=18", "--seed=17", "--lr=0.0002"]
    initial, trained, ckpt = (d / (x + ".safetensors") for x in ("initial", "trained", "resume"))
    run(*common, "--init=random", "--steps=0", f"--out={initial}")
    log = run(*common, "--init=random", "--steps=2", f"--out={trained}", f"--save={ckpt}",
              "--save-every=1", f"--val={fasta}")
    assert read_header(ckpt)[0]["__metadata__"]["step"] == "2"
    assert sum(map(int, re.findall(r"^step \d+  residues (\d+)", log, re.M))) == sum(min(len(s), 18) for s in SEQ)
    assert 0 < field(log, "loss") < 10 and field(log, "grad") > 0
    assert len(re.findall("^val step ", log, re.M)) == 2
    names = read_header(trained)[0]
    assert "lm_head.decoder.weight" not in names
    embed = "esm.embeddings.word_embeddings.weight"
    first = "esm.encoder.layer.0.attention.self.query.weight"
    last = "esm.encoder.layer.5.output.dense.weight"
    for key in (embed, first, last, "lm_head.dense.weight"):
        assert read_tensor(initial, key) != read_tensor(trained, key), key
    resumed = run(*common, f"--resume={ckpt}", "--steps=1")
    assert "step 3 " in resumed
    full = run(*common, "--init=random", "--steps=3", "--remat")
    last_loss = float(re.findall(r"^step \d+ .*?loss (\S+)", full, re.M)[-1])
    assert abs(field(resumed, "loss") - last_loss) < 2e-4, (full, resumed)

    # Stop inside an epoch as well. The remaining short update must take the same
    # records, crops and masks as the uninterrupted run.
    mid = d / "mid.safetensors"
    run(*common, f"--weights={initial}", "--steps=1", f"--save={mid}")
    second = run(*common, f"--resume={mid}", "--steps=1")
    for name in ("residues", "targets", "loss", "grad"):
        assert math.isclose(field(second, name), field(log, name, 2), rel_tol=2e-4)
    mid.unlink()

    tune = d / "tune.safetensors"
    run(*common, f"--weights={trained}", "--train-layers=1", "--steps=1", f"--out={tune}", "--remat")
    for key in (embed, first):
        assert read_tensor(trained, key) == read_tensor(tune, key), key
    for key in (last, "lm_head.dense.weight"):
        assert read_tensor(trained, key) != read_tensor(tune, key), key

    # One optimizer step, split 2 + 2 + 1 with unequal numbers of targets. Updating
    # during replay must also give the same step, including both uses of the embedding.
    settings = [*common, f"--weights={trained}", "--steps=1", "--clip=0", "--warmup=2"]
    regular, streamed = d / "regular.safetensors", d / "streamed.safetensors"
    single = run(*settings, "--batch=5", "--accumulate=1", f"--save={regular}")
    split = run(*settings, "--accumulate=3")
    replay = run(*settings, "--batch=5", "--accumulate=1", "--remat", f"--save={streamed}")
    for other in (split, replay):
        assert field(single, "targets") == field(other, "targets")
        for name in ("loss", "grad"):
            assert math.isclose(field(single, name), field(other, name), rel_tol=2e-4), other
    assert field(replay, "lr") == 0.0001
    assert read_header(regular)[0].keys() == read_header(streamed)[0].keys()
    for key in (embed, first, last, "lm_head.bias"):
        for prefix in ("", "adam.m.", "adam.v."):
            a, b = [memoryview(read_tensor(path, prefix + key)).cast("f") for path in (regular, streamed)]
            assert max(abs(a[i] - b[i]) for i in range(0, len(a), max(1, len(a) // 1024))) < 2e-5, (prefix, key)
    restart = run(*common, "--batch=5", "--accumulate=1", "--clip=0", "--warmup=2", "--steps=1",
                  f"--resume={streamed}", f"--save={streamed}", "--remat")
    assert "step 2 " in restart and field(restart, "lr") == 0.0002
    assert read_header(streamed)[0]["__metadata__"]["step"] == "2"

    head = d / "head.safetensors"
    run(*common, f"--weights={trained}", "--train-layers=0", "--steps=1", f"--save={head}")
    for key in (embed, first, last):
        assert read_tensor(trained, key) == read_tensor(head, key)
        assert "adam.m." + key not in read_header(head)[0]
    assert read_tensor(trained, "lm_head.dense.weight") != read_tensor(head, "lm_head.dense.weight")
    print("PASS  accumulated loss, AdamW in backward, head-only tuning and checkpoint state")

    bad = d / "bad.fa"
    bad.write_text(">empty\n")
    run("--model=esm2-8m", f"--fasta={bad}", "--init=random", fail="empty FASTA")
    bad.write_text(">bad\nMLX*\n")
    run("--model=esm2-8m", f"--fasta={bad}", "--init=random", fail="uppercase")
    run(*common, "--init=random", "--train-layers=1", fail="train-layers")
    run(*common, "--init=random", "--batch=0", fail="--batch")
    run(*common, "--init=random", "--mask-rate=nan", fail="number")
    run(*common, "--init=random", "--bf16", fail="--bf16")
    run(*common, "--init=random", f"--weights={trained}", fail="give one")
    run(*common, "--init=random", f"--out={trained}", fail="already exists")
    run(*common, "--init=random", "--save-every=1", fail="--save")
    run(*common, "--init=random", "--oops", fail="unknown")
    run(*common, f"--weights={ckpt}", fail="unexpected tensor")
    run(*common, f"--resume={trained}", fail="settings")
    changed = d / "changed.fa"
    changed.write_text(fasta.read_text().replace("AGLK", "AGLE"))
    run(*common, f"--resume={ckpt}", f"--fasta={changed}", fail="settings")
    broken = d / "broken"
    broken.write_bytes(trained.read_bytes()[:-1])
    run(*common, f"--weights={broken}", fail="offset")
    broken.write_bytes(trained.read_bytes().replace(b'"F32"', b'"F16"', 1))
    run(*common, f"--weights={broken}", fail="expected F32")
    broken.write_bytes(trained.read_bytes())
    with broken.open("r+b") as f:
        f.seek(read_header(broken)[1])
        f.write(struct.pack("<f", float("nan")))
    run(*common, f"--weights={broken}", fail="nonfinite")

    # Exercise the same indexed format as the large models without downloading any weights.
    snapshot = d / "snapshot"
    snapshot.mkdir()
    index = {}
    for part in range(2):
        name = f"part-{part}.safetensors"
        header, data = {}, bytearray()
        for key in sorted(names.keys() - {"__metadata__"})[part::2]:
            index[key] = name
            start = len(data)
            data.extend(read_tensor(trained, key))
            header[key] = dict(names[key], data_offsets=[start, len(data)])
        h = json.dumps(header).encode()
        h += b" " * (-len(h) % 8)
        (snapshot / name).write_bytes(struct.pack("<Q", len(h)) + h + data)
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    cfg = snapshot / "config.json"
    cfg.write_text(json.dumps(dict(head_dim=None, rope_theta=None, token_dropout=None,
                                   rope_parameters=dict(rope_type=None, rope_theta=None))))
    val = run(*common, f"--weights={snapshot}", "--steps=0", f"--val={fasta}")
    loss = r"^val step \d+ .*?loss (\S+)"
    assert math.isclose(float(re.search(loss, val, re.M)[1]), float(re.findall(loss, log, re.M)[-1]), rel_tol=2e-6)
    (snapshot / "part-1.safetensors").unlink()
    run(*common, f"--weights={snapshot}", fail="cannot read")
    for key, value in [("num_attention_heads", 10), ("head_dim", 33), ("rope_theta", "10000"),
                       ("rope_parameters", []), ("token_dropout", False)]:
        cfg.write_text(json.dumps({key: value}))
        run(*common, f"--weights={snapshot}", fail=key)
    run(*common, "--init=random", f"--out={d}/missing/model.safetensors", fail="output directory")
    run(*common, "--init=random", f"--out={d}/new", f"--save={d}/new", fail="different files")
    print("PASS  ESM2 training, replay, frozen prefix, sharded weights, save/resume and refusals")
    adapters(d, common, trained, initial, fasta)


def reference(d, fasta, model, weights, bf16=False, lora=False):
    """Use the first Adam moment to compare gradients of every trained tensor."""
    # Keep an optional Transformers kernels installation from consulting the Hub.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["DISABLE_KERNEL_MAPPING"] = "1"
    import numpy as np
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForMaskedLM

    # One padded batch, cropped and corrupted independently per record. The row
    # order can differ because each example has its own attention and positions.
    # Span several attention tiles so recomputing ESM2's stored RoPE frequencies
    # from the base instead of reading them is detectable in the gradient.
    rate, seed, limit = 0.35, 11, 257
    precision = "bf16" if bf16 else "fp32"
    ckpt = d / f"{model}-{precision}.safetensors"

    def load():
        return AutoModelForMaskedLM.from_pretrained(weights, local_files_only=True, attn_implementation="eager",
                                                    dtype=torch.float32)

    extra = []
    if lora:
        from peft import PeftModel
        # Exercise both directions of the PEFT interchange. Start B away from zero
        # to make the first gradients of A, including those of the earlier block, observable.
        adapter = d / f"{model}-{precision}"
        run(f"--model={model}", f"--weights={weights}", "--steps=0", "--train-layers=2", "--lora-rank=4",
            "--lora-alpha=7", "--lora-targets=all", f"--adapter-out={adapter}")
        net = PeftModel.from_pretrained(load(), adapter, is_trainable=True)
        torch.manual_seed(7)
        with torch.no_grad():
            for name, p in net.named_parameters():
                if "lora_B" in name:
                    assert torch.count_nonzero(p) == 0
                    p.normal_(std=0.02)
        net.save_pretrained(str(adapter) + "-peft", save_embedding_layers=False)
        extra = [f"--adapter={adapter}-peft"]
    log = run(f"--model={model}", f"--fasta={fasta}", f"--weights={weights}", "--steps=1", *extra,
              f"--max-length={limit}", f"--batch={len(SEQ)}", f"--{precision}", f"--seed={seed}",
              f"--mask-rate={rate}", "--clip=0", "--lr=1e-5", f"--save={ckpt}")
    tokens = torch.ones((len(SEQ), limit + 2), dtype=torch.long, device="cuda")
    labels = torch.full_like(tokens, -100)
    for i, seq in enumerate(SEQ):
        rng = np.random.RandomState(seed + i)

        def draw(n):
            return int(rng.randint(2**32, dtype=np.uint32)) % n

        if len(seq) > limit:
            start = draw(len(seq) - limit + 1)
            seq = seq[start:start + limit]
        ids = [0] + [4 + "LAGVSERTIDPKQNFYMHWCXBUZO".index(a) for a in seq] + [2]
        pos = list(range(1, len(ids) - 1))
        for j in range(max(1, int(len(seq) * rate + 0.5))):
            a = j + draw(len(pos) - j)
            pos[j], pos[a] = pos[a], pos[j]
            p = pos[j]
            labels[i, p] = ids[p]
            which = draw(10)
            if which < 8:
                ids[p] = 32
            elif which == 8:
                ids[p] = 4 + draw(20)
        tokens[i, :len(ids)] = torch.tensor(ids, device="cuda")
    assert field(log, "targets") == (labels != -100).sum().item()
    torch.backends.cuda.matmul.allow_tf32 = False
    net = (net if lora else load()).cuda().train()
    loss = net(tokens, attention_mask=tokens.ne(1).long(), labels=labels).loss
    loss.backward()
    error = abs(loss.item() - field(log, "loss"))
    grad2, diff2 = 0, 0
    update_error = torch.zeros((), device="cuda")
    with safe_open(ckpt, framework="pt") as f:
        if model.startswith("esm2-") and not lora:
            assert "esm.rotary_emb.inv_freq" in f.keys()
            for key in ("weight", "bias"):
                name = "esm.contact_head.regression." + key
                assert torch.equal(f.get_tensor(name), net.state_dict()[name].cpu())
        written = {k[7:] for k in f.keys() if k.startswith("adam.m.")}
        for name, p in net.named_parameters():
            if p.grad is None:
                continue
            if lora:
                assert "lora_" in name
                name = name.replace(".default.weight", ".weight")
            written.remove(name)
            g = f.get_tensor("adam.m." + name).cuda() / (1 - np.float32(0.9).item())
            grad2 += p.grad.square().sum()
            diff2 += (g - p.grad).square().sum()
            # Reconstruct the first AdamW update independently of rounding in the forward.
            with torch.no_grad():
                v = f.get_tensor("adam.v." + name).cuda() / (1 - np.float32(0.999).item())
                expected = p - 1e-5 * (g / (v.sqrt() + 1e-8) + 0.01 * p)
                update_error = torch.maximum(update_error, (f.get_tensor(name).cuda() - expected).abs().max())
        assert not written, written
    rel = (diff2 / grad2).sqrt().item()
    what = model + (" LoRA" if lora else "")
    ref = "PEFT" if lora else "Transformers"
    print(f"{what} {precision} against FP32 {ref}  loss {loss.item():.8g}  delta {error:.3g}  "
          f"gradient relative RMS {rel:.3g}  AdamW max error {update_error.item():.3g}")
    assert update_error.item() < 3e-6, log
    assert error < (0.03 if bf16 else 2e-4) and rel < (0.08 if bf16 else 0.003), log
    ckpt.unlink()
    print("PASS  masked-LM forward, backward and update")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, default=Path(__file__).with_name("train-plm"))
    p.add_argument("--esmc", type=Path, help="local biohub/ESMC-300M directory")
    p.add_argument("--esm2", type=Path, help="local biohub/esm2_t6_8M_UR50D directory")
    p.add_argument("--bf16", action="store_true", help="also compare BF16 training with the FP32 reference")
    p.add_argument("--peft", action="store_true", help="also compare LoRA adapters with PEFT on the supplied models")
    args = p.parse_args()
    if args.peft and not (args.esm2 or args.esmc):
        p.error("--peft needs --esm2 or --esmc")
    binary = args.binary.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        fasta = d / "sequences.fa"
        fasta.write_text("".join(f">r{i}\n{s}\n" for i, s in enumerate(SEQ)))
        smoke(d, fasta)
        for model, weights in (("esm2-8m", args.esm2), ("esmc-300m", args.esmc)):
            if weights:
                for lora in ([False, True] if args.peft else [False]):
                    reference(d, fasta, model, weights, lora=lora)
                    if args.bf16:
                        reference(d, fasta, model, weights, bf16=True, lora=lora)

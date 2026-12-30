"""Check leave-one-out log probabilities. See dev/plm.md for the local reference snapshots."""
import argparse
from pathlib import Path
import random
import subprocess
import tempfile

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

if not __debug__:
    raise SystemExit("run this test without -O: its checks are asserts")

EXE = Path(__file__).resolve().parents[1] / "cf-plm"
MODELS = ("esmc-300m", "esmc-600m", "esmc-6b", "esm2-3b")
ALPHABET = "LAGVSERTIDPKQNFYMHWCXBUZO"
SEQ = "ACDEFGHIKLMNPQRSTVWY"


def refusals(work):
    # Invalid arguments and files must fail before a tower is fetched or uploaded.
    path = work / "head.safetensors"
    (work / "esmc.bin.zst").touch()

    def reject(reason, *flags, model="esmc-300m", head=True):
        args = [EXE, f"--model={model}", f"--weights={work}", "--sequence=ACD"]
        if head:
            args.append(f"--masked-log-probs={path}")
        r = subprocess.run([*args, *flags], cwd=work, capture_output=True)
        assert r.returncode == 1 and reason.encode() in r.stderr, (args, flags, r.stderr)

    reject("give --masked-log-probs", "--masked-log-probs=", head=False)
    reject("give --masked-log-probs", f"--masked-log-probs={path}")
    reject("--masked-log-probs", "--layer=-1")
    reject("--masked-log-probs", "--sae=missing")
    reject("--batch-tokens", "--batch-tokens=256")
    reject("--stats", "--stats")
    reject("--masked-log-probs", model="esm3-small")
    reject("--graph requires", "--graph", model="esm2-3b")
    reject("cannot read")
    path.write_bytes(b"bad")
    reject("invalid header")
    save_file({"lm_head.dense.weight": np.zeros((2, 2), np.float32)}, path)
    reject("wrong shape")
    w = np.zeros((960, 960), np.float32)
    save_file({"lm_head.dense.weight": w.astype(np.float16)}, path)
    reject("F32")
    save_file({"lm_head.dense.weight": w}, path)
    reject("missing lm_head.dense.bias")
    save_file({"lm_head.dense.weight": w, "lm_head.0.weight": w.copy()}, path)
    reject("ambiguous")
    w[0, 0] = np.nan
    save_file({"lm_head.dense.weight": w}, path)
    reject("non-finite")
    w[0, 0] = 0
    save_file({"lm_head.dense.weight": w, "lm_head.dense.bias": np.zeros(960, np.float32),
               "lm_head.layer_norm.weight": np.ones(960, np.float32), "lm_head.layer_norm.bias": np.zeros(960, np.float32),
               "lm_head.decoder.weight": np.zeros((33, 960), np.float32)}, path)
    reject("wrong shape for lm_head.decoder.weight")
    path.write_bytes(path.read_bytes()[:-1])
    reject("--masked-log-probs:")
    assert not list(work.glob("*.npy"))
    print("PASS refusals")


def alternate_head(source, dest, esm2):
    # Exercise both names for ESM2's tied projection and the older numbered ESM-C layouts.
    with safe_open(source, framework="numpy") as f:
        if esm2:
            keys = ("lm_head.decoder.weight", "esm.embeddings.word_embeddings.weight")
            src, dst = keys if keys[0] in f.keys() else keys[::-1]
            state = {k: f.get_tensor(k) for k in f.keys() if k.startswith("lm_head.") and k != src}
            state[dst] = f.get_tensor(src)
        else:
            state = {}
            for i, layer in (("0", "dense"), ("2", "layer_norm"), ("3", "decoder")):
                for field in ("weight", "bias"):
                    names = [f"lm_head.{layer}.{field}", f"lm_head.{i}.{field}", f"sequence_head.{i}.{field}"]
                    src = next(k for k in names if k in f.keys())
                    state[names[-1] if src == names[0] else names[0]] = f.get_tensor(src)
        save_file(state, dest)


def reference(args, seq):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    if args.model == "esm2-3b":
        from transformers import EsmForMaskedLM, EsmTokenizer

        tok = EsmTokenizer.from_pretrained(args.reference, local_files_only=True)
        model = EsmForMaskedLM.from_pretrained(args.reference, local_files_only=True, dtype=torch.float32).cuda()
    else:
        from esm.models.esmc import EsmcForMaskedLM, EsmcTokenizer

        tok = EsmcTokenizer()
        model = EsmcForMaskedLM.from_pretrained(args.reference, device="cuda", dtype=torch.float32,
                                               attn_implementation="sdpa", local_files_only=True)
    model.eval()
    assert all(tok.get_vocab()[aa] == i for i, aa in enumerate(ALPHABET, 4))
    with torch.inference_mode():
        inputs = tok([seq[:i] + tok.mask_token + seq[i + 1:] for i in range(len(seq))], return_tensors="pt")
        ids = inputs["input_ids"].cuda()
        i = torch.arange(len(seq), device="cuda")
        assert ids.shape == (len(seq), len(seq) + 2) and (ids[i, i + 1] == 32).all()
        logits = model(input_ids=ids).logits[i, i + 1]
        return logits.log_softmax(-1).cpu().numpy()


def check(args, work):
    esm2 = args.model == "esm2-3b"
    vocab = 33 if esm2 else 64
    cli = [EXE, f"--model={args.model}", f"--weights={args.weights.resolve()}"]
    # Equal lengths, a partial group, and a return to the initial length after scratch growth.
    seq = "".join(random.Random(42).choices(SEQ, k=63))
    records = [seq, seq[::-1], "A", SEQ * 5, seq]
    for i in (0, len(seq) // 2, len(seq) - 1):
        records.append(seq[:i] + "X" + seq[i + 1:])
    offsets = np.cumsum([0, *map(len, records)])
    with (work / "in.fa").open("w") as f:
        for i, s in enumerate(records):
            print(f">r{i} description", s, sep="\n", file=f)

    def run(prefix, *flags, head=args.head):
        subprocess.run([*cli, f"--masked-log-probs={head.resolve()}", *flags, f"--out={prefix}"], cwd=work, check=True)
        assert not (work / f"{prefix}_embeddings.npy").exists()
        y = np.load(work / f"{prefix}_masked_log_probs.npy")
        assert y.dtype == np.float32 and np.isfinite(y).all()
        np.testing.assert_allclose(np.exp(y).sum(1), 1, rtol=2e-6)
        return y

    y = run("batch", "--fasta=in.fa")
    assert y.shape == (offsets[-1], vocab)
    actual = np.load(work / "batch_offsets.npy")
    assert actual.dtype == np.int64 and np.array_equal(actual, offsets)
    assert (work / "batch_ids.txt").read_text().splitlines() == [f"r{i}" for i in range(len(records))]
    first = y[:len(seq)]
    np.testing.assert_array_equal(first, y[offsets[4]:offsets[5]])
    for j, i in enumerate((0, len(seq) // 2, len(seq) - 1), 5):
        # The residue we replaced cannot affect its own masked prediction.
        np.testing.assert_array_equal(first[i], y[offsets[j] + i])
    single = run("single", f"--sequence={seq}")
    np.testing.assert_array_equal(first, single)
    alternate_head(args.head, work / "alt.safetensors", esm2)
    np.testing.assert_array_equal(first, run("alt", f"--sequence={seq}", head=work / "alt.safetensors"))
    if not esm2:
        np.testing.assert_array_equal(y, run("graph", "--fasta=in.fa", "--graph"))
        np.testing.assert_array_equal(first, run("single_graph", f"--sequence={seq}", "--graph"))
    print("PASS", args.model, "masking, FASTA and output shape", y.shape)
    if args.reference:
        # Match the same int8 mode across devices, including GPUs that otherwise use FP8.
        if not esm2:
            first = run("int8", f"--sequence={seq}", "--no-fp8")
        ref = reference(args, seq)
        assert ref.shape == first.shape and np.isfinite(ref).all()
        # Compare residue log probabilities and the complete distributions.
        mae = np.abs(first[:, 4:24] - ref[:, 4:24]).mean()
        tv = np.abs(np.exp(first) - np.exp(ref)).sum(1).mean() / 2
        print(f"{args.model} mean absolute log probability error {mae:.5f}, mean total variation {tv:.5f}")
        assert mae < 0.02 and tv < 0.01, (mae, tv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refusals-only", action="store_true")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--reference", type=Path, help="local FP32 masked-LM snapshot")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        refusals(work)
        if not args.refusals_only:
            if not all((args.model, args.weights, args.head)):
                parser.error("give --model, --weights and --head or --refusals-only")
            check(args, work)


if __name__ == "__main__":
    main()

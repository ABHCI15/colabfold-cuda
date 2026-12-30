"""Pure-CPU regression tests for dev/tools/export_mfold.py: non-finite guard, <f4 endianness, and staged rollback."""
import builtins
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import export_mfold as em


def make_tiny_checkpoint(root, dtype=np.float32):
    ckpt = root / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    L, C, I, HD, HQ, HKV = 1, 4, 8, 2, 2, 1

    vocab = {}
    idx = 0
    for token in em.FRAME.values():
        vocab[token] = idx
        idx += 1
    for three in em.AA.values():
        vocab[f"<{three}>"] = idx
        idx += 1
    for p in range(4):
        vocab[f"<p{p}>"] = idx
        idx += 1
    V = len(vocab)

    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "tie_word_embeddings": False,
        "layer_types": ["full_attention"],
        "num_hidden_layers": L,
        "hidden_size": C,
        "intermediate_size": I,
        "head_dim": HD,
        "num_attention_heads": HQ,
        "num_key_value_heads": HKV,
        "vocab_size": V,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
    }
    (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (ckpt / "tokenizer.json").write_text(
        json.dumps({"model": {"type": "WordLevel", "vocab": vocab}}),
        encoding="utf-8",
    )
    (ckpt / "model.safetensors").write_bytes(b"placeholder")

    rng = np.random.default_rng(7)
    def arr(shape):
        return rng.standard_normal(shape).astype(dtype)

    tensors = {
        "model.embed_tokens.weight": arr((V, C)),
        "model.norm.weight": arr((C,)),
        "lm_head.weight": arr((V, C)),
        "model.layers.0.input_layernorm.weight": arr((C,)),
        "model.layers.0.self_attn.q_proj.weight": arr((HQ * HD, C)),
        "model.layers.0.self_attn.k_proj.weight": arr((HKV * HD, C)),
        "model.layers.0.self_attn.v_proj.weight": arr((HKV * HD, C)),
        "model.layers.0.self_attn.q_norm.weight": arr((HD,)),
        "model.layers.0.self_attn.k_norm.weight": arr((HD,)),
        "model.layers.0.self_attn.o_proj.weight": arr((C, HQ * HD)),
        "model.layers.0.post_attention_layernorm.weight": arr((C,)),
        "model.layers.0.mlp.gate_proj.weight": arr((I, C)),
        "model.layers.0.mlp.up_proj.weight": arr((I, C)),
        "model.layers.0.mlp.down_proj.weight": arr((C, I)),
    }
    return ckpt, tensors


class ExportMfoldAtomicTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _run_main(self, out_dir, ckpt, tensors):
        reader = types.SimpleNamespace(load_file=lambda _path: tensors)
        with mock.patch.dict(sys.modules, {"safetensors.numpy": reader}):
            em.main([str(out_dir), f"--weights={ckpt}"])

    def test_valid_export_emits_little_endian_f4_even_from_big_endian_inputs(self):
        ckpt_le, tensors_le = make_tiny_checkpoint(self.tmp / "le", dtype="<f4")
        tensors_be = {k: v.astype(">f4") for k, v in tensors_le.items()}
        ckpt_be, _ = make_tiny_checkpoint(self.tmp / "be", dtype=">f4")

        out_le = self.tmp / "out_le"
        out_be = self.tmp / "out_be"
        self._run_main(out_le, ckpt_le, tensors_le)
        self._run_main(out_be, ckpt_be, tensors_be)

        bin_le = (out_le / "model.bin").read_bytes()
        bin_be = (out_be / "model.bin").read_bytes()
        idx_le = (out_le / "model.idx").read_text(encoding="utf-8")
        idx_be = (out_be / "model.idx").read_text(encoding="utf-8")

        self.assertEqual(bin_le, bin_be)
        self.assertEqual(idx_le, idx_be)
        # First tensor is f/mfold/embed: verify explicit little-endian float32 bytes.
        embed = tensors_le["model.embed_tokens.weight"].ravel()
        expected_prefix = struct.pack(f"<{embed.size}f", *embed.tolist())
        self.assertEqual(bin_be[: len(expected_prefix)], expected_prefix)
        self.assertFalse((out_be / "model.bin.part").exists())
        self.assertFalse((out_be / "model.idx.part").exists())

    def test_rejects_nonfinite_tensors_without_touching_existing_outputs_or_leaking_parts(self):
        for label, bad_val in (("nan", np.nan), ("posinf", np.inf), ("neginf", -np.inf)):
            with self.subTest(bad=label):
                ckpt, tensors = make_tiny_checkpoint(self.tmp / f"bad_{label}")
                tensors["model.layers.0.self_attn.q_proj.weight"][0, 0] = bad_val
                out_dir = self.tmp / f"out_{label}"
                out_dir.mkdir()
                (out_dir / "model.bin").write_bytes(b"OLD_BIN")
                (out_dir / "model.idx").write_text("OLD_IDX\n", encoding="utf-8")

                with self.assertRaisesRegex(ValueError, "non-finite"):
                    self._run_main(out_dir, ckpt, tensors)

                self.assertEqual((out_dir / "model.bin").read_bytes(), b"OLD_BIN")
                self.assertEqual((out_dir / "model.idx").read_text(encoding="utf-8"), "OLD_IDX\n")
                self.assertFalse((out_dir / "model.bin.part").exists())
                self.assertFalse((out_dir / "model.idx.part").exists())

    def test_idx_write_failure_preserves_existing_bin_and_idx_and_cleans_parts(self):
        ckpt, tensors = make_tiny_checkpoint(self.tmp / "atomic")
        out_dir = self.tmp / "out_atomic"
        out_dir.mkdir()
        (out_dir / "model.bin").write_bytes(b"OLD_BIN")
        (out_dir / "model.idx").write_text("OLD_IDX\n", encoding="utf-8")

        real_open = builtins.open

        def fail_on_idx_part(file, *args, **kwargs):
            if str(file).endswith("model.idx.part"):
                raise OSError("simulated idx write failure")
            return real_open(file, *args, **kwargs)

        with mock.patch("builtins.open", side_effect=fail_on_idx_part):
            with self.assertRaisesRegex(OSError, "simulated idx write failure"):
                self._run_main(out_dir, ckpt, tensors)

        # Neither model.bin nor model.idx may be modified, and no .part files may remain.
        self.assertEqual((out_dir / "model.bin").read_bytes(), b"OLD_BIN")
        self.assertEqual((out_dir / "model.idx").read_text(encoding="utf-8"), "OLD_IDX\n")
        self.assertFalse((out_dir / "model.bin.part").exists())
        self.assertFalse((out_dir / "model.idx.part").exists())

    def test_bin_write_failure_cleans_up_part_file(self):
        ckpt, tensors = make_tiny_checkpoint(self.tmp / "binfail")
        out_dir = self.tmp / "out_binfail"
        out_dir.mkdir()
        (out_dir / "model.bin").write_bytes(b"OLD_BIN")
        (out_dir / "model.idx").write_text("OLD_IDX\n", encoding="utf-8")

        real_open = builtins.open

        class FailingWriter:
            def __init__(self, inner):
                self._inner = inner
                self._writes = 0

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, *exc):
                return self._inner.__exit__(*exc)

            def tell(self):
                return self._inner.tell()

            def write(self, data):
                self._writes += 1
                if self._writes >= 2:
                    raise OSError("simulated bin write failure")
                return self._inner.write(data)

        def fail_mid_bin(file, *args, **kwargs):
            fh = real_open(file, *args, **kwargs)
            if str(file).endswith("model.bin.part"):
                return FailingWriter(fh)
            return fh

        with mock.patch("builtins.open", side_effect=fail_mid_bin):
            with self.assertRaisesRegex(OSError, "simulated bin write failure"):
                self._run_main(out_dir, ckpt, tensors)

        self.assertEqual((out_dir / "model.bin").read_bytes(), b"OLD_BIN")
        self.assertEqual((out_dir / "model.idx").read_text(encoding="utf-8"), "OLD_IDX\n")
        self.assertFalse((out_dir / "model.bin.part").exists())
        self.assertFalse((out_dir / "model.idx.part").exists())

    def test_write_export_converts_big_endian_and_rejects_f32_overflow(self):
        out_dir = self.tmp / "direct_be"
        be_arr = np.array([1.25, -2.5, 0.5], dtype=">f4")
        em.write_export(str(out_dir), [("f/mfold/test", be_arr)], {"layers": 1})
        self.assertEqual(
            (out_dir / "model.bin").read_bytes(),
            struct.pack("<3f", 1.25, -2.5, 0.5),
        )

        out_ovf = self.tmp / "direct_ovf"
        ovf = np.array([1e300], dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            em.write_export(str(out_ovf), [("f/mfold/ovf", ovf)], {"layers": 1})
        self.assertFalse((out_ovf / "model.bin").exists())
        self.assertFalse((out_ovf / "model.bin.part").exists())

    def test_second_rename_failure_restores_prior_valid_export(self):
        out_dir = self.tmp / "prior_rename_fail"
        old_arr = np.array([1.0, 2.0, 3.0], dtype="<f4")
        em.write_export(str(out_dir), [("f/mfold/old", old_arr)], {"layers": 1})
        old_bin = (out_dir / "model.bin").read_bytes()
        old_idx = (out_dir / "model.idx").read_text(encoding="utf-8")

        real_replace = os.replace

        def fail_idx_replace(src, dst):
            if str(src).endswith("model.idx.part"):
                raise OSError("simulated idx rename failure")
            return real_replace(src, dst)

        new_arr = np.array([9.0, 8.0, 7.0, 6.0], dtype="<f4")
        with mock.patch("os.replace", side_effect=fail_idx_replace):
            with self.assertRaisesRegex(OSError, "simulated idx rename failure"):
                em.write_export(str(out_dir), [("f/mfold/new", new_arr)], {"layers": 2})

        self.assertEqual((out_dir / "model.bin").read_bytes(), old_bin)
        self.assertEqual((out_dir / "model.idx").read_text(encoding="utf-8"), old_idx)
        self.assertFalse((out_dir / "model.bin.part").exists())
        self.assertFalse((out_dir / "model.idx.part").exists())
        self.assertFalse((out_dir / "model.bin.prev").exists())

    def test_second_rename_failure_in_fresh_dir_leaves_no_published_files(self):
        out_dir = self.tmp / "fresh_rename_fail"
        real_replace = os.replace

        def fail_idx_replace(src, dst):
            if str(src).endswith("model.idx.part"):
                raise OSError("simulated fresh idx rename failure")
            return real_replace(src, dst)

        new_arr = np.array([4.0, 5.0], dtype="<f4")
        with mock.patch("os.replace", side_effect=fail_idx_replace):
            with self.assertRaisesRegex(OSError, "simulated fresh idx rename failure"):
                em.write_export(str(out_dir), [("f/mfold/new", new_arr)], {"layers": 1})

        self.assertFalse((out_dir / "model.bin").exists())
        self.assertFalse((out_dir / "model.idx").exists())
        self.assertFalse((out_dir / "model.bin.part").exists())
        self.assertFalse((out_dir / "model.idx.part").exists())
        self.assertFalse((out_dir / "model.bin.prev").exists())


if __name__ == "__main__":
    unittest.main()

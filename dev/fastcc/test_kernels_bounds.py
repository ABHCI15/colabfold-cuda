"""Pure-CPU ELF bounds and fail-closed regression tests for dev/fastcc/kernels.py."""
import importlib.util
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent


def load_mod():
    spec = importlib.util.spec_from_file_location("fastcc_kernels_bounds_under_test", HERE / "kernels.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_elf64(sh_entries, payload_body=b"", *, shentsize=64, shoff=None, hdr_num=None, hdr_strx=None):
    buf = bytearray(64)
    buf[0:4] = b"\x7fELF"
    buf.extend(payload_body)
    actual_shoff = len(buf) if shoff is None else shoff
    for entry in sh_entries:
        raw = struct.pack("<IIQQQQIIQQ", *entry)
        buf.extend(raw)
        if shentsize > 64:
            buf.extend(b"\0" * (shentsize - 64))
    struct.pack_into("<Q", buf, 40, actual_shoff)
    struct.pack_into(
        "<HHH",
        buf,
        58,
        shentsize,
        len(sh_entries) if hdr_num is None else hdr_num,
        (len(sh_entries) - 1) if hdr_strx is None else hdr_strx,
    )
    return bytes(buf)


class FastccKernelsBoundsTests(unittest.TestCase):
    def test_parse_cubin_rejects_truncated_and_oob_elf_tables(self):
        mod = load_mod()

        # Truncated ELF header (< 64 bytes) or bad magic.
        for bad in (b"", b"\x7fELF" + b"\0" * 10, b"XXXX" + b"\0" * 60):
            with self.subTest(case="bad_header", n=len(bad)), self.assertRaises(ValueError):
                mod.parse_cubin(bad)

        # Invalid section header entry size (< 64) even if table lies within buffer.
        small_ent = bytearray(128)
        small_ent[0:4] = b"\x7fELF"
        struct.pack_into("<Q", small_ent, 40, 64)
        struct.pack_into("<HHH", small_ent, 58, 32, 1, 0)
        with self.assertRaises(ValueError):
            mod.parse_cubin(bytes(small_ent))

        # Section header table extends past EOF.
        oob_sht = build_elf64([(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)], hdr_num=5, hdr_strx=0)
        with self.assertRaises(ValueError):
            mod.parse_cubin(oob_sht)

        # strx out of range.
        bad_strx = build_elf64([(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)], hdr_strx=3)
        with self.assertRaises(ValueError):
            mod.parse_cubin(bad_strx)

        # shstrtab offset + size extends past EOF.
        oob_shstr = build_elf64([
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            (0, 3, 0, 0, 64, 4096, 0, 0, 1, 0),
        ], payload_body=b"\0.shstrtab\0")
        with self.assertRaises(ValueError):
            mod.parse_cubin(oob_shstr)

        # Section name offset points outside shstrtab into trailing NULs in the file.
        shstr_bytes = b"\0.shstrtab\0"
        body = shstr_bytes + b".text.evil\0"
        oob_name = build_elf64([
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            (len(shstr_bytes), 1, 0, 0, 64, 4, 0, 0, 1, 0),
            (1, 3, 0, 0, 64, len(shstr_bytes), 0, 0, 1, 0),
        ], payload_body=body)
        with self.assertRaises(ValueError):
            mod.parse_cubin(oob_name)

        # Unterminated section name inside shstrtab (NUL exists only after shstrtab).
        unterm_shstr = b"\0.text.foo"
        unterm_body = unterm_shstr + b"\0"
        unterm_elf = build_elf64([
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            (1, 1, 0, 0, 64, 4, 0, 0, 1, 0),
            (0, 3, 0, 0, 64, len(unterm_shstr), 0, 0, 1, 0),
        ], payload_body=unterm_body)
        with self.assertRaises(ValueError):
            mod.parse_cubin(unterm_elf)

        # Hashed .text.* section payload extends past EOF (previously silently hashed truncated/empty slice).
        shstr_ok = b"\0.text.k\0.shstrtab\0"
        oob_text = build_elf64([
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            (1, 1, 0, 0, 64 + len(shstr_ok), 99999, 0, 0, 1, 0),
            (9, 3, 0, 0, 64, len(shstr_ok), 0, 0, 1, 0),
        ], payload_body=shstr_ok + b"\x01\x02\x03\x04")
        with self.assertRaises(ValueError):
            mod.parse_cubin(oob_text)

    def test_kernels_fails_closed_on_corrupt_non_elf_cubin(self):
        mod = load_mod()

        def fake_cuobjdump(cmd, cwd=None, **kw):
            (Path(cwd) / "prog.1.sm_89.cubin").write_bytes(b"CORRUPT_NOT_ELF")
            return subprocess.CompletedProcess(cmd, 0)

        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "a.bin"
            exe.write_bytes(b"a")
            with mock.patch.object(mod.subprocess, "run", side_effect=fake_cuobjdump):
                with self.assertRaisesRegex(ValueError, "corrupt non-ELF cubin"):
                    mod.kernels(str(exe))


if __name__ == "__main__":
    unittest.main()

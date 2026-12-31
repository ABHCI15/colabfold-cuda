#!/usr/bin/env python3
"""Check the Hopper16 sparse and dense three-issuer schedules on the host."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from check_hopper16_masks import excerpt
from host_cxx import compiler_command, compiler_flags

HERE = Path(__file__).resolve().parent
COMBINED = " else if (pTid == 0) {"
FENCE = 'asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");'
INIT_FENCE = 'asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");'


def producer_body(source):
    start = "    if (use3w) {\n      if (pTid == 0) {"
    end = "\n    }" + COMBINED
    producer = excerpt(source, start, end).removesuffix(COMBINED)
    if producer.count(FENCE) != 2:
        raise ValueError("expected one shared-memory fence per bias and K/V issuer")
    producer = producer.replace(FENCE, "trace(Fence, slot(empty + s));")
    unpacked = excerpt(producer, 'asm volatile("cp.async.bulk.tensor.4d.', ': "memory");')
    return producer.replace(unpacked, 'assert(!"fixture uses packed K/V");')


def barrier_init(source):
    start = "  if (tid == 0) {\n    for (int s = 0; s < NST; ++s) { barInit(full + s,"
    section = excerpt(source, start, "\n  }")
    if section.count(INIT_FENCE) != 1:
        raise ValueError("expected one initialization fence")
    return section.replace(INIT_FENCE, "trace(InitFence);")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1], help="source checkout to test")
    parser.add_argument("--sanitize", default="", help="optional C++ sanitizers such as undefined")
    args = parser.parse_args()
    src = args.repo / "af3/src"
    try:
        kernel = (src / "flash90_4x4_16_tu.cu").read_text()
        common = (src / "flash90_kern.cuh").read_text()
        barriers = barrier_init(kernel)
        producer = producer_body(kernel)
        tiles = excerpt(common, "constexpr int BQ =", ";")
        bias_bytes = excerpt(common, "constexpr int BIAS_B =", ";")
        layout = excerpt(kernel, "#if LF_BILINEAR_QK_D16\ntemplate <bool IS_P8, bool APPROX, bool GATED, int DQK = 32>", "\n};")
        offsets = [excerpt(kernel, f"constexpr uint32_t {name} =", ";") for name in ("K_ROW_B", "V_OFF_B")]
        compiler = compiler_command()
    except (OSError, ValueError) as error:
        parser.error(str(error))

    flags = compiler_flags(compiler)
    if args.sanitize:
        flags += [f"-fsanitize={args.sanitize}", "-fno-sanitize-recover=all"]
    with tempfile.TemporaryDirectory(prefix="hopper16-three-issuer-") as directory:
        work = Path(directory)
        (work / "barrier_init.inc").write_text(barriers + "\n")
        (work / "three_issuer.inc").write_text(producer + "\n")
        (work / "smem_layout.inc").write_text("\n".join((tiles, bias_bytes, layout, "")))
        (work / "kv_offsets.inc").write_text("\n".join(offsets) + "\n")
        for enabled in (0, 1):
            binary = work / f"three_issuer_{enabled}"
            subprocess.run([*compiler, *flags, "-std=c++17", "-O2", f"-I{work}",
                            f"-DLF_BILINEAR_QK_D16={enabled}",
                            str(HERE / "hopper16_three_issuer_cases.cpp"), "-o", str(binary)],
                           check=True, timeout=45)
            subprocess.run([str(binary)], check=True, timeout=20)


if __name__ == "__main__":
    main()

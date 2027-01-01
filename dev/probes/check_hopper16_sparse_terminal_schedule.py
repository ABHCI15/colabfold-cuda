#!/usr/bin/env python3
"""Check the Hopper16 sparse key-count to consumer terminal-stage handoff."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from check_hopper16_masks import compiler_command, compiler_flags, excerpt

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1], help="source checkout to test")
    parser.add_argument("--sanitize", default="", help="optional C++ sanitizers such as undefined")
    args = parser.parse_args()
    try:
        source = (args.repo / "af3/src/flash90_4x4_16_tu.cu").read_text()
        producer = excerpt(source, "        uint64_t spRem = 0ull;\n        uint32_t spCount = 0;",
                           "*reinterpret_cast<volatile uint32_t*>(spMeta) = spCount;")
        width = excerpt(source, "  constexpr int LAST_W =", ";")
        trip = excerpt(source, "        STEP3_16_BS(0, true, 64, false, true, 64, false);", "#undef STEP3_16_BS")
        quad = excerpt(source, "      STEP4_16_QWG(0, true, 64, false, true, 64, false);", "#undef STEP4_16_QWG")
        compiler = compiler_command()
    except (OSError, ValueError) as error:
        parser.error(str(error))

    flags = compiler_flags(compiler)
    if args.sanitize:
        flags += [f"-fsanitize={args.sanitize}", "-fno-sanitize-recover=all"]
    with tempfile.TemporaryDirectory(prefix="hopper16-terminal-schedule-") as directory:
        work = Path(directory)
        (work / "producer.inc").write_text(producer + "\n        }\n")
        (work / "triplet.inc").write_text(width + "\n" + trip + "\n")
        (work / "quad.inc").write_text(width + "\n" + quad + "\n")
        binary = work / "terminal_schedule"
        subprocess.run([*compiler, *flags, "-std=c++17", "-O2", f"-I{work}",
                        str(HERE / "hopper16_sparse_terminal_schedule_cases.cpp"), "-o", str(binary)],
                       check=True, timeout=45)
        subprocess.run([str(binary)], check=True, timeout=20)


if __name__ == "__main__":
    main()

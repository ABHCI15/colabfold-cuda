"""CPU check of cf-mfold's --weights= reading: a blank value is refused, not folded against the default checkpoint.

main()'s own flag loop and its weights resolution are taken out of mfold/src/mfold.cu and compiled for the host (as
test_qk_launch.py takes the launch arithmetic), with cpp/featurise's real run_flags.h and weights_dir.h. Nothing
past the weights check runs, so no card is needed.

    python3 mfold/test_weights_flag.py
"""
from pathlib import Path
import os
import subprocess
import tempfile


def host_source(root):
    src = (root / "mfold/src/mfold.cu").read_text(encoding="utf-8")
    at = src.index("static std::string defaultWeights() {")
    default_weights = src[at:src.index("\n}\n", at) + 3]
    main = src[src.index("int main(int argc, char** argv) {"):]
    # the flag loop, then (past the --probe/--ids arm, which needs a card) everything up to the weights being read
    parse = main[:main.index("  std::vector<int> want, pos;")]
    at = main.index("  if (seqArg.empty() && fasta.empty() && batch.empty())")
    resolve = main[at:main.index("#if LF_MFOLD_FAST\n  if (fastBf16Enabled()) {")]
    assert "--weights=" in parse and "weights = defaultWeights();" in resolve and "/model.idx" in resolve
    featurise = (root / "cpp/featurise").as_posix()
    return f"""
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>
#include "{featurise}/run_flags.h"
#include "{featurise}/weights_dir.h"
#define LF_MFOLD_FAST 0
#define LF_MFOLD_BATCH_MAX 8
static bool FAST;
static const char* USAGE = "usage\\n";
static const int RING = 2000, MIN_SEP = 6;
// (processSettings' one step that touches --weights=: the old spellings rewritten, af3/src/common.cuh)
static void processSettings(int& argc, char** argv) {{ lf::canonicalWeightsArgs(argc, argv); }}
static std::vector<int> readSequence(const std::string& s) {{ return std::vector<int>(s.size()); }}
static std::string readFasta(const std::string&, std::string&) {{ return ""; }}
static std::vector<std::pair<std::string, std::string>> readFastaAll(const std::string&) {{ return {{}}; }}
{default_weights}
{parse}
{resolve}
  printf("LOAD %s\\n", weights.c_str());      // (where M.load(weights) stands)
  return 0;
}}
"""


def test_weights_flag():
    root = Path(__file__).resolve().parents[1]
    if not (root / "cpp/featurise/run_flags.h").exists():
        raise SystemExit("cpp/ is not checked out: git submodule update --init")
    cpp = host_source(root)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = os.path.realpath(tmp)
        env = dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp)
        Path(tmp, "check.cpp").write_text(cpp, encoding="utf-8")
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O1", "-w", "check.cpp", "-o", "check"],
                       cwd=tmp, env=env, check=True)
        # the default checkpoint beside the binary, and another the user names
        for d in ("weights/mfold", "custom"):
            os.makedirs(os.path.join(tmp, d))
            Path(tmp, d, "model.idx").write_text("m meta/layers 1\n", encoding="utf-8")
        custom = os.path.join(tmp, "custom")

        def run(*flags):
            return subprocess.run([os.path.join(tmp, "check"), "--seq=AAAAAAAA", *flags], cwd=tmp, env=env,
                                  capture_output=True, text=True)

        # the controls: no flag reads the default, a named directory is read
        r = run()
        assert r.returncode == 0 and r.stdout.strip().endswith("weights/mfold"), (r.returncode, r.stdout, r.stderr)
        r = run("--weights=" + custom)
        assert r.returncode == 0 and r.stdout.strip() == "LOAD " + custom, (r.returncode, r.stdout, r.stderr)
        r = run("--weights=" + os.path.join(tmp, "absent"))
        assert r.returncode == 1 and "no MarinFold weights" in r.stderr, (r.returncode, r.stdout, r.stderr)
        # a blank value (an unset shell variable, say) names no checkpoint: refused, never the default's contacts
        for blank in ("--weights=", "--bundle=", "--int8="):
            r = run(blank)
            assert "LOAD" not in r.stdout, (
                f"{blank} (blank) was accepted and the fold went on to load {r.stdout.strip()[5:]!r}: rc={r.returncode}")
            assert r.returncode == 1 and "--weights" in r.stderr, (blank, r.returncode, r.stderr)
    print("PASS: cf-mfold reads the default weights only when --weights= is absent; a blank --weights= is refused.")


if __name__ == "__main__":
    test_weights_flag()

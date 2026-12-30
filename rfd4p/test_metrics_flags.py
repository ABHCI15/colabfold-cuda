"""CPU check of cf-rfd4p's --metrics= and --refold reading: neither is accepted and then ignored.

The metrics are written only `if (!o.metrics.empty())`, and the refold sits inside that block, so a blank
`--metrics=` and a `--refold` without `--metrics=` each used to write a design, skip what was asked for and exit 0.
foldMain and jobMain are taken out of rfd4p/src/rfd4p.cu and compiled for the host with cpp/featurise's real
run_flags.h and weights_dir.h; the featuriser and the fold itself are stand-ins that say they were reached, so the
test also holds a --job= to being refused BEFORE the featuriser runs. No card is needed.

    python3 rfd4p/test_metrics_flags.py
"""
from pathlib import Path
import os
import subprocess
import tempfile


def host_source(root):
    src = (root / "rfd4p/src/rfd4p.cu").read_text(encoding="utf-8")
    at = src.index("struct Opts {")
    opts = src[at:src.index("\n};", at) + 3]
    at = src.index("static bool designsFlag(")
    fold = src[at:src.index("}  // namespace", at)]
    job = src[src.index("int jobMain(int argc, char** argv) {"):src.index("\nint main(int argc, char** argv) {")]
    assert "int foldMain(int argc, char** argv) {" in fold and "return run(o);" in fold
    # what makes the two flags inert when accepted: one test of o.metrics around the metrics AND the refold
    gen = src[src.index("int generate(const Opts& o, const rfd4p::Dims& d, rfd4p::Trunk& t) {"):at]
    block = gen[gen.index("    if (!o.metrics.empty()) {"):]
    block = block[:block.index("\n    }\n") + 7]
    assert "numbered(o.metrics, design)" in block and "if (!o.refold.empty() && r.pass) {" in block
    assert gen.count("o.refold") == block.count("o.refold") and gen.count("o.metrics") == block.count("o.metrics")
    featurise = (root / "cpp/featurise").as_posix()
    return f"""
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "{featurise}/run_flags.h"
#include "{featurise}/weights_dir.h"
namespace rfd4p {{ namespace featurise {{ int run(int, char**) {{ puts("FEATURISE"); fflush(stdout); return 0; }} }} }}
namespace lf {{
inline void setCcdCacheDir(const std::string&) {{}}
namespace fetch {{
struct Model {{ std::vector<std::string> dirs; }};
inline std::string home() {{ return "."; }}
inline Model model(const std::string&, const char*) {{ return {{{{"."}}}}; }}
}}
}}
{opts}
static int run(const Opts& o) {{
  printf("FOLD metrics=[%s] refold=[%s]\\n", o.metrics.c_str(), o.refold.c_str());
  return 0;
}}
{fold}
{job}
int main(int argc, char** argv) {{      // (main's own dispatch)
  for (int i = 1; i < argc; ++i)
    if (!strncmp(argv[i], "--job=", 6)) return jobMain(argc, argv);
  return foldMain(argc, argv);
}}
"""


def test_metrics_flags():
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
        os.makedirs(os.path.join(tmp, "w"))
        Path(tmp, "w", "model.idx").write_text("m meta/layers 1\n", encoding="utf-8")     # (a float32 export)
        Path(tmp, "job.json").write_text("{}\n", encoding="utf-8")
        routes = {"fold": ["in", "--weights=w"], "job": ["--job=job.json", "--weights=w", "--work-dir=work"]}

        def run(route, *flags):
            return subprocess.run([os.path.join(tmp, "check"), *routes[route], *flags], cwd=tmp, env=env,
                                  capture_output=True, text=True)

        failed = []
        for route in routes:
            # the controls: what is asked for reaches the fold
            for flags, want in (((), "FOLD metrics=[] refold=[]"),
                                (("--metrics=m.json",), "FOLD metrics=[m.json] refold=[]"),
                                (("--metrics=m.json", "--refold"), "FOLD metrics=[m.json] refold=[af3]"),
                                (("--refold=af2", "--metrics=m.json"), "FOLD metrics=[m.json] refold=[af2]")):
                r = run(route, *flags)
                assert r.returncode == 0 and r.stdout.splitlines()[-1] == want, (route, flags, r.returncode, r.stdout, r.stderr)
                assert ("FEATURISE" in r.stdout) == (route == "job"), (route, flags, r.stdout)
            # accepted and then ignored: refused, and for a job before the featuriser has run
            for flags, name in ((("--metrics=",), "--metrics"), (("--refold",), "--refold"),
                                (("--refold=af2",), "--refold"), (("--refold", "--metrics="), "--metrics")):
                r = run(route, *flags)
                if "FOLD" in r.stdout:
                    failed.append(f"{route} route, {' '.join(flags)}: accepted, rc={r.returncode}, and the fold was "
                                  f"reached with nothing to do for it ({' '.join(r.stdout.split())})")
                elif not (r.returncode == 1 and name in r.stderr and "FEATURISE" not in r.stdout):
                    failed.append(f"{route} route, {' '.join(flags)}: rc={r.returncode} {r.stdout!r} {r.stderr!r}")
        assert not failed, "\n" + "\n".join(failed)
    print("PASS: cf-rfd4p refuses a blank --metrics= and a --refold without --metrics=, on both routes, before any work.")


if __name__ == "__main__":
    test_metrics_flags()

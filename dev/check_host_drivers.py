#!/usr/bin/env python3
"""No kernel body stands in a file whose device pass is empty.

af3.cu, trunk_driver_tu.cu, af2.cu, ef2.cu, msap.cu, bioemu2.cu and rfd4p.cu give the device compiler an empty file. A kernel with a body
there still compiles and links, and its launch then finds no code on the card. Preprocesses each file as the host compiler sees it and names them.
    python3 dev/check_host_drivers.py [tree]      exit 1 if there is one. Needs g++ and CUDA's headers (CUDA_HOME)"""
import os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

root = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), ".."))
cuda = next((d for d in (os.environ.get("CUDA_HOME"), "/usr/local/cuda", "/usr") if d and os.path.exists(d + "/include/cuda_runtime.h")), None)
if not cuda: sys.exit("no CUDA headers: set CUDA_HOME")
INC = [] if cuda == "/usr" else [f"-I{cuda}/include"]
CXX = os.environ.get("CXX", "g++")
FLAGS = ("-std=c++17 -E -x c++ -D__CUDACC__ -D__NVCC__ -D__CUDACC_VER_MAJOR__=12 -D__CUDACC_VER_MINOR__=8 -D__CUDACC_VER_BUILD__=93 "
         "-DCUDA_API_PER_THREAD_DEFAULT_STREAM=1 -include cuda_runtime.h").split()


def files():
    for p in ("af3", "af2", "ef2", "msap", "bioemu2", "rfd4p", "plm", "mfold"):
        d = os.path.join(root, p, "src")
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else ():
            head = open(os.path.join(d, f), errors="replace").read(4000) if f.endswith(".cu") else ""
            if re.search(r"^#\s*if defined\(__CUDA_ARCH__\) && LF_KSHARD == 0|^#\s*ifndef __CUDA_ARCH__\n#define LF_KSHARD", head, re.M): yield p, f


def bodies(pf):
    p, f = pf
    r = subprocess.run([CXX, *FLAGS, *(["-DLF_AF2_ONLY=1"] if p == "af2" else []), *INC, f"src/{f}"], cwd=os.path.join(root, p),
                       capture_output=True, text=True, errors="replace")
    if r.returncode: return f"{p}/src/{f}", None, r.stderr[-400:]
    t = re.sub(r"^#.*$", "", r.stdout, flags=re.M); out = []
    for m in re.finditer(r"__attribute__\(\(global\)\)|__location__\(global\)|__attribute__\(\(__global__\)\)", t):
        i, depth = m.end(), 0
        while i < len(t):      # the first { or ; outside brackets ends the signature
            c = t[i]
            if c in "([": depth += 1
            elif c in ")]": depth -= 1
            elif depth == 0 and c in "{;": break
            i += 1
        if i < len(t) and t[i] == "{":
            s = t[m.end():i]; depth = 0; e = len(s) - 1      # back from the last ) to its (: the name stands before it
            while e >= 0:
                depth += (s[e] == ")") - (s[e] == "(")
                if s[e] == "(" and depth == 0: break
                e -= 1
            n = re.findall(r"([A-Za-z_]\w*)\s*$", s[:max(e, 0)])
            out.append(n[0] if n else "?")
    return f"{p}/src/{f}", out, len(re.findall(r"__attribute__\(\(global\)\)|__location__\(global\)", t))


bad = 0; L = list(files())
with ThreadPoolExecutor(4) as ex:
    for f, k, n in ex.map(bodies, L):
        if k is None: print(f"{f}: does not preprocess: {n}"); bad += 1; continue
        bad += len(k); print(f"{f}: {n} kernels, {len(k)} with a body" + (": " + ", ".join(k[:20]) if k else ""))
print(f"{len(L)} files, {bad} kernels that would have no code"); sys.exit(bool(bad) or not L)

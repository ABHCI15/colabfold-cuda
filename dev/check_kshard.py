#!/usr/bin/env python3
"""Every kernel that a split driver reads has one owner (af3/src/kshard.h).

The seven split drivers compile in six or seven files each, and all of them read the same headers. A kernel whose body stands there
without `#if LF_OWN(n)` is compiled in every one of them, or fails to link. Walks each driver's includes and names such kernels.
    python3 dev/check_kshard.py [tree]        exit 1 if there is one
A new kernel in a shared header is written as
    __global__ void myKernelK(...)
    #if LF_OWN(3)
    { ... }
    #else
    ;
    #endif
with any n from 1 to 5; 0 for the driver itself (a sixth part where LF_ZERO_PART
is defined). A kernel that reads LF_DT_OFF, which the driver sets on the card, takes `#if LF_OWN_DIFF`."""
import os, re, sys

root = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), ".."))
DRIVERS = [f"{p}/src/{p}.cu" for p in ("af3", "af2", "ef2", "bioemu2", "rfd4p", "plm", "msap")]
# AF3's driver no longer includes diffusion.cuh or sampler.cuh directly.
DRIVERS.append("af3/src/diffusion_driver_tu.cu")


def blank(t):   # comments blanked, every offset kept
    return re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m[0]), t, flags=re.S)


def owned(b):   # the lines that stand behind a condition on the part
    out, stack = [], []
    for l in b.split("\n"):
        m = re.match(r"\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", l)
        if m:
            if m[1].startswith("if"): stack.append("LF_KSHARD" in m[2] or "LF_OWN" in m[2] or "LF_DIFF" in m[2])
            elif m[1] == "endif" and stack: stack.pop()
        out.append(any(stack))
    return out


def wrong_offset_owner(text):
    # Part zero can be a worker. Only the diffusion owner sees the driver's
    # device copy of LF_DT_OFF. Include both loads and the sampler's writes.
    if "LF_DT_OFF" not in text: return
    stack = []
    for n, line in enumerate(blank(text).splitlines(), 1):
        directive = re.match(r"\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", line)
        if directive:
            op, cond = directive.groups()
            if op in ("elif", "else", "endif") and stack: stack.pop()
            if op != "endif": stack.append(op in ("if", "elif") and cond.strip() == "LF_OWN_DIFF")
            continue
        if "LF_DT_OFF" not in line or any(stack): continue
        line = re.sub(r'"(?:\\.|[^"\\])*"', '', line)
        if not re.search(r"\bLF_DT_OFF\b", line): continue
        if re.search(r"\b__device__\b[^;{}]*\bLF_DT_OFF\s*\[\s*2\s*\]\s*;", line): continue
        if re.search(r"\bcuda(?:MemcpyToSymbol(?:Async)?|GetSymbolAddress)\s*\([^;]*\bLF_DT_OFF\b", line): continue
        yield n


def unguarded(text):
    b = blank(text); own = owned(b)
    for m in re.finditer(r"__global__", b):
        if re.search(r"\bstatic\b[^;{}]*$", b[max(0, m.start() - 300):m.start()]) or re.match(r"\s*(void\s+)?static\b", b[m.end():]): continue
        d, i, name = 0, m.end(), None
        while i < len(b):
            c = b[i]
            if c == "(":
                if d == 0:
                    w = re.search(r"(\w+)\s*$", b[m.end():i])
                    if w and not w[1].startswith("__"): name = w[1]
                d += 1
            elif c == ")": d -= 1
            elif d == 0 and c in ";{#": break
            elif d == 0 and b.startswith("LF_PROBE", i): name = None; break      # (an empty kernel of kshard.h's)
            i += 1
        if i >= len(b) or not name or b[i] == ";": continue
        rest = b[i:]
        if rest[0] == "#" and re.match(r"#\s*if\s+(LF_OWN|LF_DIFF_OWN|LF_OWN_DIFF)|#\s*if\s+defined\(LF_KSHARD\)|#\s*if\s+!defined\(LF_KSHARD\)", rest): continue
        if rest[0] == "#":      # another condition first: its opening brace must be behind an owner
            j = rest.find("{"); k = rest.find(";")
            if "LF_OWN" in rest[:max(j, 0)] or (0 <= k < j): continue
        if own[b.count("\n", 0, m.start())]: continue      # the whole definition stands behind an owner
        yield text.count("\n", 0, m.start()) + 1, name


bad = []; offsets = []; seen = set()
for d in DRIVERS:
    todo = [os.path.join(root, d)]; own = set()
    while todo:
        f = os.path.normpath(todo.pop())
        if f in own or not os.path.exists(f): continue
        own.add(f); t = open(f, errors="replace").read()
        b = blank(t); own_line = owned(b)
        for m in re.finditer(r'(?m)^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', b):
            if own_line[b.count("\n", 0, m.start())] and not f.endswith("/kshard.h"): continue
            inc = m[1]
            todo += [os.path.join(p, inc) for p in (os.path.dirname(f), os.path.join(root, "af3/src")) if os.path.exists(os.path.join(p, inc))][:1]
    for f in own - seen:
        seen.add(f)
        source = open(f, errors="replace").read()
        for line, name in unguarded(source): bad.append((os.path.relpath(f, root), line, name))
        for line in wrong_offset_owner(source): offsets.append((os.path.relpath(f, root), line))
for f, line, name in sorted(bad): print(f"{f}:{line}: {name} has no owner (af3/src/kshard.h)")
for f, line in sorted(offsets): print(f"{f}:{line}: LF_DT_OFF needs #if LF_OWN_DIFF (af3/src/kshard.h)")
print(f"{len(seen)} files, {len(bad)} kernels without an owner"); sys.exit(bool(bad or offsets))

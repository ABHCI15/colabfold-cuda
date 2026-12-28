#!/usr/bin/env python3
"""Find the unbraced `if constexpr` / `else` bodies that can make nvcc delete the code after them. Needs no GPU.

CUDA 12.8 to 13.5 compile this, with A false, as though the second loop were not there, and say nothing:

    if constexpr (A)
      for (...) { ... }
    #pragma unroll
    for (...) ...            // gone

It takes three things: the branch is discarded; its body is an unbraced loop or switch holding a {...} block (or an
unbraced `if` around one); and the next statement is a loop opened by an unroll pragma (`unroll`, `unroll N` or
`nounroll`). CUDA 12.2 and 12.3 do not need the third: after an `if constexpr` body, not an `else`, they delete ANY next
statement, `y[0] = x[0];` too. 12.4 to 12.6 delete nothing. (760 small variants, PTX with and without braces, #774.) A
pragma on the discarded body itself changes nothing. Braces round the body cure it. This reports the first two, whatever
follows today, since the next edit may add the third.

    python3 dev/check_if_constexpr.py                 the ports' sources; exits 1 if it finds one
    python3 dev/check_if_constexpr.py --self-test     the scanner on small cases
    python3 dev/check_if_constexpr.py --nvcc=nvcc     does this compiler do it? (compiles to PTX)
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORTS = ("af2", "af3", "ef2", "bioemu2", "rfd4p", "msap", "mfold", "plm", "omm", "grad")


def blank(text):
    """Comments, strings and character literals as spaces, so that every offset stays."""
    pattern = (
        r'//[^\n]*|/\*.*?\*/'
        r'|R"([^\s()\\]{0,16})\(.*?\)\1"'
        r'|"(?:\\.|[^"\\\n])*"'
        r'|(?:(?<![0-9A-Za-z_])|\b(?:u8|[uUL]))\'(?:\\.|[^\'\\\n])+\''
    )
    return re.sub(pattern, lambda m: re.sub(r"[^\n]", " ", m[0]), text, flags=re.S)


def at_bol(t, i):
    """Whether only horizontal white space precedes i on its line."""
    bol = t.rfind("\n", 0, i) + 1
    return t[bol:i].strip() == ""


def skip(t, i):
    """Past white space and preprocessor directive lines."""
    while i < len(t):
        if t[i].isspace():
            i += 1
        elif t[i] == "#" and at_bol(t, i):
            while i < len(t):
                end = t.find("\n", i)
                if end < 0:
                    return len(t)
                cont = t[i:end].rstrip("\r").endswith("\\")
                i = end + 1
                if not cont:
                    break
        else:
            break
    return i


def closing(t, i):
    """Past the bracket that closes the one at i."""
    depth = 0
    while i < len(t):
        depth += (t[i] in "([{") - (t[i] in ")]}")
        i += 1
        if depth == 0:
            break
    return i


def word(t, i):
    m = re.compile(r"[A-Za-z_]\w*").match(t, i)
    return m[0] if m else ""


def head(t, i):
    """Past `for (...)`, `if constexpr (...)` and the like."""
    return closing(t, t.index("(", i))


def statement(t, i):
    """Past the statement at i."""
    i = skip(t, i)
    if i >= len(t) or t[i] == "}":
        return i
    if t[i] == "{":
        return closing(t, i)
    w = word(t, i)
    if w in ("for", "while", "switch"):
        return statement(t, head(t, i))
    if w == "if":
        end = statement(t, head(t, i))
        after = skip(t, end)
        return statement(t, after + 4) if word(t, after) == "else" else end
    if w == "do":
        i = statement(t, i + 2)
    while i < len(t) and t[i] not in ";}":
        i = closing(t, i) if t[i] in "([{" else i + 1
    return i + 1 if i < len(t) and t[i] == ";" else i


def risky(t, i):
    """Is the body at i unbraced, and a loop or switch with a block in it (or an `if` round one)?"""
    i = skip(t, i)
    w = word(t, i)
    if w in ("for", "while", "switch", "do"):
        return "{" in t[i:statement(t, i)]
    if w == "if" and "constexpr" not in t[i:t.index("(", i)]:
        body = head(t, i)
        if risky(t, body):
            return True
        after = skip(t, statement(t, body))
        return word(t, after) == "else" and risky(t, after + 4)
    return False


def find(text):
    t, lines = blank(text), []
    for m in re.finditer(r"\bif\s+constexpr\b", t):
        body = head(t, m.start())
        if risky(t, body):
            lines.append(t.count("\n", 0, skip(t, body)) + 1)
        after = skip(t, statement(t, body))
        if word(t, after) == "else" and risky(t, after + 4):
            lines.append(t.count("\n", 0, skip(t, after + 4)) + 1)
    return sorted(set(lines))


def self_test():
    loop, after = "for (;;) { f(); }", "\n#pragma unroll\nfor (;;) g();"
    bad = ["if constexpr (A)\n" + loop + after, "if constexpr (A) { f(); } else\n#pragma unroll\n" + loop + after,
           "if constexpr (A) { } else if constexpr (B)\n" + loop, "if constexpr (A) for (;;)\nfor (;;) { f(); }",
           "if constexpr (A) if (x) " + loop, "if constexpr (A) switch (x) { default: f(); }",
           "if constexpr (A) if (x) f(); else " + loop,
           "if constexpr (A) do { f(); } while (0);" + after,
           "if constexpr (A)\n#ifdef FOO\n" + loop + "\n#endif\n",
           "#if X\nif constexpr (A) { f(); } else\n#endif\n#pragma unroll 1\n" + loop,
           "char q = '\"'; if constexpr (A)\n" + loop,
           "int n = 1'000; if constexpr (A)\n" + loop + " // don't"]
    good = ["if constexpr (A) { " + loop + " }" + after, "if constexpr (A) f();" + after, "if constexpr (A) for (;;) f();",
            "if constexpr (A) { f(); } else { " + loop + " }", "if (x) " + loop + after,
            "// if constexpr (A)\n" + loop, "if constexpr (A) { } else if constexpr (B) { " + loop + " }",
            "if constexpr (A) do f(); while (0);",
            "if constexpr (A) { f(); }\n#else\n" + loop + "\n#endif\n",
            "const char* s = R\"(if constexpr (A) for (;;) { f(); })\";",
            "char b = '{'; if constexpr (A) { " + loop + " }"]
    wrong = [s for s in bad if len(find(s)) != 1] + [s for s in good if find(s)]
    for s in wrong:
        print("wrong on:\n" + s)
    print("self-test: %d of %d right" % (len(bad) + len(good) - len(wrong), len(bad) + len(good)))
    return bool(wrong)


KERNEL = """template <bool A> __global__ void probeK(float* y, const float* x) {
  if constexpr (A) %s
    for (int i = 0; i < 4; ++i) { y[i + 8] = 1.f; }
  %s
#pragma unroll
  for (int i = 0; i < 4; ++i) y[i] = x[i];
}
void launch(float* y, const float* x) { probeK<false><<<1, 1>>>(y, x); }
"""


def ask_compiler(nvcc):
    stores = []
    with tempfile.TemporaryDirectory() as d:
        for braces in (("{", "}"), ("", "")):
            src, ptx = Path(d) / "probe.cu", Path(d) / "probe.ptx"
            src.write_text(KERNEL % braces)
            subprocess.run([nvcc, "-std=c++17", "-ptx", str(src), "-o", str(ptx)], check=True)
            stores.append(ptx.read_text().count("st.global"))
    print("stores: %d braced, %d unbraced - this nvcc %s" % (stores[0], stores[1],
          "deletes the loop" if stores[1] < stores[0] else "keeps the loop"))


def main():
    for a in sys.argv[1:]:
        if a == "--self-test":
            return self_test()
        if a.startswith("--nvcc="):
            return ask_compiler(a[7:])
        sys.exit("unknown argument " + a)
    files = sorted(f for p in PORTS for e in ("*.cu", "*.cuh", "*.h") for f in (ROOT / p).rglob(e))
    hits = [(f, n) for f in files for n in find(f.read_text(errors="replace"))]
    for f, n in hits:
        print("%s:%d: brace this body: nvcc can delete the code that follows it" % (f.relative_to(ROOT), n))
    print("%d files, %d to brace" % (len(files), len(hits)))
    return bool(hits)


if __name__ == "__main__":
    sys.exit(main())

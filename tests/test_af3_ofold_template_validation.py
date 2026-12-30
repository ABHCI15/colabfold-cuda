"""Verify that a malformed OFold template file fails the JOB and not the SERVER (cf-af3 --family=ofold --serve).

Drives tests/af3_ofold_template_validation_test.cpp on the host, with no nvcc and no GPU:

    python3 tests/test_af3_ofold_template_validation.py

af3/src/ofold.cuh cannot be included off a GPU, so this cuts the definitions the test names (ROOTS) out of the
sources as they stand, with every definition of those files they refer to, into one generated include. Nothing is
copied by hand: the test compiles ofoldOutputs, graph80::ofoldOutputsFromContact, loadOfoldPdbTemplate, writeOfoldPdb,
Json, lfFailJob and lfExit themselves, so a later change to any of them is what the test runs.

CXX and CXXFLAGS override the compiler and its flags (the checks hold with -DNDEBUG and without the sanitizers).
Exit 0: every check held. Exit 1: a check failed. Exit 2: the test could not be built - never a skip.
"""
from pathlib import Path
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

SOURCES = ("af3/src/common.cuh", "af3/src/ofold_net.cuh", "af3/src/ofold.cuh", "af3/src/ofold_graph80.cuh")
ROOTS = ("lfdone", "lfExit", "JobFailure", "lfFailJob",
         "ofoldOutputs", "ofoldOutputsFromContact", "loadOfoldPdbTemplate", "writeOfoldPdb")
HOST_HEADERS = ("cpp/structure.h", "cpp/featurise/json.h", "cpp/featurise/ptm.h")
DEFAULT_FLAGS = "-std=c++17 -O2 -fsanitize=address,undefined"

FUNCTION = re.compile(r"^(?:\[\[noreturn\]\] )?(?:static )?(?:inline|constexpr) [^;{(=]*?\b(\w+)\s*\(")
STRUCT = re.compile(r"^struct (\w+)\b[^;(]*$|^struct (\w+)\b[^;(]*\{")
CONSTANT = re.compile(r"^(?:inline )?constexpr [^;{(]*=")
ONE_LINE_NAMESPACE = re.compile(r"^namespace (\w+) \{.*\}\s*$")
OPEN_NAMESPACE = re.compile(r"\bnamespace\s+(\w+)\s*$")


def setup_error(message: str):
    print(f"af3_ofold_template_validation: CANNOT RUN (a setup error, not a verdict on the code): {message}", file=sys.stderr)
    raise SystemExit(2)


def tokens(text: str, start: int = 0):
    """(offset, char) for every character of code after start: comments, strings and character literals left out."""
    i, n = start, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
        elif c == '"' and i > 0 and text[i - 1] == "R":
            close = ")" + text[i + 1:text.index("(", i)] + '"'
            i = text.index(close, i) + len(close)
        elif c in "\"'":
            if c == "'" and i > 0 and text[i - 1].isalnum() and i + 1 < n and text[i + 1].isalnum() and text[i + 2:i + 3] != "'":
                i += 1                      # (a digit separator, 1'000)
                continue
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
        else:
            yield i, c
            i += 1


def definition_end(text: str, start: int) -> int:
    """One past a definition that starts at start: its ';', or its closing brace and a ';' that follows it."""
    depth = paren = 0
    for i, c in tokens(text, start):
        if c == "(":
            paren += 1
        elif c == ")":
            paren -= 1
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                tail = re.match(r"\s*;", text[i + 1:])
                return i + 1 + (tail.end() if tail else 0)
        elif c == ";" and depth == 0 and paren == 0:
            return i + 1
    raise ValueError("unterminated definition")


def namespaces_by_line(text: str) -> list:
    """The namespaces open at the start of each line."""
    starts = [0] + [m.end() for m in re.finditer("\n", text)]
    out, stack, depth, line, last = [()] * len(starts), [], 0, 0, 0
    for i, c in tokens(text):
        while line + 1 < len(starts) and starts[line + 1] <= i:
            line += 1
            out[line] = tuple(name for name, _ in stack)
        if c == "{":
            m = OPEN_NAMESPACE.search(text[last:i].rstrip())
            if m:
                stack.append((m.group(1), depth))
            depth += 1
            last = i + 1
        elif c == "}":
            depth -= 1
            if stack and stack[-1][1] == depth:
                stack.pop()
            last = i + 1
        elif c == ";":
            last = i + 1
    for rest in range(line + 1, len(starts)):
        out[rest] = tuple(name for name, _ in stack)
    return out


def index_definitions(root: Path):
    """Every definition that starts in column 0 of SOURCES: dicts of names, kind, file, line, namespaces and text."""
    defs = []
    for order, rel in enumerate(SOURCES):
        path = root / rel
        if not path.is_file():
            setup_error(f"{rel} is missing")
        text = path.read_text()
        spaces = namespaces_by_line(text)
        offset = 0
        lines = text.split("\n")
        for number, line in enumerate(lines):
            start = offset
            offset += len(line) + 1
            names, kind = (), None
            if m := ONE_LINE_NAMESPACE.match(line):
                names, kind = (m.group(1),), "name"
            elif m := STRUCT.match(line):
                names, kind = (m.group(1) or m.group(2),), "name"
            elif m := FUNCTION.match(line):
                names, kind = (m.group(1),), "call"
            elif CONSTANT.match(line):
                kind = "name"
            if kind is None:
                continue
            try:
                end = definition_end(text, start)
            except ValueError:
                continue
            body = text[start:end]
            if not names:                                    # (constexpr int WQ = 32, WK = 128, NTOK = 72;)
                head = body.split("{")[0]
                names = tuple(re.findall(r"\b(\w+)(?:\[[^\]]*\])?\s*=", head))
            if number and lines[number - 1].startswith("template"):
                start -= len(lines[number - 1]) + 1
                body = text[start:end]
                number -= 1
            defs.append({"names": names, "kind": kind, "file": rel, "order": (order, start), "line": number + 1,
                         "namespaces": spaces[number], "text": body})
    return defs


def closure(defs):
    """ROOTS and, transitively, every indexed definition their text calls (a function) or names (anything else)."""
    by_name = {}
    for d in defs:
        for name in d["names"]:
            by_name.setdefault(name, []).append(d)
    missing = [r for r in ROOTS if r not in by_name]
    if missing:
        setup_error("no definition of " + ", ".join(missing) + " in " + ", ".join(SOURCES) +
                    " (was it renamed or moved? update ROOTS and the test with it)")
    taken, queue = [], [d for r in ROOTS for d in by_name[r]]
    while queue:
        d = queue.pop()
        if any(d is t for t in taken):
            continue
        taken.append(d)
        code = "".join(c for _, c in tokens(d["text"]))
        for name, candidates in by_name.items():
            pattern = rf"\b{name}\s*\(" if candidates[0]["kind"] == "call" else rf"\b{name}\b"
            if re.search(pattern, code):
                queue.extend(candidates)
    return sorted(taken, key=lambda d: d["order"])


def write_extract(root: Path, out: Path):
    parts = ["// GENERATED by tests/test_af3_ofold_template_validation.py from the sources named in each #line. Do not edit.\n"]
    names = []
    for d in closure(index_definitions(root)):
        opened = "".join(f"namespace {n} {{ " for n in d["namespaces"])
        parts.append(f'{opened}\n#line {d["line"]} "{d["file"]}"\n{d["text"]}\n{"}" * len(d["namespaces"])}\n')
        names.append("::".join(d["namespaces"] + (d["names"][0],)))
    out.write_text("".join(parts))
    return names


def main():
    root = Path(__file__).resolve().parents[1]
    for header in HOST_HEADERS:
        if not (root / header).is_file():
            setup_error(f"{header} is missing: cpp/ is not checked out (git submodule update --init cpp)")
    compiler = os.environ.get("CXX") or "c++"
    if not shutil.which(compiler):
        setup_error(f"no C++ compiler ({compiler}); set CXX")
    flags = shlex.split(os.environ.get("CXXFLAGS", DEFAULT_FLAGS))
    with tempfile.TemporaryDirectory(prefix="af3_ofold_template_validation_") as tmp:
        build = Path(tmp)
        names = write_extract(root, build / "af3_ofold_template_extract.inc")
        binary = build / "af3_ofold_template_validation_test"
        command = [compiler, *flags, f"-I{build}", f"-I{root}", str(root / "tests/af3_ofold_template_validation_test.cpp"),
                   "-o", str(binary)]
        print("extracted: " + ", ".join(names), flush=True)
        print("compile: " + " ".join(shlex.quote(c) for c in command), flush=True)
        built = subprocess.run(command, cwd=root)
        if built.returncode != 0:
            setup_error("the test did not compile (above). If the sources gained a definition this cut does not see - "
                        "a global, a macro, a template - teach index_definitions about it")
        ran = subprocess.run([str(binary)], cwd=root, timeout=600)
    if ran.returncode != 0:
        print(f"af3_ofold_template_validation: FAILED (the test binary ended with {ran.returncode})", file=sys.stderr)
        raise SystemExit(1)
    print("af3_ofold_template_validation: ok")


if __name__ == "__main__":
    main()

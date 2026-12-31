#!/usr/bin/env python3
"""Writes <port>/src/kshard_forms/<N>.inc: the kernels of part N of a driver (af3/src/kshard.h), one explicit instantiation a line.

    dev/gen_kshard_forms.py <port> <N> <object>        the object of kshard<N>_tu.cu compiled with --define=LF_KSHARD_EXPLICIT=0
    dev/gen_kshard_forms.py --check <port> <N> <object>        rc 1 if the list and the object's kernels differ

The kernels of a part are the same on every card. A list that lacks a form does not break a build: build.sh compiles that part
the full way and says so in its log.
"""
import glob, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'dev', 'fastcc'))
import kernels


def split(s):
    out, depth, item = [], 0, ''
    for c in s:
        depth += (c in '<([{') - (c in '>)]}')
        if c == ',' and depth == 0:
            out.append(item.strip())
            item = ''
        else:
            item += c
    return out + [item.strip()] if item.strip() else out


def end_of_list(t, i):
    depth = 1
    while depth and i < len(t):
        depth += (t[i] == '(') - (t[i] == ')')
        i += 1
    return i


def declarations():
    """Which arguments of a kernel are __grid_constant__ (its symbol does not say), and the forms a header instantiates itself."""
    marked, own = {}, set()
    name = re.compile(r'(\w+)\s*\(')
    files = [f for d in ('*/src/', 'cpp/*/src/') for e in ('*.cuh', '*.cu', '*.h') for f in glob.glob(os.path.join(ROOT, d + e))]
    for f in files:
        with open(f, errors='replace') as h:
            t = re.sub(r'//[^\n]*', '', h.read())
        own.update(re.findall(r'template\s+__global__\s+void\s+(\w+<[^()]*>)\s*\(', t))
        for m in re.finditer(r'__global__', t):
            k = name.search(t, m.end())
            while k and k[1] in ('__launch_bounds__', '__attribute__', '__maxnreg__'):
                k = name.search(t, end_of_list(t, k.end()))
            if k:
                a = split(t[k.end():end_of_list(t, k.end()) - 1])
                s = frozenset(i for i, x in enumerate(a) if '__grid_constant__' in x)
                if s:
                    marked.setdefault(k[1], set()).add((len(a), s))
    return marked, own


def forms(obj):
    marked, own = declarations()
    found = sorted({n[len('.text.'):] for n, sm, h in kernels.kernels(obj)[0] if n.startswith('.text.')})
    out = set()
    for x in subprocess.run(['c++filt'], input='\n'.join(found), capture_output=True, text=True, check=True).stdout.splitlines():
        m = re.match(r'^void ((?:\w+::)*(\w+))<', x)
        if not m:
            continue                           # not a template: its definition is enough
        i, depth = m.end(), 1
        while depth:
            depth += (x[i] == '<') - (x[i] == '>')
            i += 1
        name, targs, args = m[2], split(x[m.end():i - 1]), split(x[i + 1:x.rindex(')')])
        if name + x[m.end() - 1:i] in own:
            continue
        for k, a in enumerate(args):
            if 'is_same_v' in a:               # TriOutAux<TP, BIAS> of af3/src/fusedtriangle.cuh: the symbol leaves out what is compared
                assert name in ('triOutK', 'triOutPK'), x
                args[k] = 'unsigned int*' if targs[2:4] == ['__half', 'false'] else 'float const*'
        if name in marked:
            same = [s for n, s in marked[name] if n == len(args)]
            # (no declaration of that length: an #if stands inside the list. The structs passed by value among the marked places)
            at = same[0] if same else {k for n, s in marked[name] for k in s if k < len(args) and args[k][-1] != '*' and '_' in args[k]}
            args = ['const __grid_constant__ ' * (k in at) + a for k, a in enumerate(args)]
        out.add(f'template __global__ {x[:i]}({", ".join(args)});')
    return sorted(out)


def main():
    check = sys.argv[1] == '--check'
    port, n, obj = sys.argv[1 + check:]
    path = os.path.join(ROOT, port, 'src', 'kshard_forms', n + '.inc')
    text = f'// The kernels of kshard{n}_tu.cu. Written by dev/gen_kshard_forms.py.\n' + ''.join(f + '\n' for f in forms(obj))
    if check:
        with open(path) as f:
            old, new = set(f.read().splitlines()), set(text.splitlines())
        for l in sorted(new - old):
            print('missing ', l)
        for l in sorted(old - new):
            print('not in the object ', l)
        sys.exit(old != new)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)
    print(f'{port} part {n}: {text.count(chr(10)) - 1} forms')


if __name__ == '__main__':
    main()

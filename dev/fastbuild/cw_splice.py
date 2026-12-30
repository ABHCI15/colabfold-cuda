#!/usr/bin/env python3
"""Helper of cw_stages.sh for the host compile that runs beside the device compile (CFW_PARHOST=1).

nvcc's host compile includes <unit>.fatbin.c, which holds the device binary as ONE top-level asm statement (.quad
lines) and nothing else that depends on it. gcc copies a top-level asm to its assembly as it is, so cc1plus can run on
a fatbin.c without the data, and the data can be put into the assembly afterwards:

    cw_splice.py skeleton REAL.fatbin.c OUT        the fatbin.c without its data: one marker asm, array length left out
    cw_splice.py splice HOST.s REAL.fatbin.c SKELETON OUT.s
        HOST.s was compiled from SKELETON in place of the real fatbin.c; put the real asm text where the marker is.

splice exits 1, and writes no OUT.s, unless REAL.fatbin.c is exactly SKELETON plus data and the marker is in HOST.s
exactly once; cw_stages.sh then compiles the host side the way nvcc does.

    cw_splice.py repath FROM TO IN OUT             IN with every FROM read as TO, byte for byte (a path in a stub.c)
"""
import os, re, sys, tempfile
MARK = 'CFW_FATBIN_PLACEHOLDER'

def parts(path):
    with open(path) as f:
        s = f.read()
    a = s.index('asm(\n'); b = s.index(');\n', a)
    body = s[a + 5:b]
    if re.sub(r'"(?:[^"\\]|\\.)*"', '', body).strip():
        raise ValueError('the asm statement is not only string literals')
    rest, n = re.subn(r'(extern const unsigned long long fatbinData)\[\d+\];', r'\1[];', s[b + 3:])
    if n != 1:
        raise ValueError('no fatbinData declaration')
    return s[:a] + 'asm("%s");\n' % MARK + rest, body

def write(path, chunks, mode='w'):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or '.')
    try:
        try:
            f = os.fdopen(fd, mode)
        except BaseException:
            os.close(fd)
            raise
        with f:
            for c in chunks:
                f.write(c)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv:
        raise ValueError('usage: cw_splice.py {skeleton|repath|splice} ...')
    cmd = argv[0]
    if cmd == 'skeleton':
        if len(argv) != 3:
            raise ValueError('usage: cw_splice.py skeleton REAL.fatbin.c OUT')
        write(argv[2], [parts(argv[1])[0]])
        return 0
    if cmd == 'repath':
        if len(argv) != 5:
            raise ValueError('usage: cw_splice.py repath FROM TO IN OUT')
        a, b = os.fsencode(argv[1]), os.fsencode(argv[2])
        if not a:
            raise ValueError('repath FROM must not be empty')
        with open(argv[3], 'rb') as f:
            data = f.read()
        write(argv[4], [data.replace(a, b)], 'wb')
        return 0
    if cmd != 'splice':
        raise ValueError('unknown subcommand: %r (expected skeleton, repath, or splice)' % cmd)
    if len(argv) != 5:
        raise ValueError('usage: cw_splice.py splice HOST.s REAL.fatbin.c SKELETON OUT.s')
    host, real, skeleton, out = argv[1:5]
    skel, body = parts(real)
    with open(skeleton) as f:
        expected_skel = f.read()
    if skel != expected_skel:
        raise ValueError('fatbin.c is not the skeleton plus data')
    txt = ''.join(m[1:-1] for m in re.findall(r'"(?:[^"\\]|\\.)*"', body))
    esc = set(re.findall(r'\\(.)', txt))
    if not esc <= {'n', '"'}:
        raise ValueError('escapes other than \\n and \\" in the asm text: %r' % sorted(esc))
    txt = txt.replace('\\n', '\n').replace('\\"', '"')
    with open(host) as f:
        s = f.read()
    m = '\t%s\n' % MARK
    if s.count(m) != 1 or s.count(MARK) != 1:
        raise ValueError('marker not exactly once in the assembly')
    i = s.index(m)
    # (gcc writes a top-level asm as: a tab unless the text starts with one, the text, a newline)
    write(out, [s[:i], '' if txt.startswith('\t') else '\t', txt, '\n', s[i + len(m):]])
    return 0

if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        sys.stderr.write('cw_splice: %s\n' % e); sys.exit(1)

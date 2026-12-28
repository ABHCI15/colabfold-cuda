#!/usr/bin/env python3
"""kernels.py <cf-a> <cf-b>: every kernel's machine code in one program against the other's (sections of the embedded cubins)."""
import collections, hashlib, os, re, struct, subprocess, sys, tempfile
def kernels(exe):
    d = tempfile.mkdtemp(); subprocess.run(['cuobjdump', '-xelf', 'all', os.path.realpath(exe)], cwd=d, check=True, stdout=subprocess.DEVNULL)
    c = collections.Counter(); files = 0
    for f in os.listdir(d):
        b = open(os.path.join(d, f), 'rb').read()
        if b[:4] != b'\x7fELF': continue
        files += 1
        off, = struct.unpack_from('<Q', b, 40); size, num, strx = struct.unpack_from('<HHH', b, 58)
        sh = [struct.unpack_from('<IIQQQQIIQQ', b, off + i * size) for i in range(num)]
        names = sh[strx][4]
        for s in sh:
            n = b[names + s[0]:b.index(b'\0', names + s[0])].decode()
            if n.startswith(('.text.', '.nv.constant')) and s[1] != 8:
                c[(re.sub(r'(_INTERNAL_|__nv_static_\d+__)[0-9a-f]{8}', r'\1', re.sub(r'_[0-9a-f]{8}_\d+(?=_|$)', '_H', n)), hashlib.sha256(b[s[4]:s[4] + s[5]]).hexdigest())] += 1
    return c, files
a, fa = kernels(sys.argv[1]); b, fb = kernels(sys.argv[2])
x, y = a - b, b - a
print(f'kernels: cubins {fa} / {fb}, sections {sum(a.values())} / {sum(b.values())}, only in the first {sum(x.values())}, only in the second {sum(y.values())}')
for k in sorted(set(n for n, _ in x) | set(n for n, _ in y))[:12]: print('  differs:', k[:160])
sys.exit(1 if x or y else 0)

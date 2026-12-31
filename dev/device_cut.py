#!/usr/bin/env python3
"""A copy of the CUDA sources with __global__ and pure __device__ function bodies taken out, for empty-device host drivers.

Empty-device drivers (af3.cu, trunk_driver_tu.cu, diffusion_driver_tu.cu, af2.cu, ef2.cu, bioemu2.cu, msap.cu, rfd4p.cu)
compile no kernels: their kernels live in kshardN_tu.cu and their headers are included only for declarations, launch
wrappers, and host helpers. Stripping __global__ and pure __device__ bodies to `;` (while keeping __host__ __device__,
constexpr, auto, and variable initializers intact) keeps edits inside a kernel or pure device helper from perturbing
the drivers' preprocessed text, so incremental builds reuse the drivers without recompiling them.

Each cut file preserves line numbers (like dev/host_cut.py) without rewriting `#line` directives so `nvcc -M`
dependency tracking stays exact.

    dev/device_cut.py <repository> <copy>      start with a new or empty output directory
"""
import hashlib, json, os, re, sys, tempfile
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import host_cut
from host_cut import (
    PORTS, bare, closing, collect_files, declaration, file_sha256,
    load_cache, macro_users, resolve_macros, save_cache, skip, strip_head,
)

_DCUT_RE = re.compile(r'[/"\'#();{}]')
_PRELOADED = {}


def host_macros(texts):
    """The macros that stand for __host__ (AF2SP_HD, LF_SP128_HD and the like)."""
    return resolve_macros(macro_users(texts), ('__host__',))


def device_function(head, device, host):
    """Whether a brace after `head` opens a __global__ or pure __device__ body that can stand as a declaration."""
    words = set(re.findall(r'\w+', head))
    if (not (words & device) or (words & host)
            or words & {'for', 'if', 'while', 'switch', 'else', 'do', 'catch', 'return',
                        'constexpr', 'consteval', 'enum', 'union', 'operator', 'using'}):
        return False
    # Strip parenthesised C++/CUDA specifiers so a prior macro-terminated declaration
    # (e.g. `LF_PROBE_FN void fp8ProbeK() LF_PROBE_BODY\ninline bool fp8Tensor()`) cannot bleed into `head`.
    clean = re.sub(r'\b(?:__launch_bounds__|__attribute__|alignas|noexcept|decltype)\s*\((?:[^()]|\([^()]*\))*\)', ' ', head)
    if clean.count('(') != 1 or clean.count(')') != 1:
        return False
    p = clean.find('(')
    if p <= 0:
        return False
    prefix_words = set(re.findall(r'\w+', clean[:p]))
    if not (prefix_words & device) or (prefix_words & host):
        return False
    flat = bare(r'\([^()]*\)', head)           # without argument lists (including __launch_bounds__)
    plain = bare(r'<[^<>]*>', flat)            # ... and template lists
    name = bare(r'<[^<>]*>', clean[:p])
    return ('=' not in plain and re.search(r'\)\s*(const|noexcept)?\s*$', head) is not None
            and not re.match(r'^(static\s+|template\s*)*(struct|class)\s+\w+\s*(:|$|final)', plain)
            and not re.search(r'\bauto\b', clean[:p]) and not re.search(r'\bclass\b', name)
            and not re.search(r'::\s*~?\w+\s*$', clean[:p]))


def cut_device(t, device, host):
    """Strip __global__ and pure __device__ function bodies to `;`, for empty-device host drivers.

    Handles both direct `head { ... }` and guarded `head \\n #if ... \\n { ... } \\n #else \\n ; \\n #endif`.
    """
    i = last = start = 0
    n = len(t)
    pending_dev_head = False
    out = []
    search = _DCUT_RE.search
    while i < n:
        m = search(t, i)
        if m is None:
            break
        i = m.start()
        j = skip(t, i)
        if j:
            if t[i] == '#':
                w = re.match(r'#[ \t]*(\w*)', t[i:j])[1]
                if w in ('if', 'ifdef', 'ifndef'):
                    pre = strip_head(t[start:i])
                    if pre:
                        pending_dev_head = device_function(pre, device, host)
                elif w in ('else', 'elif', 'endif'):
                    pending_dev_head = False
                start = j
            i = j
            continue
        c = t[i]
        if c == '(':                           # an argument list, with the braces of its defaults
            e = closing(t, i, '(', ')')
            i = n if e < 0 else e + 1
            continue
        if c in ';}':
            start = i + 1
            pending_dev_head = False
        if c != '{':
            i += 1
            continue
        head = strip_head(t[start:i])
        if re.match(r'^(inline\s+)?namespace\b|^extern\s+"C"$', head):
            i += 1
            start = i
            pending_dev_head = False
            continue
        e = closing(t, i)
        if e < 0:
            raise ValueError(f'no end for the brace on line {t.count(chr(10), 0, i) + 1}')
        body = t[i:e + 1]
        is_dev = device_function(head, device, host) if head else pending_dev_head
        if is_dev:
            d = declaration(body)
            if d is not None:
                out += [t[last:i], d]
                last = e + 1
        pending_dev_head = False
        i = start = e + 1
    return ''.join(out) + t[last:]


def one(job):
    src, dst, device, host = job
    t = _PRELOADED.get(src)
    if t is None:
        with open(src, encoding='utf-8', errors='surrogateescape') as f:
            t = f.read()
    if device is not None:
        t = cut_device(t, device, host)
    try:
        with open(dst, encoding='utf-8', errors='surrogateescape') as f:
            if f.read() == t:
                return
    except OSError:
        pass
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = f'{dst}.{os.getpid()}'
    with open(tmp, 'w', encoding='utf-8', errors='surrogateescape') as f:
        f.write(t)
    os.replace(tmp, dst)


def prepare_copy(root, copy, jobs):
    """Reserve output names before workers start. Only forget files we wrote."""
    root, copy = os.path.realpath(root), os.path.realpath(copy)
    if not jobs or os.path.commonpath((root, copy)) == copy:
        raise ValueError('device_cut needs a source tree and a separate output directory')
    os.makedirs(copy, exist_ok=True)
    path = os.path.join(copy, '.device-cut-files.json')
    try:
        with open(path) as f:
            previous = set(json.load(f))
    except FileNotFoundError:
        if os.listdir(copy):
            raise ValueError(f'{copy}: expected an empty directory for the first device cut')
        previous = set()
    current = set(jobs)
    if previous == current:
        return
    for name in current - previous:
        if os.path.lexists(os.path.join(copy, name)):
            raise ValueError(f'{name}: already exists outside the device cut')
    if previous - current:
        for d, _, names in os.walk(copy):
            for name in names:
                p = os.path.join(d, name)
                rel = os.path.relpath(p, copy)
                if rel in previous and rel not in current:
                    os.remove(p)
    # A later invocation can identify partial output after an interrupted cut.
    with tempfile.NamedTemporaryFile(mode='w', dir=copy, delete=False) as f:
        json.dump(sorted(current), f)
    os.replace(f.name, path)


def main(root, copy):
    jobs = collect_files(root)
    script_key = file_sha256(os.path.abspath(host_cut.__file__), os.path.abspath(__file__))
    raw, shas = {}, {}
    for f in jobs:
        src = os.path.join(root, f)
        with open(src, 'rb') as h:
            data = h.read()
        raw[f] = data
        shas[f] = hashlib.sha256(data).hexdigest()

    cache_path = os.path.join(copy, '.device-cut-cache.json')
    cache = load_cache(cache_path)
    if (cache.get('script_key') == script_key and cache.get('files') == shas
            and os.path.isfile(os.path.join(copy, '.device-cut-files.json'))
            and all(os.path.isfile(os.path.join(copy, f)) for f in jobs)):
        print(f'{len(jobs)} files, {cache.get("n_device", 0)} device macros, {cache.get("n_host", 0)} host macros (cached)')
        return

    texts = {f: raw[f].decode('utf-8', errors='surrogateescape') for f in jobs}
    users = macro_users(texts.values())
    device = resolve_macros(users, ('__device__', '__global__'))
    host = resolve_macros(users, ('__host__',))
    full_key = hashlib.sha256(
        (script_key + '\0' + ','.join(sorted(device)) + '\0' + ','.join(sorted(host))).encode('utf-8')
    ).hexdigest()
    prepare_copy(root, copy, jobs)
    prev_files = cache.get('files', {}) if cache.get('full_key') == full_key else {}

    cutting = tuple(f'{c}{p}/src/' for p in PORTS for c in ('', 'cpp/')) + ('plm/',)
    work = []
    _PRELOADED.clear()
    try:
        for f in jobs:
            src, dst = os.path.join(root, f), os.path.join(copy, f)
            if prev_files.get(f) == shas[f] and os.path.isfile(dst):
                continue
            _PRELOADED[src] = texts[f]
            cut_it = f.startswith(cutting) and f.endswith(('.cuh', '.cu'))
            work.append((src, dst, device if cut_it else None, host if cut_it else None))
        work.sort(key=lambda w: -len(_PRELOADED[w[0]]))
        if len(work) <= 8:
            for w in work:
                one(w)
        else:
            with Pool(min(16, os.cpu_count() or 1, len(work))) as pool:
                for _ in pool.imap_unordered(one, work):
                    pass
    finally:
        _PRELOADED.clear()
    save_cache(copy, '.device-cut-cache.json', {
        'script_key': script_key,
        'full_key': full_key,
        'n_device': len(device) - 2,
        'n_host': len(host) - 1,
        'files': shas,
    })
    print(f'{len(jobs)} files, {len(device) - 2} device macros, {len(host) - 1} host macros')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

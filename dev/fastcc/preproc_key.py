#!/usr/bin/env python3
"""Preprocessed-text fallback key for nvcc compilations (shared by build.sh --incremental and dev/fastcc/nvcc).

When raw source-file hashes miss (e.g. an edit to a kernel in a shared header that does not belong to this
translation unit), we ask nvcc --dryrun for its exact host and device preprocessing passes, execute every
preprocess pass with -P (omitting # line markers only when debug/lineinfo is disabled), and hash:
  - compiler & toolkit versions (nvcc and host compiler)
  - relevant compiler environment variables and --dryrun environment
  - normalized --dryrun pipeline commands (all stages: gcc -E, cudafe++, cicc, ptxas, fatbinary, gcc -c)
  - exact SHA-256 of every host and device preprocessed output stream (keeping all expanded tokens intact)

Returns None (CLI exit 1) whenever fallback is unsafe or unsupported:
  - debug / lineinfo / coverage / save-temps / keep flags (in argv or anywhere in --dryrun)
  - non-zero exit or non-empty stderr from --dryrun or any preprocess pass
  - missing host or device preprocess pass, or any cudafe++/cicc .ii input not covered by a captured -E pass
"""
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading

KEY_VERSION = b'lf-preproc-key-v1\0'

ENV_TRACKED = (
    'CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH',
    'INCLUDES', 'SYSTEM_INCLUDES',
    'CUDAFE_FLAGS', 'PTXAS_FLAGS', 'NVVM_FLAGS', 'OCG_FLAGS', 'NV_NVVM_VERSION',
    'COMPILER_PATH', 'GCC_EXEC_PREFIX', 'NVCC_CCBIN',
    'NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS',
)

DEBUG_EXACT = frozenset({
    '-g', '-G', '--debug', '--device-debug', '--debug_mode', '--debug-info',
    '-lineinfo', '--generate-line-info', '-generate-line-info',
    '-pg', '--profile', '--coverage',
    '-keep', '--keep', '-save-temps', '--save-temps',
    '-D__CUDACC_DEBUG__',
})

DEBUG_PREFIXES = (
    '-ggdb', '-gdwarf', '-gstabs', '-gxcoff', '-gvms', '-gz',
    '-fdebug-', '-fprofile-', '-D__CUDACC_DEBUG__=',
)

DEBUG_LEVEL_RE = re.compile(r'^-g[0-9]+$')

TOOL_PASSTHROUGH_FLAGS = frozenset({
    '-Xcompiler', '--compiler-options',
    '-Xpreprocessor', '--preprocessor-options',
    '-Xptxas', '--ptxas-options',
    '-Xcicc', '--cicc-options',
    '-Xfatbin', '--fatbin-options',
    '-Xnvlink', '--nvlink-options',
})

TMPXFT_RE = re.compile(r'(?:/[^\s"\'=,;]*/)?tmpxft_[0-9a-fA-F]+_[0-9a-fA-F]+-')
ASSIGN_RE = re.compile(r'^([A-Za-z_][A-Za-z0-9_]*)=(.*)$')
VAR_REF_RE = re.compile(r'\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))')
NICE_INT_RE = re.compile(r'^-[0-9]+$')


def _is_debug_token(tok):
    if tok in DEBUG_EXACT or DEBUG_LEVEL_RE.match(tok):
        return True
    if tok.startswith(DEBUG_PREFIXES):
        return True
    return False


def has_debug_or_lineinfo_argv(argv):
    """Conservative pre-check on nvcc argv before spawning --dryrun."""
    i = 0
    n = len(argv)
    while i < n:
        a = argv[i]
        if _is_debug_token(a):
            return True
        if a in ('-D', '--define-macro') and i + 1 < n:
            if argv[i + 1] == '__CUDACC_DEBUG__' or argv[i + 1].startswith('__CUDACC_DEBUG__='):
                return True
        flag, eq, val = a.partition('=')
        if flag in TOOL_PASSTHROUGH_FLAGS:
            payload = val if eq else (argv[i + 1] if i + 1 < n else '')
            for piece in re.split(r'[,\s]+', payload):
                piece = piece.strip('\'"')
                if _is_debug_token(piece):
                    return True
            if not eq:
                i += 2
                continue
        i += 1
    return False


def has_debug_or_lineinfo_tokens(tokens):
    """Inspect every command emitted by nvcc --dryrun (catches -optf, NVCC_PREPEND_FLAGS, -X*, etc.)."""
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if _is_debug_token(tok):
            return True
        if tok == '-D' and i + 1 < n:
            if tokens[i + 1] == '__CUDACC_DEBUG__' or tokens[i + 1].startswith('__CUDACC_DEBUG__='):
                return True
        if tok.startswith(('--cmdline=', '--cicc-cmdline=')):
            val = tok.partition('=')[2]
            for sub in val.split():
                if _is_debug_token(sub):
                    return True
        i += 1
    return False


def strip_nice(cmd):
    """Remove leading `nice [-n N | -N]` wrapper so cmd[0] is nvcc."""
    i = 0
    if i < len(cmd) and os.path.basename(cmd[i]) == 'nice':
        i += 1
        while i < len(cmd):
            if cmd[i] == '-n' and i + 1 < len(cmd):
                i += 2
            elif cmd[i].startswith('-n') and len(cmd[i]) > 2:
                i += 1
            elif NICE_INT_RE.match(cmd[i]):
                i += 1
            else:
                break
    return cmd[i:]


def build_dryrun_cmd(nvcc_argv, src):
    """Construct `nvcc --dryrun ... --compile <src> -o /dev/null` stripping dep/compile/output/threads flags.

    nvcc --dryrun crashes under --threads 0 / -t N (it tries to open a worker's stdout file that dryrun
    never created). Stripping --threads / -t only for the dryrun query keeps the exact same passes.
    """
    cmd = strip_nice(list(nvcc_argv))
    if not cmd:
        return None
    nvcc_bin = cmd[0]
    filtered = []
    i = 1
    n = len(cmd)
    skip_next = {'-o', '--output-file', '-MF', '-MT', '-MQ', '--threads', '-t'}
    skip_exact = {'-c', '--compile', '-M', '-MM', '-MD', '-MMD', '-MP', '-MG', '--dryrun', '-dryrun'}
    removed_src = False
    while i < n:
        a = cmd[i]
        if a in skip_exact:
            i += 1
            continue
        if a in skip_next:
            i += 2
            continue
        if a.startswith(('--output-file=', '-MF=', '-MT=', '-MQ=', '--threads=', '-t=')):
            i += 1
            continue
        if not removed_src and a == src:
            removed_src = True
            i += 1
            continue
        filtered.append(a)
        i += 1
    return [nvcc_bin, '--dryrun', *filtered, '--compile', src, '-o', os.devnull]


def _expand_dry_vars(text, defined_vars):
    """Expand $VAR / ${VAR} using ONLY variables explicitly assigned by nvcc --dryrun."""
    def repl(m):
        name = m.group(1) or m.group(2)
        if name in defined_vars:
            return defined_vars[name]
        return m.group(0)
    return VAR_REF_RE.sub(repl, text)


def _is_single_quoted(s):
    """Return True iff s is a single outer-quoted literal with no unescaped closing quote before the end."""
    if len(s) < 2 or s[0] != s[-1] or s[0] not in ('"', "'"):
        return False
    quote = s[0]
    i = 1
    end = len(s) - 1
    while i < end:
        c = s[i]
        if quote == '"' and c == '\\':
            if i + 1 >= end:
                return False
            i += 2
            continue
        if c == quote:
            return False
        i += 1
    return True


def parse_dryrun(output, base_env):
    """Parse nvcc --dryrun stderr into (dry_env, env_assignments, commands)."""
    dry_env = dict(base_env)
    defined_vars = {}
    env_assignments = []
    commands = []
    for raw_line in output.splitlines():
        if not raw_line.startswith('#$ '):
            continue
        body = raw_line[3:].strip()
        if not body:
            continue
        m = ASSIGN_RE.match(body)
        if m:
            var, rhs = m.group(1), m.group(2).strip()
            rhs = _expand_dry_vars(rhs, defined_vars)
            if _is_single_quoted(rhs):
                rhs = rhs[1:-1]
            dry_env[var] = rhs
            defined_vars[var] = rhs
            env_assignments.append((var, rhs))
            continue
        expanded = _expand_dry_vars(body, defined_vars)
        try:
            tokens = shlex.split(expanded, posix=True)
        except ValueError:
            return None
        if tokens:
            commands.append(tokens)
    if not commands:
        return None
    return dry_env, env_assignments, commands


def _is_ii_path(tok):
    return tok.endswith('.ii') or tok.endswith('.i')


def _is_device_preprocess(tokens):
    for i, t in enumerate(tokens):
        if t.startswith('-D__CUDA_ARCH__='):
            return True
        if t == '-D' and i + 1 < len(tokens) and tokens[i + 1].startswith('__CUDA_ARCH__='):
            return True
    return False


def _extract_preprocess_pass(tokens):
    """Extract (kind, out_ii_path, exec_argv_with_P) from a -E command, or None."""
    if '-E' not in tokens:
        return None
    out_path = None
    exec_argv = []
    i = 0
    n = len(tokens)
    added_p = False
    while i < n:
        t = tokens[i]
        if t == '-o' and i + 1 < n:
            out_path = tokens[i + 1]
            i += 2
            continue
        if t == '>' and i + 1 < n:
            out_path = tokens[i + 1]
            i += 2
            continue
        if t.startswith('>'):
            out_path = t[1:]
            i += 1
            continue
        exec_argv.append(t)
        if t == '-E' and not added_p:
            exec_argv.append('-P')
            added_p = True
        i += 1
    if not out_path or not _is_ii_path(out_path) or not added_p:
        return None
    kind = 'device' if _is_device_preprocess(tokens) else 'host'
    return kind, out_path, exec_argv


def classify_and_validate_plan(commands):
    """Validate --dryrun commands and return (preprocess_passes, compiler_bins) or None."""
    preprocess_passes = []
    produced_ii = set()
    compiler_bins = []
    seen_bins = set()
    saw_cudafe = False
    saw_cicc = False
    saw_host_pp = False
    saw_dev_pp = False

    for tokens in commands:
        if has_debug_or_lineinfo_tokens(tokens):
            return None
        for t in tokens:
            if t.startswith('@') or t in ('-optf', '--options-file') or t.startswith(('-optf=', '--options-file=')):
                return None

        prog = os.path.basename(tokens[0])
        if prog.endswith('.exe'):
            prog = prog[:-4]

        if '-E' in tokens:
            parsed = _extract_preprocess_pass(tokens)
            if parsed is None:
                return None
            kind, out_ii, exec_argv = parsed
            preprocess_passes.append((kind, out_ii, exec_argv))
            produced_ii.add(out_ii)
            if kind == 'host':
                saw_host_pp = True
            else:
                saw_dev_pp = True
            if tokens[0] not in seen_bins:
                seen_bins.add(tokens[0])
                compiler_bins.append(tokens[0])
        elif prog in ('cudafe++', 'cicc'):
            if prog == 'cudafe++':
                saw_cudafe = True
            else:
                saw_cicc = True
            ii_inputs = [t for t in tokens[1:] if _is_ii_path(t) and not t.startswith('-')]
            if not ii_inputs:
                return None
            for inp in ii_inputs:
                if inp not in produced_ii:
                    return None
        elif '-c' in tokens:
            if tokens[0] not in seen_bins:
                seen_bins.add(tokens[0])
                compiler_bins.append(tokens[0])

    if not (saw_host_pp and saw_dev_pp and saw_cudafe and saw_cicc):
        return None
    return preprocess_passes, compiler_bins


def _normalize_text(s, normalize_roots):
    s = TMPXFT_RE.sub('<TMPXFT>-', s)
    if normalize_roots:
        for r, tag in normalize_roots:
            if r:
                if s == r:
                    s = tag
                elif s.startswith(r + os.sep):
                    s = tag + s[len(r):]
                elif s.startswith('-I' + r) and (len(s) == len(r) + 2 or s[len(r) + 2] == os.sep):
                    s = '-I' + tag + s[len(r) + 2:]
    return s


def _normalize_command(tokens, normalize_roots):
    out = []
    i = 0
    n = len(tokens)
    is_final_compile = '-c' in tokens and '-E' not in tokens
    while i < n:
        t = tokens[i]
        if is_final_compile and t == '-o' and i + 1 < n:
            out.append('-o')
            out.append('<OUT>')
            i += 2
            continue
        out.append(_normalize_text(t, normalize_roots))
        i += 1
    return out


def _binary_version_id(bin_name, search_path, env):
    resolved = shutil.which(bin_name, path=search_path) or bin_name
    if (
        os.path.basename(bin_name) == 'nvcc'
        and env.get('FASTCC_REAL')
        and env.get('FASTCC_BIN')
        and os.path.realpath(resolved) == os.path.realpath(os.path.join(env['FASTCC_BIN'], 'nvcc'))
    ):
        resolved = env['FASTCC_REAL']
    real = os.path.realpath(resolved)
    try:
        r = subprocess.run([resolved, '--version'], capture_output=True, env=env)
    except OSError:
        return None
    if r.returncode != 0:
        return None
    return real.encode() + b'\0' + r.stdout


def _hash_preprocess_pass(exec_argv, dry_env, cwd):
    try:
        proc = subprocess.Popen(
            exec_argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=dry_env,
            cwd=cwd,
        )
    except OSError:
        return None

    stderr_chunks = []

    def _drain_stderr():
        while True:
            chunk = proc.stderr.read(65536)
            if not chunk:
                break
            stderr_chunks.append(chunk)

    t = threading.Thread(target=_drain_stderr, daemon=True)
    t.start()

    h = hashlib.sha256()
    while True:
        chunk = proc.stdout.read(65536)
        if not chunk:
            break
        h.update(chunk)
    proc.stdout.close()
    t.join()
    proc.stderr.close()
    rc = proc.wait()
    if rc != 0 or any(stderr_chunks):
        return None
    return h.digest()


def compute_preproc_key(nvcc_argv, src, cwd=None, extra_id=None, normalize_roots=None, env=None):
    """Return a 64-char hex SHA-256 preprocessed fallback key, or None if ineligible/failed."""
    base_env = os.environ if env is None else env
    if has_debug_or_lineinfo_argv(nvcc_argv):
        return None
    for env_k in ('NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS', 'CUDAFE_FLAGS', 'PTXAS_FLAGS'):
        val = base_env.get(env_k)
        if val:
            try:
                etoks = shlex.split(val, posix=True)
            except ValueError:
                return None
            if has_debug_or_lineinfo_argv(etoks) or has_debug_or_lineinfo_tokens(etoks):
                return None

    dry_cmd = build_dryrun_cmd(nvcc_argv, src)
    if not dry_cmd:
        return None

    nvcc_bin = dry_cmd[0]
    try:
        dry_res = subprocess.run(
            dry_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=base_env,
            cwd=cwd,
        )
    except OSError:
        return None
    if dry_res.returncode != 0:
        return None

    dry_text = dry_res.stdout.decode('utf-8', errors='surrogateescape')
    parsed = parse_dryrun(dry_text, base_env)
    if parsed is None:
        return None
    dry_env, env_assignments, commands = parsed

    validated = classify_and_validate_plan(commands)
    if validated is None:
        return None
    preprocess_passes, compiler_bins = validated

    roots = None
    if normalize_roots:
        pairs = []
        for item in normalize_roots:
            if isinstance(item, tuple):
                r, tag = item
            else:
                r, tag = item, '@'
            if r:
                pairs.append((os.path.realpath(r).rstrip(os.sep), tag))
        # Longest prefix first so a cut_root inside repo_root matches before repo_root.
        seen_r = set()
        roots = []
        for r, tag in sorted(pairs, key=lambda x: len(x[0]), reverse=True):
            if r not in seen_r:
                seen_r.add(r)
                roots.append((r, tag))

    h = hashlib.sha256(KEY_VERSION)
    if extra_id is not None:
        h.update(extra_id if isinstance(extra_id, bytes) else extra_id.encode('utf-8', errors='surrogateescape'))
        h.update(b'\0')

    nvcc_ver = _binary_version_id(nvcc_bin, base_env.get('PATH'), base_env)
    if nvcc_ver is None:
        return None
    h.update(b'nvcc\0' + nvcc_ver + b'\0')

    dry_path = dry_env.get('PATH') or base_env.get('PATH')
    for b in compiler_bins:
        bver = _binary_version_id(b, dry_path, dry_env)
        if bver is None:
            return None
        h.update(b'cc\0' + bver + b'\0')

    for k in ENV_TRACKED:
        if k in base_env:
            h.update(f'env:{k}={base_env[k]}\0'.encode('utf-8', errors='surrogateescape'))

    for var, val in env_assignments:
        if var == 'PATH':
            continue
        h.update(f'dryenv:{var}={_normalize_text(val, roots)}\0'.encode('utf-8', errors='surrogateescape'))

    for tokens in commands:
        norm = _normalize_command(tokens, roots)
        h.update(b'cmd\0')
        for tok in norm:
            h.update(tok.encode('utf-8', errors='surrogateescape') + b'\0')

    for kind, out_ii, exec_argv in preprocess_passes:
        digest = _hash_preprocess_pass(exec_argv, dry_env, cwd)
        if digest is None:
            return None
        h.update(b'pp\0' + kind.encode() + b'\0')
        h.update(_normalize_text(out_ii, roots).encode('utf-8', errors='surrogateescape') + b'\0')
        h.update(digest)

    return h.hexdigest()


def _main(argv):
    src = None
    roots = []
    i = 0
    while i < len(argv):
        if argv[i] == '--':
            cmd = argv[i + 1:]
            break
        if argv[i] == '--src' and i + 1 < len(argv):
            src = argv[i + 1]
            i += 2
            continue
        if argv[i] == '--normalize-root' and i + 1 < len(argv):
            roots.append(argv[i + 1])
            i += 2
            continue
        return 2
    else:
        return 2

    if not src or not cmd:
        return 2
    key = compute_preproc_key(cmd, src, normalize_roots=roots or None)
    if key is None:
        return 1
    sys.stdout.write(key + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(_main(sys.argv[1:]))

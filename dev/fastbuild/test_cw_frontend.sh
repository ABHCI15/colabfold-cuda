#!/bin/bash
# Pure-CPU unit tests for dev/fastbuild/cw_frontend.sh (no nvcc/opt/GPU required).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=cw_frontend.sh
source "$here/cw_frontend.sh"

fail() { echo "FAIL: $*" >&2; exit 1; }

valid='"$CICC_PATH/cicc" --c++17 -arch compute_89 -m64 -ftz=1 -prec_div=0 -prec_sqrt=0 -fmad=1 -fast-math --gen_div_approx_ftz a.cpp1.ii -o "out.ptx"'

# 1. Valid cicc line succeeds in cw_backend.
out=$(cw_backend "$valid") || fail "cw_backend rejected valid line: $out"
[ "$out" = $'--gen_div_approx_ftz\n-arch=compute_89 -ftz=1 -prec-div=0 -prec-sqrt=0 -fma=1 -fast-math' ] || \
  fail "unexpected cw_backend output: $out"

# 2. Duplicate -ftz paired with missing -fmad must fail closed (previously passed with n=4).
dup_ftz='"$CICC_PATH/cicc" --c++17 -arch compute_89 -m64 -ftz=1 -ftz=0 -prec_div=0 -prec_sqrt=0 a.cpp1.ii -o "out.ptx"'
if cw_backend "$dup_ftz" >/dev/null 2>&1; then
  fail "cw_backend accepted duplicate -ftz with missing -fmad"
fi

# 3. Duplicate -arch must fail closed in cw_backend.
dup_arch='"$CICC_PATH/cicc" --c++17 -arch compute_80 -arch compute_89 -m64 -ftz=1 -prec_div=0 -prec_sqrt=0 -fmad=1 a.cpp1.ii -o "out.ptx"'
if cw_backend "$dup_arch" >/dev/null 2>&1; then
  fail "cw_backend accepted duplicate -arch"
fi

# 4. Duplicate -prec_div / -prec_sqrt / -fmad must fail closed.
for bad in \
  '"$CICC_PATH/cicc" -arch compute_89 -ftz=1 -prec_div=0 -prec_div=1 -prec_sqrt=0 a.cpp1.ii -o "out.ptx"' \
  '"$CICC_PATH/cicc" -arch compute_89 -ftz=1 -prec_sqrt=0 -prec_sqrt=1 -fmad=1 a.cpp1.ii -o "out.ptx"' \
  '"$CICC_PATH/cicc" -arch compute_89 -prec_div=0 -prec_sqrt=0 -fmad=0 -fmad=1 a.cpp1.ii -o "out.ptx"'
do
  if cw_backend "$bad" >/dev/null 2>&1; then
    fail "cw_backend accepted duplicate numeric flag: $bad"
  fi
done

# 5. Valid cicc line succeeds in cw_frontend and produces a single-line command.
fe_cmd=$(cw_frontend "$valid" "out.bc") || fail "cw_frontend rejected valid line"
[ "$(printf '%s\n' "$fe_cmd" | wc -l | tr -d ' ')" = "1" ] || fail "cw_frontend produced multiple lines: $fe_cmd"
[[ "$fe_cmd" == *'--nv_arch compute_89'* && "$fe_cmd" == *'-o "out.bc"'* ]] || fail "unexpected cw_frontend output: $fe_cmd"

# 6. Duplicate -arch must fail closed in cw_frontend (previously emitted a 2-line eval command).
if cw_frontend "$dup_arch" "out.bc" >/dev/null 2>&1; then
  fail "cw_frontend accepted duplicate -arch"
fi

# 7. Missing -arch must fail closed in cw_frontend.
no_arch='"$CICC_PATH/cicc" --c++17 -m64 -ftz=1 -prec_div=0 -prec_sqrt=0 -fmad=1 a.cpp1.ii -o "out.ptx"'
if cw_frontend "$no_arch" "out.bc" >/dev/null 2>&1; then
  fail "cw_frontend accepted missing -arch"
fi

# 8. Quoted duplicate -arch, extra-space duplicate -arch, -arch inside filename, and option-like filename operands.
tail='-ftz=1 -prec_div=0 -prec_sqrt=0 -fmad=1 "a.cpp1.ii" -o "out.ptx"'
for spec in \
  '-arch compute_80 -arch "compute_89"' \
  '-arch compute_80 -arch  compute_89' \
  '--orig_src_file_name "unit -arch compute_89.cu"' \
  '-arch compute_80 --orig_src_file_name -ftz=0' \
  '-arch compute_80 --orig_src_file_name ""' \
  '-arch compute_80 -o'
do
  c="cicc $spec $tail"
  if cw_frontend "$c" "out.bc" >/dev/null 2>&1; then
    fail "cw_frontend accepted ambiguous/malformed spec: $spec"
  fi
  if cw_backend "$c" >/dev/null 2>&1; then
    fail "cw_backend accepted ambiguous/malformed spec: $spec"
  fi
done

# 9. Valid -arch alongside a filename containing "-arch compute_89" preserves the filename intact.
with_tricky_name='cicc -arch compute_80 --orig_src_file_name "unit -arch compute_89.cu" -m64 -ftz=1 -prec_div=0 -prec_sqrt=0 -fmad=1 "a.cpp1.ii" -o "out.ptx"'
cw_safe "$with_tricky_name" || fail "cw_safe rejected tricky filename"
fe_tricky=$(cw_frontend "$with_tricky_name" "out.bc") || fail "cw_frontend rejected valid tricky filename"
[[ "$fe_tricky" == *'--nv_arch compute_80'* && "$fe_tricky" == *'--orig_src_file_name "unit -arch compute_89.cu"'* ]] || \
  fail "cw_frontend mangled filename: $fe_tricky"
be_tricky=$(cw_backend "$with_tricky_name") || fail "cw_backend rejected valid tricky filename"
[[ "$be_tricky" == *$'\n-arch=compute_80 '* ]] || fail "unexpected cw_backend output: $be_tricky"

# 10. Shell metacharacters inside quoted arguments (accepted by cw_safe) must stay double-quoted in cw_frontend output.
for meta in '"a;id.cu"' '"/tmp/build(1)/af3.cu"' '"a&b.cu"' '"a[0].cu"'; do
  c="cicc -arch compute_80 --orig_src_file_name $meta -m64 -ftz=1 -prec_div=0 -prec_sqrt=0 -fmad=1 \"a.cpp1.ii\" -o \"out.ptx\""
  cw_safe "$c" || fail "cw_safe rejected metachar filename: $meta"
  fe_m=$(cw_frontend "$c" "out.bc") || fail "cw_frontend rejected metachar filename: $meta"
  cw_safe "$fe_m" || fail "cw_frontend emitted unsafe unquoted metachar command: $fe_m"
  [[ "$fe_m" == *"--orig_src_file_name $meta"* ]] || fail "cw_frontend dropped quotes on $meta: $fe_m"
done
# Empty quoted token stays quoted as "".
[ "$(cw_quote_arg "")" = '""' ] || fail "cw_quote_arg dropped empty string"

echo "PASS test_cw_frontend.sh (cw_backend + cw_frontend)"

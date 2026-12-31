#!/usr/bin/env bash
# Names every class whose layout g++ 11 and g++ 12 give differently. nvcc's device compiler agrees with the newer one,
# so a kernel parameter block on this list is read from other places than an older host compiler wrote it to.
# The cure: alignas(alignof(Base)) on the first new member of the block that extends another (af3/src/gridbias90.cuh).
#
#   dev/check_param_layout.sh af3/src/gout90_tu.cu [90a] [extra nvcc flags...]
#
# Runs only the host half of nvcc, with -Wabi=16, so it needs g++ 12 or newer and no GPU. Exit 1 if anything is named.
set -euo pipefail
U=${1:?usage: dev/check_param_layout.sh <unit.cu> [arch] [nvcc flags...]}; A=${2:-90a}
cd "$(dirname "$0")/.." || exit 2

# -Wabi=16 compares against the host compiler's default ABI; on g++ 11 (__GXX_ABI_VERSION=1016)
# it emits zero warnings and would silently report "one layout" on real ABI 16 vs 17 mismatches.
cxx="${NVCC_CCBIN:-g++}"
extra=()
if [ $# -gt 2 ]; then
  extra=("${@:3}")
  for ((i = 0; i < ${#extra[@]}; i++)); do
    case "${extra[i]}" in
      -ccbin=*|--compiler-bindir=*) cxx="${extra[i]#*=}" ;;
      -ccbin|--compiler-bindir)
        if (( i + 1 < ${#extra[@]} )); then
          i=$((i + 1))
          cxx="${extra[i]}"
        fi
        ;;
    esac
  done
fi
if [ -d "$cxx" ]; then cxx="$cxx/g++"; fi
abi=""
if command -v "$cxx" >/dev/null 2>&1; then
  abi=$("$cxx" -dM -E -x c++ - </dev/null 2>/dev/null | awk '$2 == "__GXX_ABI_VERSION" { print $3; exit }' || true)
fi
if ! [[ "$abi" =~ ^[0-9]+$ ]]; then
  echo "check_param_layout.sh: cannot read __GXX_ABI_VERSION from host compiler '$cxx' (need g++ 12 or newer)" >&2
  exit 2
fi
if (( abi < 1017 )); then
  echo "check_param_layout.sh: host compiler '$cxx' has __GXX_ABI_VERSION=$abi (< 1017, g++ 11 or older); -Wabi=16 would silently miss ABI 16 vs 17 layout mismatches (select g++ 12+ via -ccbin or NVCC_CCBIN)" >&2
  exit 2
fi

nvcc_bin=$(command -v nvcc 2>/dev/null || true)
[ -n "$nvcc_bin" ] || { echo "check_param_layout.sh: nvcc not found on PATH" >&2; exit 2; }
nvcc_real=$(readlink -f "$nvcc_bin" 2>/dev/null || printf '%s' "$nvcc_bin")
cupti=()
for root in "${CUDA_HOME:-}" "$(dirname "$(dirname "$nvcc_real")")" "$(dirname "$(dirname "$nvcc_bin")")"; do
  if [ -n "$root" ] && [ -f "$root/extras/CUPTI/include/cupti.h" ]; then
    cupti=(-I"$(cd "$root/extras/CUPTI/include" && pwd -P)")
    break
  fi
done

D=$(mktemp -d) || exit 2; trap 'rm -rf "$D"' EXIT
if ! nvcc --dryrun --keep --keep-dir "$D" -c -std=c++17 -gencode "arch=compute_$A,code=sm_$A" -use_fast_math \
  --default-stream per-thread ${cupti[@]+"${cupti[@]}"} ${extra[@]+"${extra[@]}"} \
  -Xcompiler -Wabi=16 "$U" -o "$D/o.o" 2>&1 | sed 's/^#\$ //' > "$D/cmds"; then
  cat "$D/cmds" >&2
  echo "$U: nvcc --dryrun failed" >&2
  exit 2
fi
{ grep -E '^[A-Z_]+=' "$D/cmds" || true; } | sed 's/"//g; s/=\(.*\)$/="\1"/' > "$D/env"
{ grep -E '\.ii"|cudafe1\.cpp|stub\.c' "$D/cmds" || true; } \
  | { grep -vE '^("([^"]*/)?|([^[:space:]"]*/)?)(cicc|ptxas|fatbinary|nvlink|rm)(\.exe)?"?([[:space:]]|$)' || true; } > "$D/run"
[ -s "$D/run" ] || { echo "no host commands found for $U" >&2; exit 2; }
set -a; . "$D/env"; set +a
: > "$D/$(basename "$U" .cu).cudafe1.stub.c"
D="$D" awk '
  BEGIN { d = ENVIRON["D"]; pat = "-c -x c++ " }
  {
    i = index($0, pat)
    if (i > 0) {
      $0 = substr($0, 1, i - 1) "-fsyntax-only -I\"" d "\" -iquote \"" d "\" -x c++ " substr($0, i + length(pat))
    }
    print
  }
' "$D/run" > "$D/run.tmp" && mv "$D/run.tmp" "$D/run"
if ! bash -e "$D/run" > "$D/log" 2>&1; then
  grep -m5 error "$D/log" >&2 || tail -n 10 "$D/log" >&2
  echo "$U: the host half did not compile" >&2
  exit 2
fi
{ grep -E '\[-Wabi(=[0-9]+)?\]' "$D/log" || true; } | sed -E 's/^.*warning: //' | sort -u > "$D/found"
if [ -s "$D/found" ]; then
  cat "$D/found"
  exit 1
fi
echo "$U: one layout"

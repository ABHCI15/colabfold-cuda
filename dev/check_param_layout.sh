#!/usr/bin/env bash
# Names every class whose layout g++ 11 and g++ 12 give differently. nvcc's device compiler agrees with the newer one,
# so a kernel parameter block on this list is read from other places than an older host compiler wrote it to.
# The cure: alignas(alignof(Base)) on the first new member of the block that extends another (af3/src/gridbias90.cuh).
#
#   dev/check_param_layout.sh af3/src/gout90_tu.cu [90a]
#
# Runs only the host half of nvcc, with -Wabi=16, so it needs g++ 12 or newer and no GPU. Exit 1 if anything is named.
U=${1:?usage: dev/check_param_layout.sh <unit.cu> [arch]}; A=${2:-90a}
cd "$(dirname "$0")/.." || exit 2
D=$(mktemp -d) || exit 2; trap 'rm -rf "$D"' EXIT
nvcc --dryrun --keep --keep-dir "$D" -c -std=c++17 -gencode arch=compute_$A,code=sm_$A -use_fast_math \
  --default-stream per-thread -DLF_AF3_ALL=1 -Xcompiler -Wabi=16 "$U" -o "$D/o.o" 2>&1 | sed 's/^#\$ //' > "$D/cmds"
grep -E "^[A-Z_]+=" "$D/cmds" | sed 's/"//g; s/=\(.*\)$/="\1"/' > "$D/env"
grep -E "\.ii\"|cudafe1.cpp|stub.c" "$D/cmds" | grep -vE "cicc|ptxas|fatbinary|nvlink|^rm" > "$D/run"
[ -s "$D/run" ] || { echo "no host commands found for $U"; exit 2; }
set -a; . "$D/env"; set +a
: > "$D/$(basename "$U" .cu).cudafe1.stub.c"
sed -i -E "s#-c -x c\+\+ #-fsyntax-only -I$D -iquote $D -x c++ #" "$D/run"
bash "$D/run" > "$D/log" 2>&1 || { grep -m5 error "$D/log"; echo "$U: the host half did not compile"; exit 2; }
grep Wabi "$D/log" | sed -E 's/^.*warning: //' | sort -u > "$D/found"
cat "$D/found"; [ ! -s "$D/found" ] && echo "$U: one layout"

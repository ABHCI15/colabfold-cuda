#!/usr/bin/env bash
# build.sh compiles an attention unit that af3 and af2 both link once (hold_object, take_or_compile). Fake compilers, no GPU.
set -euo pipefail
unset NVCC_CCBIN NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
here="$(cd "$(dirname "$0")/.." && pwd)"; TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
sandbox() {
  local r="$TMP/$1"
  mkdir -p "$r"/{af3,af2,ef2}/src "$r"/cpp/featurise "$r"/cpp/rfd4p/{featurise,src} "$r"/omm/relax "$r"/cpp/relax "$r"/bin
  sed "s|/tmp/localfold-cuda-build|$r/build-marker|g" "$here/build.sh" > "$r/build.sh"
  for f in cpp/featurise/{featurise.cpp,standalone.cpp,a.h,a.inc} cpp/rfd4p/featurise/{featurise.cpp,a.h,a.inc,assign-probe.cpp,superpose-probe.cpp} \
           cpp/rfd4p/src/{assign.h,superpose.h,schedule.h,metrics_tags.h} cpp/a.h ef2/src/{a.inc,a.cuh} af3/src/{a.cuh,a.h} omm/relax/relax_lib.cu \
           af3/src/{af3,flash90_one_tu,flash90_two_tu,gout90_tu,tout90_tu,tout90_hot_tu,opmfused90_tu}.cu af2/src/{af2,kshard1_tu}.cu ef2/src/ef2.cu; do echo "// $f" > "$r/$f"; done
  echo '#ifdef LF_TLS' >> "$r/af3/src/flash90_two_tu.cu"
  printf '%s\n' '#!/bin/sh' 'exit 1' > "$r/bin/nvidia-smi"
  cat > "$r/bin/g++" <<'E'
#!/usr/bin/env bash
out=""; while [ $# -gt 0 ]; do if [ "$1" = -o ]; then out="$2"; shift; fi; shift; done
[ -z "$out" ] || { echo object > "$out"; chmod +x "$out"; }
E
  cat > "$r/bin/nvcc" <<'E'
#!/usr/bin/env bash
dir="$(dirname "$0")"; all=" $* "; src=""; out=""
while [ $# -gt 0 ]; do case "$1" in -o) out="$2"; shift ;; *.cu) src="$1" ;; esac; shift; done
if [[ $all == *" -E "* ]]; then cat "$src"; ! grep -q LF_TLS "$src" || [[ $all != *LF_TLS* ]] || echo differs; exit 0; fi
if [ -n "$src" ]; then
  port=af3; [[ $all != *LF_TLS* && $out != *cf-af2* ]] || port=af2; [[ $out != *cf-ef2* ]] || port=ef2
  echo "$port $(basename "$src" .cu)" >> "$dir/calls"
  if [[ $all == *" -DLF_BUILD_NO_H90_ATTN=1 "* ]]; then echo "$port $(basename "$src" .cu)" >> "$dir/no90"; fi
  if [[ $all == *" -DLF_AF2_ONLY=1 "* ]]; then echo "$(basename "$src" .cu)" >> "$dir/only"; fi
  if [ -f "$dir/fail" ] && [ "$port $(basename "$src" .cu)" = "$(cat "$dir/fail")" ]; then exit 1; fi
fi
[ -z "$out" ] || { echo "$port" > "$out"; chmod +x "$out"; }
E
  chmod +x "$r"/bin/*; echo "$r"
}
run() { local r="$1"; shift; : > "$r/bin/calls"; PATH="$r/bin:/usr/bin:/bin" timeout 60 bash "$r/build.sh" --archs="${test_archs:-90a}" "$@" > "$r/out" 2>&1; }
calls() { grep flash90 "$1/bin/calls" | sort | paste -sd';' || true; }
want() { [ "$2" = "$3" ] || { echo "FAIL $1: $2, not $3" >&2; exit 1; }; }

both() {        # the unit of one text once, the other twice, whatever the order of the ports; both programs are there
  local r; r="$(sandbox both)"; run "$r" af2 af3 || { cat "$r/out" "$r/build.log"; exit 1; }
  [ ! -s "$r/bin/only" ] || { echo "FAIL: LF_AF2_ONLY in shared build" >&2; exit 1; }
  want both "$(calls "$r")" "af2 flash90_two_tu;af3 flash90_one_tu;af3 flash90_two_tu"
  [ -x "$r/cf-af3" ] && [ -x "$r/cf-af2" ]; want "left over" "$(ls -d "$r"/.jobs.* "$r"/cf-*.o 2>/dev/null || true)" ""
}
alone() {       # af2 alone, and af2 beside an af3 that is up to date, compile their own
  local r; r="$(sandbox alone)"; run "$r" af2; want alone "$(calls "$r")" "af2 flash90_one_tu;af2 flash90_two_tu"
  want "standalone AF2" "$(grep -E '^(af2|kshard1_tu|flash90_one_tu)$' "$r/bin/only" | sort | paste -sd';')" "af2;flash90_one_tu;kshard1_tu"
  run "$r" af3; want "af3 alone" "$(calls "$r")" "af3 flash90_one_tu;af3 flash90_two_tu"
  echo '// edited' >> "$r/af2/src/af2.cu"; run "$r" af3 af2; want "af3 ready" "$(calls "$r")" "af2 flash90_one_tu;af2 flash90_two_tu"
}
failing() {     # af3 fails on the unit: af2 compiles its own, and the build fails
  local r; r="$(sandbox failing)"; echo "af3 flash90_one_tu" > "$r/bin/fail"
  if run "$r" af3 af2; then echo "FAIL: a failed af3 passed" >&2; exit 1; fi
  want failing "$(calls "$r")" "af2 flash90_one_tu;af2 flash90_two_tu;af3 flash90_one_tu;af3 flash90_two_tu"
  [ -x "$r/cf-af2" ] && [ ! -e "$r/cf-af3" ]
}
options() {     # same preprocessed source, different code generation in each port
  local r; r="$(sandbox options)"
  echo "--maxrregcount=64" > "$r/af3/options"
  echo "--maxrregcount=80" > "$r/af2/options"
  NVCC_APPEND_FLAGS=--options-file=options run "$r" af3 af2
  want options "$(calls "$r")" "af2 flash90_one_tu;af2 flash90_two_tu;af3 flash90_one_tu;af3 flash90_two_tu"
  [ -x "$r/cf-af3" ] && [ -x "$r/cf-af2" ]
}
targets() {
  local r test_archs
  r="$(sandbox targets)"
  for f in flash90_4x4_8_tu flash90_4x4_8_hot_tu flash90_4x4_16_hot_tu flash90_long flash90_d32_tu tok90_tu kshard1_tu diffusion_driver_tu; do
    echo "// $f" > "$r/af3/src/$f.cu"
  done
  test_archs="80 120"
  run "$r" af3 af2
  # The root holds the dispatcher. Blackwell's selector itself lives in the hot unit.
  want "8-bit dispatcher" "$(grep -c ' flash90_4x4_8_tu$' "$r/bin/calls")" 1
  want "Blackwell selector" "$(grep -c ' flash90_4x4_8_hot_tu$' "$r/bin/calls")" 1
  want "selector target flags" "$(grep -c ' flash90_4x4_8_hot_tu$' "$r/bin/no90")" 1
  if grep -Eq ' (flash90_4x4_16_hot_tu|flash90_long|flash90_d32_tu|tok90_tu)$' "$r/bin/calls"; then return 1; fi
  want stubs "$(grep -E ' (af[23]|kshard1_tu|diffusion_driver_tu)$' "$r/bin/no90" | sort | paste -sd';')" \
    "af2 af2;af2 kshard1_tu;af3 af3;af3 diffusion_driver_tu;af3 kshard1_tu"
  : > "$r/bin/no90"
  test_archs="80 90a 120"
  run "$r" af3 af2
  [ ! -s "$r/bin/no90" ]
  want "mixed hot unit" "$(grep -c ' flash90_4x4_8_hot_tu$' "$r/bin/calls")" 1
  want mixed "$(grep -Ec ' (flash90_4x4_16_hot_tu|flash90_long|flash90_d32_tu|tok90_tu)$' "$r/bin/calls")" 4
  test_archs=89
  NVCC_APPEND_FLAGS="-gencode arch=compute_90a,code=sm_90a" run "$r" af3
  [ ! -s "$r/bin/no90" ]
  want appended "$(grep -c ' tok90_tu$' "$r/bin/calls")" 1
}
pids=(); for t in both alone failing options targets; do $t & pids+=($!); done
ok=0; for p in "${pids[@]}"; do wait "$p" || ok=1; done; [ $ok = 0 ] && echo "PASS test_build_share"

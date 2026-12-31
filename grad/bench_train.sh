#!/bin/bash
# The README's training table, on this machine's card: train-of3 built for the card nvidia-smi reports (sm_80 an A100,
# sm_90 a GH200/H100, sm_100 a B200, sm_120 an RTX PRO 6000 - a binary built for an older card runs its hand-written
# kernels from JIT-compiled PTX), then one training step timed at each crop on 1AON (whole, a synthetic 1024-row
# alignment), 48 diffusion samples, no recycles - the third step's time and the card's peak memory:
#
#   bash grad/bench_train.sh [--dir=<work dir>] [--python=<python3>] [crop ...]   (default crops 256 384 512 640 768)
#
# Needs nvcc, NCCL's header and library (or pip's nvidia-nccl), and a python3 with gemmi and rdkit (make_of3_example.py's
# imports). The OpenBind-0 weights and
# wwPDB's component dictionary come by cpp/featurise/fetch-weights; 1AON from the RCSB. --offload-pairs is used only
# where a crop does not fit without it (it parks each block's pair in host memory: free over a GH200's C2C link, ~7 GB
# a step across PCIe at 512 tokens).
set -uo pipefail
usage() {
  echo "usage: bash grad/bench_train.sh [--dir=<work dir>] [--python=<python3>] [crop ...]"
}
work=/tmp/of3-train-bench; py=python3; crops=()
for a in "$@"; do
  case "$a" in
    -h|--help) usage; exit 0 ;;
    --dir=?*) work="${a#--dir=}" ;;
    --dir=|--dir) echo "bench_train.sh: --dir requires a non-empty value (--dir=<work dir>)" >&2; usage >&2; exit 1 ;;
    --python=?*) py="${a#--python=}" ;;
    --python=|--python) echo "bench_train.sh: --python requires a non-empty value (--python=<python3>)" >&2; usage >&2; exit 1 ;;
    -[0-9]*) echo "bench_train.sh: invalid crop size '$a' (expected a positive integer)" >&2; usage >&2; exit 1 ;;
    -*) echo "bench_train.sh: unknown option '$a'" >&2; usage >&2; exit 1 ;;
    *)
      if [[ ! "$a" =~ ^[1-9][0-9]{0,8}$ ]]; then
        echo "bench_train.sh: invalid crop size '$a' (expected a positive integer 1..999999999)" >&2
        usage >&2
        exit 1
      fi
      crops+=("$a")
      ;;
  esac
done
[ ${#crops[@]} -gt 0 ] || crops=(256 384 512 640 768)
if [ -n "${CUDA_VISIBLE_DEVICES+x}" ]; then
  first="${CUDA_VISIBLE_DEVICES%%,*}"
  if [[ "$first" == MIG-* ]]; then
    echo "bench_train.sh: MIG devices in CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES' are not supported by nvidia-smi --query-gpu" >&2
    exit 1
  fi
  # The driver resolves unique GPU UUID prefixes as well as full UUIDs.
  if [[ ! "$first" =~ ^([0-9]+|GPU-[0-9A-Fa-f][0-9A-Fa-f-]*)$ ]]; then
    echo "bench_train.sh: no visible GPU in CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES'" >&2
    exit 1
  fi
fi
[[ "$work" == /* || "$work" == [A-Za-z]:/* ]] || work="$PWD/$work"
[[ "$py" == */* && "$py" != /* && "$py" != [A-Za-z]:/* ]] && py="$PWD/$py"
cd -- "$(dirname -- "$0")/.." || exit 1   # (this repository's root)
# CUDA logical 0 is the training device. Resolve it after the driver has
# applied CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER. Numeric ordinals can
# differ from nvidia-smi indices even with no explicit visibility mask.
gpu=$("$py" - <<'PY_GPU'
import ctypes as ct
import sys

def check(call, *args):
    rc = call(*args)
    if rc:
        sys.exit(f"bench_train.sh: {call.__name__} returned CUDA error {rc}")

try:
    driver = ct.WinDLL("nvcuda.dll") if sys.platform == "win32" else ct.CDLL("libcuda.so.1")
except OSError as err:
    sys.exit(f"bench_train.sh: {err}")
device = ct.c_int()
bus = ct.create_string_buffer(32)
check(driver.cuInit, 0)
check(driver.cuDeviceGet, ct.byref(device), 0)
check(driver.cuDeviceGetPCIBusId, bus, len(bus), device)
sys.stdout.write(bus.value.decode("ascii"))
PY_GPU
) || {
  echo "bench_train.sh: cannot resolve CUDA device 0 (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset})" >&2
  exit 1
}
if [[ ! "$gpu" =~ ^[[:xdigit:]]{4,8}:[[:xdigit:]]{2}:[[:xdigit:]]{2}[.][0-7]$ ]]; then
  echo "bench_train.sh: expected CUDA device 0 PCI bus ID, got '$gpu'" >&2
  exit 1
fi
mkdir -p -- "$work" || exit 1
"$py" -c "import gemmi, rdkit" 2>/dev/null || {
  echo "missing python modules: pip install gemmi rdkit" >&2; exit 1; }
cc_raw="$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader)" || {
  echo "bench_train.sh: nvidia-smi failed for GPU '$gpu'" >&2; exit 1; }
cc="$(printf '%s\n' "$cc_raw" | head -1 | tr -d '.[:space:]')"
if [[ ! "$cc" =~ ^[0-9]+$ ]]; then
  echo "bench_train.sh: unexpected compute_cap '$cc_raw' for GPU '$gpu'" >&2
  exit 1
fi
nvidia-smi -i "$gpu" --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1
git log --oneline -1 2>/dev/null
nccl_inc=(); nccl_lib=()
if [ ! -e /usr/include/nccl.h ]; then
  # nvidia-nccl-cu12 ships as a namespace package (no __init__.py, so __file__ is None): __path__ finds both layouts
  NCCL=$("$py" -c "import nvidia.nccl as m, os; print(os.path.dirname(m.__file__) if m.__file__ else m.__path__[0])" 2>/dev/null || true)
  [ -n "$NCCL" ] || { echo "no NCCL: install libnccl-dev, or pip install nvidia-nccl-cu12" >&2; exit 1; }
  nccl_inc=("-I$NCCL/include")
  nccl_lib=("-L$NCCL/lib" "-Xlinker" "-rpath=$NCCL/lib")
  if [ ! -e "$NCCL/lib/libnccl.so" ]; then
    nccl_so=""
    for cand in "$NCCL"/lib/libnccl.so.*; do
      if [ -e "$cand" ]; then nccl_so="$cand"; break; fi
    done
    [ -n "$nccl_so" ] || { echo "bench_train.sh: no libnccl.so.* found in $NCCL/lib" >&2; exit 1; }
    ln -sf "$nccl_so" "$NCCL/lib/libnccl.so" || { echo "bench_train.sh: failed to symlink $NCCL/lib/libnccl.so" >&2; exit 1; }
  fi
fi
echo "building train-of3 for sm_$cc"
nvcc -std=c++17 "-arch=sm_$cc" -O2 --default-stream per-thread ${nccl_inc[@]+"${nccl_inc[@]}"} grad/train_of3.cu -o "$work/train-of3" -lcublas -lcublasLt -ldl -lcurand ${nccl_lib[@]+"${nccl_lib[@]}"} -lnccl > "$work/build.log" 2>&1 || { tail -20 "$work/build.log"; exit 1; }
bash build.sh featurise > "$work/build-featurise.log" 2>&1 || { tail -20 "$work/build-featurise.log"; exit 1; }
if ! bundle=$(cpp/featurise/fetch-weights --weights-dir="$work/weights" openbind0 | awk '/^openbind0: / { if (!seen) { sub(/^openbind0: /, ""); print; seen=1 } }'); then
  echo "fetching the OpenBind-0 weights failed" >&2
  exit 1
fi
[ -n "$bundle" ] || { echo "fetching the OpenBind-0 weights failed" >&2; exit 1; }
cpp/featurise/fetch-weights --weights-dir="$work/weights" ccd > /dev/null || {
  echo "bench_train.sh: fetching the CCD dictionary failed" >&2
  exit 1
}
mkdir -p ccd || { echo "bench_train.sh: failed to create ccd directory" >&2; exit 1; }
if [ ! -s ccd/components.cif ]; then
  tmp_ccd=$(mktemp ccd/.components.cif.XXXXXX) || exit 1
  if ! cp "$work/weights/ccd/components.cif" "$tmp_ccd" || [ ! -s "$tmp_ccd" ] || ! mv -f "$tmp_ccd" ccd/components.cif; then
    rm -f "$tmp_ccd"
    echo "bench_train.sh: failed to stage ccd/components.cif" >&2
    exit 1
  fi
fi
ex="$work/1aon"
if [ ! -s "$ex/example.txt" ]; then
  tmp_cif=$(mktemp "$work/1aon.cif.XXXXXX") || exit 1
  if ! curl -sfL https://files.rcsb.org/download/1AON.cif.gz | gunzip > "$tmp_cif" || [ ! -s "$tmp_cif" ] || ! mv -f "$tmp_cif" "$work/1aon.cif"; then
    rm -f "$tmp_cif"
    echo "bench_train.sh: failed to download 1AON.cif.gz" >&2
    exit 1
  fi
  if ! "$py" grad/make_of3_example.py "$work/1aon.cif" "$ex" --family=openbind0 --whole | tail -1; then
    rm -rf "$ex"
    echo "bench_train.sh: make_of3_example.py failed" >&2
    exit 1
  fi
  if ! "$py" grad/synth_a3m.py "$work/1aon.cif" "$work/a3m" "$ex/job.json"; then
    rm -rf "$ex"
    echo "bench_train.sh: synth_a3m.py failed" >&2
    exit 1
  fi
  rm -rf "$ex" || exit 1
  if ! "$py" grad/make_of3_example.py "$work/1aon.cif" "$ex" --family=openbind0 --whole --a3m-dir="$work/a3m" | tail -1 || [ ! -s "$ex/example.txt" ]; then
    rm -rf "$ex"
    echo "bench_train.sh: make_of3_example.py (--a3m-dir) failed" >&2
    exit 1
  fi
fi
if ! head -1 "$ex/example.txt" > "$work/big1.txt" || [ ! -s "$work/big1.txt" ]; then
  echo "bench_train.sh: failed to write $work/big1.txt" >&2
  exit 1
fi
W=""
cleanup() {
  if [ -n "$W" ]; then
    kill "$W" 2>/dev/null || true
    wait "$W" 2>/dev/null || true
    W=""
  fi
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM
# the bundle's precision is part of a result: the fetcher's default for OpenBind-0 is int8, and a float32 bundle is
# a different measurement. "device peak" is nvidia-smi's memory.used sampled every 0.2 s - the context, the library
# workspaces and every allocation outside the arena are in it, and MiB/1024 is not the decimal GB --mem prints.
bundle_file=$bundle
if [ -d "$bundle" ]; then
  # A shared weights directory can also contain unrelated models.
  candidates=("$bundle"/openbind0.*.bin.zst)
  if [ "${#candidates[@]}" -eq 1 ] && [ -f "${candidates[0]}" ]; then
    bundle_file=${candidates[0]}
  fi
fi
bundle_name=$(basename -- "$bundle_file")
bundle_prec=unknown
if [[ $bundle_name =~ ^openbind0\.([a-z0-9]+)\.bin(\.zst)?$ ]]; then bundle_prec=${BASH_REMATCH[1]}; fi
printf "bundle %s (%s), device peak sampled from nvidia-smi every 0.2 s\n" "$bundle_name" "$bundle_prec"
printf "| tokens | step (s) | device peak (GiB) | pairs | chunk |\n|---:|---:|---:|---|---:|\n"
for n in "${crops[@]}"; do
  ms=""
  for off in "" "--offload-pairs"; do
    : > "$work/mem.txt" || exit 1
    (while true; do nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.2; done) >> "$work/mem.txt" & W=$!
    log="$work/t$n.txt"
    off_args=()
    [ -n "$off" ] && off_args=("$off")
    timeout 3600 "$work/train-of3" --bundle="$bundle" --family=openbind0 --examples="$work/big1.txt" --steps=1 --batch=4 --samples=48 \
      --sample-batch=auto --max-recycles=0 --crop="$n" --warmup=1 --tf32 --bf16 --bf16-confidence ${off_args[@]+"${off_args[@]}"} > "$log" 2>&1
    rc=$?
    cleanup
    # Step 2 is timed before the final update. Only a completed run supplies a measurement.
    if [ "$rc" -ne 0 ]; then
      # Only the allocation errors from grad/core.cuh and af3/src/common.cuh warrant offloading.
      if [ "$rc" -eq 1 ] &&
         grep -Eq ':[0-9]+ out of memory( |$)|^CUDA out of memory |^out of device memory:|on the device: out of memory ' "$log"; then
        continue
      fi
      echo "train-of3 failed for crop $n (exit $rc, see $log)" >&2
      tail -20 "$log" >&2
      exit "$rc"
    fi
    # Each example logs its own width just before the timing. Do not pair
    # the third example's time with the fourth one's width.
    if ! result=$(awk 'match($0, /[0-9]+ samples a batch at most/) { chunk = substr($0, RSTART, RLENGTH) + 0 }
                   /^step +2 / && $NF == "ms" && $(NF-1) ~ /^[0-9]+$/ { print $(NF-1), (chunk ? chunk : "-"); count++ }
                   /^step +[0-9]+ / { chunk = 0 }
                   END { if (count != 1) exit 1 }' "$log"); then
      echo "train-of3 expected one step 2 timing for crop $n (see $log)" >&2
      exit 1
    fi
    read -r ms chunk <<<"$result"
    break
  done
  if [ -z "$ms" ]; then echo "| $n | out of memory | | | |"; break; fi
  # Missing or unsupported memory readings are distinct from a measured zero.
  awk -v n="$n" -v ms="$ms" -v o="${off:-on the card}" -v c="${chunk:--}" '
    /^[[:space:]]*[0-9]+[[:space:]]*$/ { if (!seen || $1 + 0 > peak) peak = $1 + 0; seen = 1 }
    END { printf "| %d | %.2f | %s | %s | %s |\n", n, ms / 1000, seen ? sprintf("%.1f", peak / 1024) : "N/A", o, c }
  ' "$work/mem.txt" || exit 1
done

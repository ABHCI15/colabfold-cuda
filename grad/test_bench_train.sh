#!/usr/bin/env bash
# Exercise the benchmark's timing and retry decisions without CUDA, weights or downloads.
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/grad" "$tmp/bin" "$tmp/ccd" "$tmp/cpp/featurise" "$tmp/lib" "$tmp/work/1aon"
cp "$(dirname "$0")/bench_train.sh" "$tmp/grad/"
cd "$tmp"
export PATH="$PWD/bin:$PATH"
unset CUDA_VISIBLE_DEVICES
touch build.sh lib/libnccl.so
echo cached > ccd/components.cif
echo cached > work/1aon/example.txt
printf '#!/bin/bash\nif [ "$1" = - ]; then cat >/dev/null; echo 0000:65:00.0; else echo "$PWD"; fi\n' > bin/mock-python
printf '#!/bin/bash\nexit 0\n' > bin/nvcc
printf '#!/bin/bash\necho 1024\n' > bin/nvidia-smi
printf '#!/bin/bash\necho "openbind0: mock"\n' > cpp/featurise/fetch-weights
cat > bin/timeout <<'MOCK'
#!/usr/bin/env bash
mode=direct
case " $* " in *" --offload-pairs "*) mode=offload ;; esac
echo "$mode" >> calls
case "$MODE" in
  error) echo "train-of3: no examples" >&2; exit 1 ;;
  timeout) echo "step    2  loss 0.1  1234 ms"; exit 124 ;;
  missing) echo "step    1  loss 0.1  321 ms"; exit 0 ;;
  duplicate) echo "step    2  loss 0.1  4321 ms" ;;
  retry) if [ "$mode" = direct ]; then echo "grad/core.cuh:144 out of memory (driver 2)" >&2; exit 1; fi ;;
  oom) echo "out of device memory: scratch wants 4 GB" >&2; exit 1 ;;
esac
echo "step    2  loss 0.1  1234 ms"
if [ "$MODE" = late ]; then echo "CUDA invalid argument at grad/test.cu:1" >&2; exit 1; fi
if [ "$MODE" = late_oom ] && [ "$mode" = direct ]; then echo "CUDA out of memory at test.cu:1" >&2; exit 1; fi
MOCK
chmod +x bin/* cpp/featurise/fetch-weights

check() {
  : > calls
  rc=0
  MODE="$1" bash grad/bench_train.sh --dir=work --python=mock-python 256 > out 2> err || rc=$?
  if [ "$rc" != "$2" ] || [ "$(paste -sd ' ' calls)" != "$3" ] ||
     ! grep -Fq -- "$4" out err || { [ "$rc" != 0 ] && grep -q '^| 256 ' out; }; then
    echo "Unexpected result for $1 (exit $rc)" >&2
    cat calls out err >&2
    exit 1
  fi
}
check error 1 direct "no examples"
check late 1 direct "CUDA invalid argument"
check timeout 124 direct "exit 124"
check missing 1 direct "expected one step 2 timing"
check duplicate 1 direct "expected one step 2 timing"
check success 0 direct "| 256 | 1.23 |"
check retry 0 "direct offload" "| --offload-pairs |"
check late_oom 0 "direct offload" "| --offload-pairs |"
check oom 0 "direct offload" "| 256 | out of memory |"
echo "PASS test_bench_train"

#!/usr/bin/env bash
# From the repository root: bash grad/port_archive.sh af3 /tmp/grad-af3.a 80 16 [-DNAME=value ...]
# Float32 gates include the port headers directly. They own the kernels guarded
# by LF_OWN, but calls to separately compiled launchers still need those units.
set -eu
if (( $# < 4 )); then
  echo "usage: bash grad/port_archive.sh PORT OUT.a SM JOBS [-DNAME=value ...]" >&2
  exit 1
fi
port=$1 out=$2 sm=$3 jobs_limit=$4
shift 4
[[ $sm =~ ^[0-9]+a?$ && $jobs_limit =~ ^[1-9][0-9]*$ ]] || { echo "bad SM or job count" >&2; exit 1; }
# Match each gate's default stream and math, including the port's fp8pair.cu.
# A release object may use fast math or exclude a host launcher needed here.
nv=(nvcc -O1 -std=c++17 "-arch=sm_$sm" "$@")
case "$port" in
  af2) ;;
  af3) nv+=(--default-stream per-thread) ;;
  *) echo "unknown gradient port $port" >&2; exit 1 ;;
esac

work=$(mktemp -d "$out.tmp.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
objects=()
for src in "$port"/src/*.cu; do
  base=${src##*/}
  case "$base" in
    "$port".cu|*_driver_tu.cu|kshard*_tu.cu) continue ;;
  esac
  obj="$work/${base%.cu}.o"
  objects+=("$obj")
  while (( $(jobs -rp | wc -l) >= jobs_limit )); do wait -n || :; done
  # wait -n can reap any job. Only a successful compile publishes a marker.
  ( "${nv[@]}" -c "$src" -o "$obj" > "$obj.log" 2>&1 && : > "$obj.ok" ) &
done
wait
failed=0
for obj in "${objects[@]}"; do
  [[ ! -f "$obj.ok" ]] || continue
  echo "failed to build ${obj##*/} for grad/$port" >&2
  cat "$obj.log" >&2
  failed=1
done
(( failed == 0 && ${#objects[@]} > 0 )) || exit 1
# Always create a fresh index. Updating an old archive keeps retired members.
ar rcs "$work/port.a" "${objects[@]}"
mv "$work/port.a" "$out"

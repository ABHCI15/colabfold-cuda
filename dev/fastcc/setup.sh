# source setup.sh <cache dir> [arch, as nvidia-smi would name it: 90 for an H100] : the cached nvcc first on PATH.
# With the arch, build.sh (run WITHOUT --archs) builds as on that card itself: no second pass for a newer card's PTX.
# Re-sourcing should replace our wrapper and optional nvidia-smi, including
# when the caller has prepended a different CUDA toolkit in the meantime.
if [[ -n ${FASTCC_BIN:-} ]]; then
  _fastcc_path=":$PATH:"
  _fastcc_path=${_fastcc_path//:"$FASTCC_BIN":/:}
  _fastcc_path=${_fastcc_path#:}
  export PATH=${_fastcc_path%:}
  unset _fastcc_path
fi
_fastcc_nvcc=$(command -v nvcc) || { echo 'fastcc: nvcc not found on PATH' >&2; return 1; }
FASTCC_REAL=$(readlink -f "$_fastcc_nvcc") || return 1
unset _fastcc_nvcc
export FASTCC_REAL FASTCC_DIR="$1"
_r=$(dirname "$(dirname "$FASTCC_REAL")"); _w=$(mktemp -d) || return 1
mkdir -p "$_w/bin"; ln -s "$_r/extras" "$_w/extras"; ln -s "$_r/bin/ptxas" "$_w/bin/ptxas"
# build.sh locates libcudart_static.a relative to this wrapper for its direct g++ link.
for _libdir in lib64 targets lib; do
  [ ! -d "$_r/$_libdir" ] || ln -s "$_r/$_libdir" "$_w/$_libdir"
done
unset _libdir
install -m 755 "$(dirname "${BASH_SOURCE[0]}")/nvcc" "$_w/bin/nvcc"
[ -z "${2:-}" ] || { printf '#!/bin/bash\n[[ "$*" == *compute_cap* ]] && echo %s.%s\nexit 0\n' ${2%?} ${2: -1} > "$_w/bin/nvidia-smi"; chmod 755 "$_w/bin/nvidia-smi"; }
export FASTCC_BIN="$_w/bin"
export PATH="$FASTCC_BIN:$PATH"

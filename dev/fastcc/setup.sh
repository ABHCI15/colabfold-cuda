# source setup.sh <cache dir> [arch, as nvidia-smi would name it: 90 for an H100] : the cached nvcc first on PATH.
# With the arch, build.sh (run WITHOUT --archs) builds as on that card itself: no second pass for a newer card's PTX.
export FASTCC_REAL=$(readlink -f "$(command -v nvcc)") FASTCC_DIR=$1
_r=$(dirname "$(dirname "$FASTCC_REAL")"); _w=$(mktemp -d); mkdir -p $_w/bin; ln -s $_r/extras $_w/extras; ln -s $_r/bin/ptxas $_w/bin/ptxas
# build.sh locates libcudart_static.a relative to this wrapper for its direct g++ link.
for _libdir in lib64 targets lib; do
  [ ! -d "$_r/$_libdir" ] || ln -s "$_r/$_libdir" "$_w/$_libdir"
done
unset _libdir
install -m 755 "$(dirname "${BASH_SOURCE[0]}")/nvcc" $_w/bin/nvcc
[ -z "${2:-}" ] || { printf '#!/bin/bash\n[[ "$*" == *compute_cap* ]] && echo %s.%s\nexit 0\n' ${2%?} ${2: -1} > $_w/bin/nvidia-smi; chmod 755 $_w/bin/nvidia-smi; }
export PATH=$_w/bin:$PATH

# source setup.sh <cache dir> [arch, as nvidia-smi would name it: 90 for an H100] : the cached nvcc first on PATH.
# With the arch, build.sh (run WITHOUT --archs) builds as on that card itself: no second pass for a newer card's PTX.
# Re-sourcing should replace our wrapper and optional nvidia-smi, including
# when the caller has prepended a different CUDA toolkit in the meantime.
if [ -z "${1:-}" ] || [ $# -gt 2 ]; then
  echo 'usage: source dev/fastcc/setup.sh <cache dir> [arch]' >&2
  return 1 2>/dev/null || exit 1
fi
_fastcc_cc=""
if [ -n "${2:-}" ]; then
  _fastcc_arch=$2
  case "$_fastcc_arch" in
    *[!0-9.]*)
      _fastcc_digits=${_fastcc_arch#sm_}
      case "$_fastcc_digits" in
        *[af]) _fastcc_digits=${_fastcc_digits%?} ;;
      esac
      case "$_fastcc_digits" in
        [1-9][0-9]|[1-9][0-9][0-9])
          _fastcc_major=${_fastcc_digits%?}
          _fastcc_cc="$_fastcc_major.${_fastcc_digits#$_fastcc_major}"
          ;;
      esac
      ;;
    [1-9][0-9]|[1-9][0-9][0-9])
      _fastcc_major=${_fastcc_arch%?}
      _fastcc_cc="$_fastcc_major.${_fastcc_arch#$_fastcc_major}"
      ;;
    [1-9].[0-9]|[1-9][0-9].[0-9])
      _fastcc_cc=$_fastcc_arch
      ;;
  esac
  unset _fastcc_arch _fastcc_digits _fastcc_major
  if [ -z "$_fastcc_cc" ]; then
    printf "fastcc: invalid arch '%s' (expected e.g. 80, 90, 90a, sm_90a, 9.0, 100a, 120a)\n" "$2" >&2
    unset _fastcc_cc
    return 1 2>/dev/null || exit 1
  fi
fi
if [ -n "${BASH_SOURCE:-}" ]; then
  _fastcc_self=$BASH_SOURCE
elif [ -n "${ZSH_VERSION:-}" ]; then
  eval '_fastcc_self=${(%):-%x}'
else
  _fastcc_self=$0
fi
_fastcc_src=$(dirname -- "$_fastcc_self")
unset _fastcc_self
if [ ! -f "$_fastcc_src/nvcc" ]; then
  echo "fastcc: wrapper not found at $_fastcc_src/nvcc" >&2
  unset _fastcc_cc _fastcc_src
  return 1 2>/dev/null || exit 1
fi
_fastcc_clean_path=${PATH:-}
if [ -n "${FASTCC_BIN:-}" ]; then
  _fastcc_path=":$_fastcc_clean_path:"
  while :; do
    case "$_fastcc_path" in
      *:"$FASTCC_BIN":*) _fastcc_path=${_fastcc_path%%:"$FASTCC_BIN":*}:${_fastcc_path#*:"$FASTCC_BIN":} ;;
      *) break ;;
    esac
  done
  _fastcc_path=${_fastcc_path#:}
  _fastcc_clean_path=${_fastcc_path%:}
  unset _fastcc_path
fi
if ! _fastcc_nvcc=$(PATH="$_fastcc_clean_path" command -v nvcc); then
  echo 'fastcc: nvcc not found on PATH' >&2
  unset _fastcc_cc _fastcc_src _fastcc_clean_path _fastcc_nvcc
  return 1 2>/dev/null || exit 1
fi
if ! _fastcc_real=$(readlink -f -- "$_fastcc_nvcc"); then
  unset _fastcc_cc _fastcc_src _fastcc_clean_path _fastcc_nvcc _fastcc_real
  return 1 2>/dev/null || exit 1
fi
unset _fastcc_nvcc
if ! mkdir -p -- "$1"; then
  unset _fastcc_cc _fastcc_src _fastcc_clean_path _fastcc_real
  return 1 2>/dev/null || exit 1
fi
case "$1" in
  /*|[A-Za-z]:/*|[A-Za-z]:\\*) _fastcc_dir=$1 ;;
  *)
    if ! _fastcc_dir=$(CDPATH= cd -- "./$1" && pwd); then
      unset _fastcc_cc _fastcc_src _fastcc_clean_path _fastcc_real _fastcc_dir
      return 1 2>/dev/null || exit 1
    fi
    ;;
esac
_fastcc_r=$(dirname -- "$(dirname -- "$_fastcc_real")")
if ! _fastcc_w=$(mktemp -d); then
  unset _fastcc_cc _fastcc_src _fastcc_clean_path _fastcc_real _fastcc_dir _fastcc_r _fastcc_w
  return 1 2>/dev/null || exit 1
fi
# mktemp may preserve a relative TMPDIR. Keep both wrappers on PATH after cd.
case "$_fastcc_w" in
  /*|[A-Za-z]:/*|[A-Za-z]:\\*) ;;
  *) _fastcc_w="$PWD/$_fastcc_w" ;;
esac
if ! mkdir -p -- "$_fastcc_w/bin" || ! install -m 755 -- "$_fastcc_src/nvcc" "$_fastcc_w/bin/nvcc" ||
   { [ -f "$_fastcc_src/preproc_key.py" ] && ! install -m 644 -- "$_fastcc_src/preproc_key.py" "$_fastcc_w/bin/preproc_key.py"; }; then
  rm -rf -- "$_fastcc_w"
  unset _fastcc_cc _fastcc_src _fastcc_clean_path _fastcc_real _fastcc_dir _fastcc_r _fastcc_w
  return 1 2>/dev/null || exit 1
fi
[ ! -e "$_fastcc_r/extras" ] || ln -s -- "$_fastcc_r/extras" "$_fastcc_w/extras"
[ ! -e "$_fastcc_r/bin/ptxas" ] || ln -s -- "$_fastcc_r/bin/ptxas" "$_fastcc_w/bin/ptxas"
# build.sh finds cuda.h for the mixed GPU probe and libcudart_static.a relative to nvcc.
for _fastcc_subdir in include lib64 targets lib; do
  [ ! -d "$_fastcc_r/$_fastcc_subdir" ] || ln -s -- "$_fastcc_r/$_fastcc_subdir" "$_fastcc_w/$_fastcc_subdir"
done
unset _fastcc_subdir
# Distro-packaged toolkits (/usr/bin/nvcc) put libcudart_static.a under /usr/lib/<arch>-linux-gnu.
case "$_fastcc_real" in
  /usr/bin/*)
    _fastcc_gnu_lib="/usr/lib/$(uname -m)-linux-gnu"
    if [ ! -f "$_fastcc_w/lib64/libcudart_static.a" ] && [ -f "$_fastcc_gnu_lib/libcudart_static.a" ]; then
      rm -rf -- "$_fastcc_w/lib64"
      ln -s -- "$_fastcc_gnu_lib" "$_fastcc_w/lib64"
    fi
    unset _fastcc_gnu_lib
    ;;
esac
if [ -n "$_fastcc_cc" ]; then
  if ! printf '#!/bin/bash\n[[ "$*" == *compute_cap* ]] && echo %s\nexit 0\n' "$_fastcc_cc" > "$_fastcc_w/bin/nvidia-smi" \
    || ! chmod 755 -- "$_fastcc_w/bin/nvidia-smi"; then
    rm -rf -- "$_fastcc_w"
    unset _fastcc_cc _fastcc_src _fastcc_clean_path _fastcc_real _fastcc_dir _fastcc_r _fastcc_w
    return 1 2>/dev/null || exit 1
  fi
fi
export FASTCC_REAL="$_fastcc_real"
export FASTCC_DIR="$_fastcc_dir"
export FASTCC_BIN="$_fastcc_w/bin"
export PATH="$FASTCC_BIN${_fastcc_clean_path:+:$_fastcc_clean_path}"
unset _fastcc_cc _fastcc_src _fastcc_clean_path _fastcc_real _fastcc_dir _fastcc_r _fastcc_w

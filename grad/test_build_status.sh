#!/usr/bin/env bash
# Exercise the parallel build phase and final summary without CUDA or model bundles.
set -eu
runner="$(dirname "$0")/run_gates.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/grad"
# check.sh includes the real archive setup. Keep this test independent of CUDA.
cat > "$tmp/grad/port_archive.sh" <<'MOCK_ARCHIVE'
[[ $1 == af2 || $1 == af3 ]] && [[ $3 == 80 && $4 == 2 ]] || exit 2
: > "$2"
MOCK_ARCHIVE
{
  sed '/^build grad\//,$d' "$runner"
  echo 'build grad/test-af3diff -O1 grad/test_af3diff.cu'
  echo 'build grad/test-flash -O1 grad/test_flash.cu'
  echo built
  tail -n 2 "$runner"
} > "$tmp/grad/check.sh"
cat > "$tmp/nvcc" <<'MOCK'
#!/usr/bin/env bash
while [ "$1" != -o ]; do shift; done
if [ "$2" = grad/test-af3diff ]; then
  case "$MODE" in
    fatal) echo 'nvcc fatal : Unsupported gpu architecture' >&2; exit 1 ;;
    silent) exit 137 ;;
    success) echo 'compiled with 0 errors' ;;
  esac
fi
touch "$2"
MOCK
chmod +x "$tmp/nvcc"
check() {
  rc=0
  PATH="$tmp:$PATH" MODE="$1" bash "$tmp/grad/check.sh" --jobs=2 > "$tmp/log" 2>&1 || rc=$?
  if [ "$rc" != "$2" ] || ! grep -qx "$3" "$tmp/log"; then
    echo "Unexpected result for $1 (exit $rc)" >&2
    cat "$tmp/log" >&2
    exit 1
  fi
}
check fatal 1 "SOME GATE FAILED"
grep -q 'nvcc fatal' "$tmp/log"
check silent 1 "SOME GATE FAILED"
grep -q 'test-af3diff' "$tmp/log"
check success 0 "ALL GATES PASS"
echo "PASS test_build_status"

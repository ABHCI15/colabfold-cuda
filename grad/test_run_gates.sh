#!/usr/bin/env bash
# Exercise the real runner and summary with mock gates, without building CUDA code.
set -eu
runner="$(dirname "$0")/run_gates.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
test_script="$tmp/mock.sh"
awk '/^fail=0$/ { copy=1 } copy { print } copy && /}$/ { exit }' "$runner" > "$test_script"
cat >> "$test_script" <<'EOF'
mock_gate() {
  echo "$1" >> calls
  case "$1" in
    flaky) if [ ! -e tried ]; then touch tried; echo FAIL >&2; return 1; fi ;;
    quiet) return 0 ;;
    silent_failure) return 1 ;;
  esac
  echo PASS
}
for gate in $GATES; do run mock_gate "$gate"; done
EOF
tail -n 2 "$runner" >> "$test_script"

check() {
  rm -f "$tmp/calls" "$tmp/tried"
  rc=0
  (cd "$tmp" && GATES="$1" bash mock.sh) > "$tmp/log" 2>&1 || rc=$?
  if [ "$rc" != "$2" ] || [ "$(paste -sd ' ' "$tmp/calls")" != "$1" ] ||
     ! grep -qx "$3" "$tmp/log"; then
    echo "Unexpected result for $1 (exit $rc)" >&2
    cat "$tmp/log" >&2
    exit 1
  fi
}
check "flaky pass" 1 "SOME GATE FAILED"
grep -qx FAIL "$tmp/log"
grep -qx PASS "$tmp/log"
check silent_failure 1 "SOME GATE FAILED"
check quiet 0 "ALL GATES PASS"
check pass 0 "ALL GATES PASS"
echo "PASS test_run_gates"

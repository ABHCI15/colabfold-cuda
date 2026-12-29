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

# The two-rank gate must check both exit statuses, even after a successful checksum.
mkdir "$tmp/grad"
{
  echo 'set -u; fail=0; ex=unused; set -- bundle family'
  sed -n '/^    rdv=/,/^    rm -rf .*rdv/p' "$runner" | sed 's|/dev/shm/|./|g'
  tail -n 2 "$runner"
} > "$tmp/pair.sh"
cat > "$tmp/grad/train-of3" <<'EOF_RANK'
#!/usr/bin/env bash
for arg; do case "$arg" in --rank=*) r=${arg#*=} ;; esac; done
case "$MODE:$r" in
  missing:1) exit 0 ;;
  failed:1) exit 23 ;;
  wrong:1) r=0 ;;
  mismatch:1) echo "rank 1: weights checksum 0  OUT OF SYNC" >&2; exit 0 ;;
esac
echo "rank $r: weights checksum 0  in sync" >&2
if [ "$MODE" = "late$r" ]; then exit 17; fi
EOF_RANK
chmod +x "$tmp/grad/train-of3"
for mode in ok failed late0 late1 missing mismatch wrong; do
  rc=0
  (cd "$tmp" && MODE=$mode bash pair.sh) > "$tmp/log" 2>&1 || rc=$?
  expected=1; message="SOME GATE FAILED"
  if [ "$mode" = ok ]; then expected=0; message="ALL GATES PASS"; fi
  if [ "$rc" != "$expected" ] || ! grep -qx "$message" "$tmp/log"; then
    echo "Unexpected two-rank result for $mode (exit $rc)" >&2
    cat "$tmp/log" >&2
    exit 1
  fi
done
echo "PASS test_run_gates"

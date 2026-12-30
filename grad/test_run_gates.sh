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
  echo 'set -u; fail=0; bundle=unused; ex=unused; set -- bundle family'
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

# Extract helper functions (if present) + the real boltz2 --source and rosettafold3 blocks from run_gates.sh.
extract_helpers() {
  echo 'set -u'
  awk '/^fail=0$/ { copy=1 } copy { print } copy && /^}$/ { exit }' "$runner"
  awk '/^run_producer\(\) \{/ { copy=1 } /^# AF2 against/ { copy=0 } copy { print }' "$runner"
}

# --- boltz2 --source / make_boltz2_map.py: dependency skip vs failed producer vs success ---
b2_root="$tmp/b2"
mkdir -p "$b2_root/grad" "$b2_root/fixtures" "$b2_root/bundle"
cat > "$b2_root/fixtures/6mrr-crystal.pdb" <<'EOF_PDB'
ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 10.00           C
EOF_PDB
{
  extract_helpers
  echo 'bundle=bundle; in=grad/data/af3-in-boltz2; set -- model-boltz2-f32 boltz2'
  awk '/^  if \[ \$2 = af3 \] \|\| \[ \$2 = boltz2 \]; then$/ { copy=1 } copy { print } copy && /^  fi$/ { exit }' "$runner"
  tail -n 2 "$runner"
} > "$b2_root/run_b2.sh"
for bin in train-of3 train-boltz2 train-boltz2-f64; do
  cat > "$b2_root/grad/$bin" <<EOF_BIN
#!/usr/bin/env bash
printf '%s %s\n' "$bin" "\$*" >> calls.log
echo PASS
EOF_BIN
  chmod +x "$b2_root/grad/$bin"
done

run_b2_case() {
  local mode=$1 expect_rc=$2 expect_msg=$3
  rm -rf "$b2_root/home" "$b2_root/grad/data" "$b2_root/calls.log" "$b2_root/bundle/manifest.json"
  mkdir -p "$b2_root/home"
  if [ "$mode" != dep_skip ]; then
    touch "$b2_root/bundle/manifest.json"
    mkdir -p "$b2_root/home/.boltz" "$b2_root/home/beta/af3am-src/converters" "$b2_root/home/.venv-lfjax/bin"
    touch "$b2_root/home/.boltz/boltz2_conf.ckpt"
    cat > "$b2_root/home/.venv-lfjax/bin/python" <<'EOF_PY'
#!/usr/bin/env bash
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = --out ]; then out=$2; shift 2; else shift; fi
done
case "$B2_MODE" in
  producer_fail) exit 1 ;;
  producer_fail_dirty) mkdir -p "$out"; echo stale > "$out/model.idx"; exit 1 ;;
  ok) mkdir -p "$out"; echo ok > "$out/model.idx"; exit 0 ;;
esac
EOF_PY
    chmod +x "$b2_root/home/.venv-lfjax/bin/python"
  fi
  rc=0
  (cd "$b2_root" && HOME="$b2_root/home" B2_MODE="$mode" bash run_b2.sh) > "$b2_root/log" 2>&1 || rc=$?
  if [ "$rc" != "$expect_rc" ] || ! grep -qx "$expect_msg" "$b2_root/log"; then
    echo "Unexpected boltz2 --source result for $mode (exit $rc)" >&2
    cat "$b2_root/log" >&2
    exit 1
  fi
}

run_b2_case dep_skip 0 "ALL GATES PASS"
grep -Fq "== boltz2 --source: no map" "$b2_root/log"
! grep -q "^train-boltz2 " "$b2_root/calls.log"

run_b2_case producer_fail 1 "SOME GATE FAILED"
grep -Fq "FAILED make_boltz2_map.py" "$b2_root/log"
! grep -Fq "== boltz2 --source: no map" "$b2_root/log"
! grep -q "^train-boltz2 " "$b2_root/calls.log"

run_b2_case producer_fail_dirty 1 "SOME GATE FAILED"
! [ -f "$b2_root/grad/data/boltz2-map/model.idx" ]
! grep -q "^train-boltz2 " "$b2_root/calls.log"

run_b2_case ok 0 "ALL GATES PASS"
grep -q "^train-boltz2 .*--source=grad/data/boltz2-map" "$b2_root/calls.log"

# --- rosettafold3: rf3_frames.py with pre-existing valid output, mirror-chiral partial failure, dep skips, and normal path ---
rf3_root="$tmp/rf3"
mkdir -p "$rf3_root/grad/fixtures" "$rf3_root/cpp/featurise" "$rf3_root/bin"
touch "$rf3_root/grad/fixtures/6oim-trim.cif.zst"
{
  extract_helpers
  echo 'bundle=bundle; set -- model-rosettafold3-int5 rosettafold3'
  awk '/^  if \[ \$2 = rosettafold3 \]; then$/ { copy=1 } copy { print } copy && /^  fi$/ { exit }' "$runner"
  tail -n 2 "$runner"
} > "$rf3_root/run_rf3.sh"
cat > "$rf3_root/bin/zstd" <<'EOF_ZSTD'
#!/usr/bin/env bash
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = -o ]; then out=$2; shift 2; else shift; fi
done
echo cif > "$out"
EOF_ZSTD
cat > "$rf3_root/cpp/featurise/af3-featurise" <<'EOF_FEAT'
#!/usr/bin/env bash
out=$1
printf 'af3-featurise %s\n' "$out" >> calls.log
if [ "${RF3_MODE:-}" = featurise_fail ] && [[ "$out" == *rf3-kitchen-sink* ]]; then
  mkdir -p "$out"
  exit 1
fi
mkdir -p "$out"
EOF_FEAT
for bin in test-of3loss train-rf3 train-rf3-f64; do
  cat > "$rf3_root/grad/$bin" <<EOF_RBIN
#!/usr/bin/env bash
printf '%s %s\n' "$bin" "\$*" >> calls.log
echo PASS
EOF_RBIN
  chmod +x "$rf3_root/grad/$bin"
done
chmod +x "$rf3_root/bin/zstd" "$rf3_root/cpp/featurise/af3-featurise"

setup_rf3_home() {
  local with_rf3=$1 with_venv=$2
  rm -rf "$rf3_root/home"
  mkdir -p "$rf3_root/home"
  if [ "$with_rf3" = 1 ]; then
    mkdir -p "$rf3_root/home/venv_rf3/bin"
    cat > "$rf3_root/home/venv_rf3/bin/python" <<'EOF_PY3'
#!/usr/bin/env bash
while [ "${1:-}" = -W ]; do shift 2; done
script=$1; target=$2
printf 'rf3py %s %s\n' "$script" "$target" >> calls.log
case "$script" in
  grad/rf3_frames.py)
    if [ "${RF3_MODE:-}" = frames_ks_fail ] && [[ "$target" == *rf3-kitchen-sink ]]; then exit 7; fi
    if [ "${RF3_MODE:-}" = frames_ka_fail ] && [[ "$target" == *rf3-6oim-atomised ]]; then exit 9; fi
    echo "0 0 1 2" > "$target/frames.txt"
    ;;
  grad/rf3_chirals.py)
    if [ "${RF3_MODE:-}" = mirror_chiral_fail ] && [[ "$target" == */mirror ]]; then exit 1; fi
    echo "ALA C CA N CB 0.5" > "$target/chirals.txt"
    if [ -f "$target/example.txt" ] && ! grep -q 'chirals=' "$target/example.txt"; then
      printf '%s chirals=%s/chirals.txt\n' "$(cat "$target/example.txt")" "$target" > "$target/example.txt"
    fi
    ;;
  grad/rf3_loss_reference.py)
    echo PASS
    ;;
esac
EOF_PY3
    chmod +x "$rf3_root/home/venv_rf3/bin/python"
  fi
  if [ "$with_venv" = 1 ]; then
    mkdir -p "$rf3_root/home/venv/bin"
    cat > "$rf3_root/home/venv/bin/python" <<'EOF_PYV'
#!/usr/bin/env bash
script=$1; out=$3
printf 'venvpy %s %s\n' "$script" "$out" >> calls.log
mkdir -p "$out/mirror"
echo '{}' > "$out/job.json"
echo "in truth" > "$out/example.txt"
echo "in truth" > "$out/mirror/example.txt"
EOF_PYV
    chmod +x "$rf3_root/home/venv/bin/python"
  fi
}

run_rf3() {
  local mode=$1
  rm -f "$rf3_root/calls.log"
  rc=0
  (cd "$rf3_root" && PATH="$rf3_root/bin:$PATH" HOME="$rf3_root/home" RF3_MODE="$mode" bash run_rf3.sh) > "$rf3_root/log" 2>&1 || rc=$?
}

# 1. Intentional dependency skip: missing ~/venv_rf3
rm -rf "$rf3_root/grad/data"
setup_rf3_home 0 0
run_rf3 dep_skip_rf3
[ "$rc" = 0 ] && grep -qx "ALL GATES PASS" "$rf3_root/log" && grep -Fq "no ~/venv_rf3" "$rf3_root/log"

# 2. Intentional dependency skip: ~/venv_rf3 present, ~/venv absent
rm -rf "$rf3_root/grad/data"
setup_rf3_home 1 0
run_rf3 dep_skip_venv
[ "$rc" = 0 ] && grep -qx "ALL GATES PASS" "$rf3_root/log" && grep -Fq "no ~/venv" "$rf3_root/log"

# 3. Failed rf3_frames.py ($ks) WITH pre-existing valid frames.txt on disk -> MUST FAIL
rm -rf "$rf3_root/grad/data"
mkdir -p "$rf3_root/grad/data/rf3-kitchen-sink/input"
echo "0 0 1 2" > "$rf3_root/grad/data/rf3-kitchen-sink/frames.txt"
setup_rf3_home 1 1
run_rf3 frames_ks_fail
if [ "$rc" != 1 ] || ! grep -qx "SOME GATE FAILED" "$rf3_root/log" ||
   ! grep -Fq "FAILED " "$rf3_root/log" || ! grep -Fq "(exit 7)" "$rf3_root/log" ||
   grep -q "^test-of3loss .*rf3-kitchen-sink" "$rf3_root/calls.log"; then
  echo "Expected frames_ks_fail with pre-existing frames.txt to fail with (exit 7) without running test-of3loss" >&2
  cat "$rf3_root/log" "$rf3_root/calls.log" >&2
  exit 1
fi

# 4. Failed rf3_frames.py ($ka) WITH pre-existing valid frames.txt on disk -> MUST FAIL
rm -rf "$rf3_root/grad/data"
mkdir -p "$rf3_root/grad/data/rf3-6oim-atomised/input"
echo "0 0 1 2" > "$rf3_root/grad/data/rf3-6oim-atomised/frames.txt"
setup_rf3_home 1 1
run_rf3 frames_ka_fail
if [ "$rc" != 1 ] || ! grep -qx "SOME GATE FAILED" "$rf3_root/log" ||
   ! grep -Fq "FAILED " "$rf3_root/log" || ! grep -Fq "(exit 9)" "$rf3_root/log" ||
   grep -q "^test-of3loss .*rf3-6oim-atomised" "$rf3_root/calls.log"; then
  echo "Expected frames_ka_fail with pre-existing frames.txt to fail with (exit 9) without running test-of3loss" >&2
  cat "$rf3_root/log" "$rf3_root/calls.log" >&2
  exit 1
fi

# 5. Partial mirror-chiral failure: rf3_chirals.py $ex succeeds, $ex/mirror fails -> fails AND does not poison cache
rm -rf "$rf3_root/grad/data"
setup_rf3_home 1 1
run_rf3 mirror_chiral_fail
if [ "$rc" != 1 ] || ! grep -qx "SOME GATE FAILED" "$rf3_root/log" ||
   [ -f "$rf3_root/grad/data/rf3-6mrr/example.txt" ] ||
   grep -q "^train-rf3 .*rf3-6mrr" "$rf3_root/calls.log"; then
  echo "Expected mirror_chiral_fail to fail, remove partial rf3-6mrr, and skip train-rf3" >&2
  cat "$rf3_root/log" "$rf3_root/calls.log" >&2
  exit 1
fi
# Even if a stale partial cache (chirals= in example.txt, missing mirror/chirals.txt) pre-exists, next run must rebuild and fail!
mkdir -p "$rf3_root/grad/data/rf3-6mrr/mirror"
echo "in truth chirals=grad/data/rf3-6mrr/chirals.txt" > "$rf3_root/grad/data/rf3-6mrr/example.txt"
echo "ALA C CA N CB 0.5" > "$rf3_root/grad/data/rf3-6mrr/chirals.txt"
echo "in truth" > "$rf3_root/grad/data/rf3-6mrr/mirror/example.txt"
run_rf3 mirror_chiral_fail
if [ "$rc" != 1 ] || ! grep -qx "SOME GATE FAILED" "$rf3_root/log"; then
  echo "Expected stale partial mirror cache to trigger rebuild and fail" >&2
  cat "$rf3_root/log" >&2
  exit 1
fi

# 6. Failed af3-featurise fails cleanly and removes partial dir
rm -rf "$rf3_root/grad/data"
setup_rf3_home 1 1
run_rf3 featurise_fail
if [ "$rc" != 1 ] || ! grep -qx "SOME GATE FAILED" "$rf3_root/log" ||
   [ -d "$rf3_root/grad/data/rf3-kitchen-sink/input" ]; then
  echo "Expected featurise_fail to fail and remove partial input dir" >&2
  cat "$rf3_root/log" >&2
  exit 1
fi

# 7. Normal successful path
rm -rf "$rf3_root/grad/data"
setup_rf3_home 1 1
run_rf3 ok
if [ "$rc" != 0 ] || ! grep -qx "ALL GATES PASS" "$rf3_root/log" ||
   ! grep -q "^train-rf3 .*rf3-6mrr" "$rf3_root/calls.log" ||
   ! grep -q "^train-rf3 .*rf3-6oim" "$rf3_root/calls.log" ||
   ! grep -q "^test-of3loss .*rf3-6oim-atomised" "$rf3_root/calls.log"; then
  echo "Expected normal rf3 path to pass all gates" >&2
  cat "$rf3_root/log" "$rf3_root/calls.log" >&2
  exit 1
fi

echo "PASS test_run_gates"

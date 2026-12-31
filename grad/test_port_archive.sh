#!/usr/bin/env bash
# Check the gate archive's inputs, flags and failure handling without CUDA.
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp "$(dirname "$0")/port_archive.sh" "$tmp/"
cd "$tmp"
export PATH="$PWD:$PATH"
cat > nvcc <<'MOCK'
#!/usr/bin/env bash
set -eu
args=("$@")
while [[ $1 != -c ]]; do shift; done
if [[ $2 == */bad_tu.cu ]]; then exit 137; fi
[[ $3 == -o ]]
printf '%s\n' "${args[@]}" > "$4"
MOCK
chmod +x nvcc
for port in af2 af3; do
  src=$port/src
  mkdir -p "$src"
  touch "$src/$port.cu" "$src/kshard3_tu.cu" "$src/trunk_driver_tu.cu" \
        "$src/fp8pair.cu" "$src/split_tu.cu" "$src/retired_tu.cu"
  bash port_archive.sh "$port" "$port.a" 90a 2 -DLF_EXAMPLE=1
  rm "$src/retired_tu.cu"
  bash port_archive.sh "$port" "$port.a" 80 1 -DLF_EXAMPLE=2
  [[ $(ar t "$port.a" | sort) == $'fp8pair.o\nsplit_tu.o' ]]
  ar p "$port.a" split_tu.o > args
  grep -qx -- '-arch=sm_80' args
  grep -qx -- '-DLF_EXAMPLE=2' args
  if grep -q -- '--use_fast_math' args; then exit 1; fi
  if [[ $port == af3 ]]; then
    grep -qx -- '--default-stream' args
    grep -qx per-thread args
  elif grep -q -- '--default-stream' args; then exit 1; fi
  cp "$port.a" prior.a
  touch "$src/bad_tu.cu"
  if bash port_archive.sh "$port" "$port.a" 90a 2 2> failed; then exit 1; fi
  grep -q bad_tu.o failed
  cmp prior.a "$port.a"
done
echo "PASS test_port_archive"

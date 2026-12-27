"""Verify strict number flag parsing (--steps, --passes, --inputs-window, --recycles) across cf-af3, cf-af2, cf-bioemu2, cf-ef2, cf-mfold.

Malformed or out-of-range values must exit 1 with an explicit diagnostic before loading weights or touching disk.

    python3 tests/test_strict_number_flags.py
"""
from pathlib import Path
import subprocess


def check_rejected(binary: Path, base_args: list[str], flag: str, bad_values: tuple[str, ...]):
    for val in bad_values:
        arg = f"{flag}={val}"
        r = subprocess.run([str(binary), *base_args, arg], capture_output=True, text=True, timeout=30)
        assert r.returncode == 1, f"{binary.name} {arg}: expected rc=1, got {r.returncode}\nstderr={r.stderr}"
        assert flag in r.stderr, f"{binary.name} {arg}: expected {flag!r} in stderr, got:\n{r.stderr}"


def main():
    root = Path(__file__).resolve().parents[1]
    checked: list[str] = []
    common_bad = ("", " 5", "5 ", "+5", "-1", "0x10", "5x", "999999999999999")

    ef2 = root / "cf-ef2"
    if ef2.exists():
        checked.append(ef2.name)
        check_rejected(ef2, ["nonexistent_input_dir"], "--steps", (*common_bad, "0", "100001"))
        check_rejected(ef2, ["nonexistent_input_dir"], "--passes", (*common_bad, "0", "1001"))
        check_rejected(ef2, ["nonexistent_input_dir"], "--inputs-window", (*common_bad, "1", "100001"))

    bioemu2 = root / "cf-bioemu2"
    if bioemu2.exists():
        checked.append(bioemu2.name)
        check_rejected(bioemu2, ["nonexistent_input_dir"], "--steps", (*common_bad, "0", "1", "100001"))
        check_rejected(bioemu2, ["nonexistent_input_dir"], "--passes", (*common_bad, "0", "1001"))

    af3 = root / "cf-af3"
    if af3.exists():
        checked.append(af3.name)
        check_rejected(af3, ["nonexistent_input_dir"], "--steps", (*common_bad, "0", "100001"))
        check_rejected(af3, ["nonexistent_input_dir"], "--recycles", (*common_bad, "1001"))
        # #574 made these three strict; atof alone took "1,6" as 1 and "0x10" as 16.
        # A large finite value is legal here, so common_bad's 15-digit case is left out.
        float_bad = ("", " 5", "5 ", "+5", "-1", "0x10", "5x", "1,6", "abc", "nan", "inf", "1e999", "0X1p4")
        check_rejected(af3, ["nonexistent_input_dir"], "--step-scale", (*float_bad, "0"))
        check_rejected(af3, ["nonexistent_input_dir"], "--motif-until", float_bad)
        check_rejected(af3, ["nonexistent_input_dir"], "--multistep-below", float_bad)

    af2 = root / "cf-af2"
    if af2.exists():
        checked.append(af2.name)
        check_rejected(af2, ["nonexistent_input_dir"], "--recycles", (*common_bad, "1025"))

    mfold = root / "cf-mfold"
    if mfold.exists():
        checked.append(mfold.name)
        check_rejected(mfold, ["--seq=AAAAAAAA"], "--ensemble", (*common_bad, "0", "1e2", "3.9", "8,16"))
        check_rejected(mfold, ["--seq=AAAAAAAA"], "--top", (*common_bad, "1e2", "3.9", "8,16"))

    if not checked:
        raise SystemExit(
            f"strict_number_flags: no cf-* binary in {root}; build one first, e.g. bash build.sh"
        )
    print("strict_number_flags: ok (" + ", ".join(checked) + ")")


if __name__ == "__main__":
    main()

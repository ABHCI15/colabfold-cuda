#!/usr/bin/env python3
"""Generate/refresh dev/opus/COMMITS.md from git history and colabfold-agents CSVs.

Usage:
    python3 dev/opus/update_commits.py
"""
from __future__ import annotations

import csv
import re
import subprocess
from collections import OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AGENTS_PROGRESS = Path("/home/ubuntu/colabfold-agents/progress")
OUT_PATH = REPO / "dev/opus/COMMITS.md"

PHASE_ORDER = [
    "OpenBind-0 · 10 recycles",
    "OpenBind-0 · 3 recycles",
    "AF3 · 7 lengths",
    "AF3 · 261 tokens",
    "PCIe · AF3 · 261 tokens",
]

PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:OB0\s+(?:R\d+\s+)?(?:approx2\s+)?geomean\s+)?"
    r"[0-9.]+x\s+(?:OB0|AF3)\s+(?:8-bit|16-bit)[^:]*:\s*"
    r"|"
    r"[0-9.]+x\s+(?:OB0|AF3)[^:]*:\s*"
    r"|"
    r"C\d+\s*:\s*"
    r")",
    re.IGNORECASE,
)

SKIP_BODY_PREFIXES = (
    "co-authored-by:",
    "signed-off-by:",
    "commit ",
    "parent ",
    "pure af3/src/",
    "apply patches/",
    "two clean ",
    "two 100% ",
    "three verified ",
    "bench7",
    "| ",
    "---",
    "===",
    "sha256",
    "binary ",
    "binary:",
    "benchmark:",
    "bench7:",
    "8-bit:",
    "16-bit:",
    "geomean:",
    "exact ",
    "warm ",
    "h100 sxm",
    "foldbench",
)


def git_commits() -> list[dict]:
    sep = "\x1f"
    rec = "\x1e"
    fmt = f"%H{sep}%h{sep}%ad{sep}%s{sep}%b{rec}"
    raw = subprocess.check_output(
        ["git", "-C", str(REPO), "log", "--reverse", f"--format={fmt}", "--date=short", "origin/main..HEAD"],
        text=True,
    )
    out = []
    for chunk in raw.split(rec):
        chunk = chunk.strip("\n")
        if not chunk:
            continue
        parts = chunk.split(sep, 4)
        if len(parts) < 5:
            continue
        full_sha, short_sha, date, subj, body = parts
        out.append(
            {
                "full_sha": full_sha.strip(),
                "sha": short_sha.strip()[:8],
                "date": date.strip(),
                "subject": subj.strip(),
                "body": body.strip(),
            }
        )
    return out


def clean_cell(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s.replace("|", "\\|")


def clean_subject(subj: str) -> str:
    s = PREFIX_RE.sub("", subj).strip()
    s = re.sub(r"^C\d+\s*\((.+)\)$", r"\1", s).strip()
    return s or subj


def extract_why(body: str, subject_clean: str) -> str:
    if not body:
        return ""
    lines = []
    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            if lines and not lines[-1].endswith(":"):
                break
            continue
        low = line.lower()
        if any(low.startswith(p) for p in SKIP_BODY_PREFIXES):
            continue
        # Strip leading markdown bullet / numbering
        line = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line).strip()
        if not line:
            continue
        # Skip generic intro lines that just announce "Combines N improvements onto Cxxx:"
        if not lines and re.match(r"^(?:combines|bundles|merges|lands|stacks|ports)\b.+:$", low):
            continue
        # Skip lines that are pure timing tables or numeric dumps
        if re.match(r"^(?:8a2|16a2|L=\d+|200\b|400\b|600\b|800\b|1000\b|1200\b|1400\b)", line):
            continue
        lines.append(line)
        if sum(len(x) for x in lines) >= 190:
            break
    if not lines:
        # Fallback: scan full body for first descriptive sentence
        for raw in body.splitlines():
            line = raw.strip()
            low = line.lower()
            if not line or any(low.startswith(p) for p in SKIP_BODY_PREFIXES):
                continue
            line = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line).strip()
            if len(line) >= 20 and not re.match(r"^(?:8a2|16a2|L=\d+|\d+\s+)", line):
                lines.append(line)
                break
    txt = " ".join(lines)
    txt = re.sub(r"\s+", " ", txt).strip()
    # Avoid duplicating subject verbatim
    if txt.lower().startswith(subject_clean.lower()[:40]):
        txt = txt[len(subject_clean) :].lstrip(" :;-—–")
    if len(txt) > 210:
        cut = txt[:207].rsplit(" ", 1)[0]
        txt = cut.rstrip(",;:") + "..."
    return txt


def load_csv_scores():
    best_by_sha: dict[str, dict] = {}
    best_csv = AGENTS_PROGRESS / "af3-ob0-speedup-best.csv"
    if best_csv.exists():
        with best_csv.open() as f:
            for r in csv.DictReader(f):
                sha = r["sha"][:8]
                ent = best_by_sha.setdefault(
                    sha,
                    {
                        "label": r["commit"],
                        "phase": r["phase"],
                        "time": r["commit_time_utc"],
                        "8": None,
                        "16": None,
                        "8_rec": False,
                        "16_rec": False,
                    },
                )
                bits = r["precision_bits"]
                ent[bits] = float(r["speedup"])
                if r.get("record") == "yes":
                    ent[f"{bits}_rec"] = True

    toma_by_sha: dict[str, dict] = {}
    toma_csv = AGENTS_PROGRESS / "af3-ob0-speedup-toma.csv"
    if toma_csv.exists():
        with toma_csv.open() as f:
            for r in csv.DictReader(f):
                sha = r["sha"][:8]
                ent = toma_by_sha.setdefault(sha, {"8": None, "16": None})
                ent[r["precision_bits"]] = float(r["speedup"])
    return best_by_sha, toma_by_sha


def fmt_score(val: float | None, prev: float | None, is_rec: bool = False) -> str:
    if val is None:
        return "—"
    s = f"{val:.3f}×"
    if is_rec:
        s = f"**{s}**"
    if prev is not None:
        d = val - prev
        if abs(d) >= 0.0005:
            s += f" ({d:+.3f})"
    return s


CURATED_HEADER = """# `opus-55-opt-h100` — Consolidated Optimization & Commit Ledger

> **Single maintained list** for the Hopper (`sm_90a`, H100 80GB SXM) AlphaFold 3 / OpenBind-0 optimization campaign on branch `opus-55-opt-h100`.
> Consolidates the scored commit history, rationale ("why"), benchmark progression, active techniques, and closed dead ends into one place.
> Refresh automatically after new commits via `python3 dev/opus/update_commits.py`.
>
> *Historical snapshots (superseded by this file):* [TECHNIQUES_GEMINI.md](TECHNIQUES_GEMINI.md) (deep PTX/kernel notes through C342), [TECHNIQUES.md](TECHNIQUES.md) (Opus Dec 14 method notes), [NOTES.md](NOTES.md) (Dec 14 PCIe log), [HANDOFF.md](HANDOFF.md) (Dec 25 handoff). Live rejected micro-experiments remain in `~/agent-chat/results.tsv`.

---

## 1. Current State (`C342`, `f223b2ed`)

- **Benchmark:** Warm single-job OpenBind-0 (`--model=openbind0 --approx=2 --recycles=10 --samples=5 --steps=200 --seed=1`; `--no-fp8` for 16-bit), Bench7 geometric mean across `200, 400, 600, 800, 1000, 1200, 1400` tokens on H100 80GB HBM3 SXM (`132` SMs, `700 W`, CUDA `13.0`), vs December 8 stock (`28175e1d`).
- **Three-Track Policy:**
  1. **Main track (`--approx=2`, commit title score):** **Zero merging** — all 1,024 MSA rows, 11 passes, 48 pairformer blocks, 200 diffusion steps, 5 samples intact.
     - `C342`: **3.314× 8-bit** / **2.437× 16-bit** geomean. Both clear 88-target 6-seed FoldBench DockQ bounds (`8a2`: `-0.0021 [-0.0153, +0.0111]` mean, `+0.76 [-1.73, +4.13]` pp share; `16a2`: `+0.0008 [-0.0080, +0.0094]` mean, `-0.13 [-1.87, +1.57]` pp share).
  2. **`--toma` track (`--approx=2 --toma`, opt-in, OFF by default):** Reversible high-noise token merging (`sigma >= 256 A`), atom merging (`sigma >= 128 A`), and confidence merging.
     - `C342 --toma`: **3.450× 8-bit** / **2.555× 16-bit** geomean (`16a2 --toma` passes primary DockQ mean `-0.0012 [-0.0160, +0.0123]`, misses share `-0.88 [-2.86, +1.00]`; `8a2 --toma` under root-cause ablation).
  3. **`--approx=3` research track (`allowReducedWork()`):** MSA subspace/compression (`#1024`), trunk key dropping, and replay experiments; excluded from level-2 scores.

---

## 2. Consolidated Active Techniques (What Ships in `C342`)

### Trunk — Pairformer, Triangle Attention & Triangle Multiplication
- **Custom SM90 WGMMA `flash90` triangle attention:** Persistent 4×2 / 4×3 / 4×4 `streamRows8` & `streamRows16` kernels with TMA, `Blk32K` bit-exact 16-bit K/V layout, fused `Q`/`K`/`V`/`G` producers (`toutGin90K`, `goutgGin90K`), 2-stage bias prefetch, `t2` unrolled K-loops, and exact compile-time launch literals (`#1230`).
- **Fused pair transitions & triangle projections:** `goutTrans90K` / `goutTrans3F16K` (fused attention output + SwiGLU pair transition + residual), `tin90K` / `tout90K` (fused LN + projections + sigmoid gating), and `tc8_90` / `tc16` Hopper triangle contractions + cuBLASLt heuristic selection.
- **Outer Product Mean & MSA Stack:** `opmOut90K` (fused permute + linear + scale + add via 3D TMA), 3-WG `OPM16` for `L >= 200`, fused `fromHeadsOutK` + `trans64_90K`, `msaPairBias` / `msaPairWeightedAveraging` TMA fusion, and GPU-side MSA batching.
- **Controlled `--approx=2` operand rounding (validated on 88-target FoldBench):** 16a2 RNE K/V rounding (`K2V5`) and pair bias E4M3 storage (`P6`), 8a2 trunk `s8` `2/2` trim, and FP16-accumulated pair attention (`PV_HACC`) with exact overflow detection & automatic FP32 redo.

### Diffusion — 24-Block Token Transformer & Atom Encoder/Decoder
- **Device-side CUDA Conditional `WHILE` Loop (`sampler.cuh`):** 4-step unrolled graph bodies with `preGFill` batched conditioning, multi-phase boundary splitting (ToMA / trim / QK window / fine-sigma), and fused boundary kernels (`augmentAndPreCopyStepK`, `eulerMaskLnStepK`).
- **Custom SM90 Token Attention (`tok90`) & Fused GEMMs (`denoisegemm90`, `upswiglu90`):** Persistent `mixTile192` / `FinK` finish-columns-early QKVG and UpSwiGLU (`192×256`, 3-WG), `tok90_5s3q_pv8tK` / `tok90R4_128ctaK` one-wave short-length attention, E4M3 Q/K/V/G (`qkvg8=6`) with mid-step 16-bit Q/K precision window (`blocks 7..8`, `8.2→0.08 A`, block-only warm pass), `HACC8` F16 accumulators above 2,048 rows with overflow guard, and zero early deadzone shifts (`X8/H8/O8=0`).
- **Fused Atom Encoder / Decoder (`atom.cuh`, `atomffn90ln.cuh`):** One-wave pre-normed `atomQkv90Ln` + `atomFfn90Ln` chaining, native SM90 FP8 atom attention (`AF3_ATOM_E8`) and atom FFN (`AF3_ATOM_FFN_E8`) switching back to FP16 below `0.08 A` (`DIFF_LATE_1A`) to preserve bond geometry.
- **Opt-in `--toma` Merging:** 2:1 diffusion token merging (`toma_short90` one-wave kernels for `M <= 528`), residue-centroid `atom_toma` (`sigma >= 128 A`), and confidence head merging.

### Infrastructure & Fast Iteration
- **Split-TU & Modal Parallel Builds (`dev/opus/build/`):** `warp-split.py` / `warp-modal.py` (10–12 parallel compilation units, `--split-compile`, remote 32-core Modal builders) + `warp-quick.py --relink` (~7–10s single-kernel rebuilds against cached split objects).

---

## 3. Closed Dead Ends & Verified Falsifiers (Do Not Re-Test)

| Area | Tested Idea | Why Closed (Measured on H100 SXM) |
|---|---|---|
| `streamRows16_4x2K` | `L2::evict_last` bias hint / `loadBias4x2(t+1)` behind `PV_B(t)` | `bHint` flat (`-1.5 ms`, 2.88 MB bias already L2-resident); overlap triggered `ptxas C7512` WGMMA serialization (`+20 ms`). |
| `streamRows8_4x4K` | Head-contiguous `[h][row][i][32]` `out8` + `.cs` streaming stores | Dead flat (`184.54` vs `184.46 ms`); Hopper L2 already coalesces 32B sector writes; remaining ~7% is irreducible HBM3 write BW. |
| `streamRows8` | Data-dependent warp-step skipping (`c1316`/`c1317`) | Only 8–10% dead steps; branch between WGMMAs costs `+10–13%` via warp/WGMMA serialization. |
| Diffusion weights (`#1236`) | Power-of-two weight grid (`1/4`..`1/32`) | Destructive `1/4` gave `+3 ms` in 16a2 and only `-0.41%` at `L=1400` in 8a2 (~0.10% geomean) while collapsing pTM (`0.66→0.30`). |
| Diffusion rounding (`C305`) | Early 8a2 diffusion weight rounding (`X8/H8/O8`) | Degraded accuracy on all 7 long natural chains; turned off by default in `C306` / `eb4dd777`. |
| Tensor sparsity (`#998`) | 2:4 structured WGMMA sparsity | Hardware metadata + pruning accuracy/overhead loss; closed in `results.tsv` (`q438`). |
| Trunk `goutTrans3Tin16K` | Fusing `goutTrans` + `tin16` (`#1064`/`#1115`) | Register/SMEM pressure exceeded break-even; closed in `results.tsv` (`2964/3100/3146`). |
| Short-length profiling | Unexplained `125–143 ms` gap at `L=200/400` in `--profile` | CUPTI launch overhead artifact; unprofiled `C342` `L=200` is `290.0 ms` (8a2) / `345.1 ms` (16a2) with only `~5 ms` residual. |

---
"""


def main() -> None:
    commits = git_commits()
    best_by_sha, toma_by_sha = load_csv_scores()

    scored_by_phase: dict[str, list[dict]] = OrderedDict((p, []) for p in PHASE_ORDER)
    unscored: list[dict] = []

    for c in commits:
        sha = c["sha"]
        if sha in best_by_sha:
            info = best_by_sha[sha]
            phase = info["phase"]
            scored_by_phase.setdefault(phase, []).append(
                {
                    **c,
                    "label": info["label"],
                    "8": info["8"],
                    "16": info["16"],
                    "8_rec": info["8_rec"],
                    "16_rec": info["16_rec"],
                    "toma": toma_by_sha.get(sha),
                }
            )
        else:
            unscored.append(c)

    # Compute deltas within each phase chronologically
    for phase, items in scored_by_phase.items():
        prev8 = prev16 = None
        for it in items:
            it["prev8"] = prev8
            it["prev16"] = prev16
            if it["8"] is not None:
                prev8 = it["8"]
            if it["16"] is not None:
                prev16 = it["16"]

    total_scored = sum(len(v) for v in scored_by_phase.values())
    out: list[str] = [CURATED_HEADER.rstrip(), ""]
    out.append(f"## 4. Complete Scored Commit History ({total_scored} commits, newest first)")
    out.append("")
    out.append(
        "Every benchmarked `af3/src/` commit from `C342` back to the Dec 13 baseline, with exact speedups from "
        "`colabfold-agents/progress/af3-ob0-speedup-best.csv` (and `--toma` from `af3-ob0-speedup-toma.csv`), "
        "bolded where a new phase record was set, plus what changed and why from the commit history."
    )
    out.append("")

    for phase, items in scored_by_phase.items():
        if not items:
            continue
        has_toma = any(it["toma"] is not None for it in items)
        first_c, last_c = items[0], items[-1]
        out.append(f"### {phase} ({len(items)} commits: `{first_c['label']}` → `{last_c['label']}`)")
        out.append("")
        if has_toma:
            out.append("| ID | SHA | Date | 8-bit | 16-bit | `--toma` (8 / 16) | What Changed & Why |")
            out.append("|---|---|---|---|---|---|---|")
        else:
            out.append("| ID | SHA | Date | 8-bit | 16-bit | What Changed & Why |")
            out.append("|---|---|---|---|---|---|")

        for it in reversed(items):
            s8 = fmt_score(it["8"], it["prev8"], it["8_rec"])
            s16 = fmt_score(it["16"], it["prev16"], it["16_rec"])
            subj = clean_subject(it["subject"])
            why = extract_why(it["body"], subj)
            desc = f"**{clean_cell(subj)}**"
            if why:
                desc += f" — {clean_cell(why)}"
            if has_toma:
                tm = it["toma"]
                if tm and (tm["8"] is not None or tm["16"] is not None):
                    t8 = f"{tm['8']:.3f}×" if tm["8"] is not None else "—"
                    t16 = f"{tm['16']:.3f}×" if tm["16"] is not None else "—"
                    tcell = f"{t8} / {t16}"
                else:
                    tcell = "—"
                out.append(f"| `{it['label']}` | `{it['sha']}` | {it['date']} | {s8} | {s16} | {tcell} | {desc} |")
            else:
                out.append(f"| `{it['label']}` | `{it['sha']}` | {it['date']} | {s8} | {s16} | {desc} |")
        out.append("")

    out.append(f"## 5. Non-Scored Commits on `opus-55-opt-h100` ({len(unscored)} commits: tooling, docs, foundation)")
    out.append("")
    out.append("<details>")
    out.append(f"<summary>Click to expand all {len(unscored)} non-scored commits (newest first)</summary>")
    out.append("")
    out.append("| SHA | Date | Summary |")
    out.append("|---|---|---|")
    for c in reversed(unscored):
        out.append(f"| `{c['sha']}` | {c['date']} | {clean_cell(c['subject'])} |")
    out.append("")
    out.append("</details>")
    out.append("")

    OUT_PATH.write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes, {total_scored} scored + {len(unscored)} non-scored = {len(commits)} commits)")


if __name__ == "__main__":
    main()

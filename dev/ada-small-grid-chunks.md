# Ada wide-pair attention with 16–31-row budgets

OpenDDE can change its prediction between identical cold and warm calls on an
RTX 4090. The 1,000-token reproducer's last structural-refiner attention changes
its memory-derived row budget from 29 to 28. The existing Ada wide-pair alignment
starts at 32 rows, so these two budgets reach different chunk plans:

| Budget | Parent plan for 1,944 rows | Patched plan |
|---:|---|---|
| 29 | 67 × 29 + 1 | 121 × 16 + 8 |
| 28 | 69 × 28 + 12 | 121 × 16 + 8 |

This extends the existing alignment to the 16–31-row interval. Borrowing a
16-row tile to avoid a short tail remains restricted to aligned caps of at least
32: doing it at cap 16 would return zero and stall the loop. The host test checks
positive, bounded chunks and complete coverage, stable plans throughout this
interval, and unchanged plans above it.

The existing half/D32/C>=256/PAIR16/direct-output/sm_89 guards remain. There is no
new model-specific dispatch, approximation or cross-job state. The existing
`LF_GRID_EVEN_CHUNKS=0` switch still disables alignment. Budgets below 16 and
changes between alignment intervals can still change batching. This is not a
general determinism guarantee or a speedup claim.

The diagnosis establishes sensitivity to batching; it does not identify the
particular cuBLAS kernel or arithmetic operation responsible. Earlier tracing
and diagnostic interventions are in
[colabfold-agents PR #40](https://github.com/sokrypton/colabfold-agents/pull/40).
The production change applies to every eligible attention step, so its output
need not equal either original cold or original warm predictions.

## Validation, 2026-12-28

Parent `faster`: `78f2affe54ecbe1266a5fd7c2d2e3d0b7c78cdb0`;
cpp: `66c685632add2a95901e0bb9d489267557a50b06`.
Reference `main`: `383dc9b2c0d3e7096d3fa429bc7a2b3dea8612d9`;
cpp: `138680b15e3fd66120201172ff05392dc6590a91`.
One RTX 4090, 24,564 MiB, 450 W; driver 595.112.07, CUDA 12.8.93,
cuBLAS 12.8.4.1, GCC 13.3. GPU jobs run sequentially on the same device.

- `python3 dev/check_grid_chunks.py`: passed; totals 1–4,096, budgets 16–512,
  short-tail nonzero regression, and size_t values beyond 32 bits.
- `python3 dev/check_if_constexpr.py`: passed (641 files, no unbraced bodies).
- Standard `bash build.sh af3` with CUDA 12.8: passed on sm_89;
  the same build with `--archs=75`: passed. No T4 runtime measurement.
- OpenDDE 1,000 tokens, 200 steps, five samples, seed 1, three calls per process:
  at zero recycles the parent differs in 15/19 files cold versus warm, the patch
  in 0/19. At ten recycles (11 passes), the parent differs in 13/19, the patch
  in 0/19. Both patched tests repeat all 57 emitted files after normalizing only
  the requested mmCIF filename headers. All five samples are compared.
- Full-workload warm mean: parent 63,846.30 ms, patch 63,896.10 ms (+0.078%).
  Sampled NVML peak is 23,844 MiB on both arms.
  One parent-then-patch sweep, two warm calls per arm; not a statistical speed
  claim. No profiling or memory tracing on these timed runs.
- Full-workload patch versus parent changes 13/19 files per call; maximum
  unaligned atom displacement versus parent warm is 1.287725 Å. Repeatability
  is not evidence of biological accuracy.

The changed synthetic 1,000-token, zero-recycle case passes that same
prespecified check for every patched call and sample. Per-chain CA RMSD to
seed-1 main f32 (this input has one chain), in Å:

| Sample | Parent warm | Patch | Maximum among main seeds 1/2/3 |
|---:|---:|---:|---:|
| 0 | 0.4818 | 0.5030 | 4.7032 |
| 1 | 0.5542 | 0.5511 | 4.7451 |
| 2 | 0.5681 | 0.5555 | 4.4415 |
| 3 | 0.3725 | 0.3721 | 5.5139 |
| 4 | 0.5138 | 0.5258 | 3.8808 |

This comparison supports a numerical regression assessment. The tiled input
is not biological accuracy data, and the zero-recycle reference does not
establish full-workload accuracy.

The natural control is 1TIM chains A and B (247 residues each), without an MSA,
ten recycles, 200 steps and five samples, with `--memory=8.55`. Its raw refiner
budgets include 29, 27 and 26/25. Parent and patch repeat and are identical to
each other in every output file. A prespecified descriptive comparison tested
each call/sample/chain CA RMSD against seed-1 `main --f32`, with the maximum
corresponding RMSD among main default seeds 1, 2 and 3 as the bound. **It fails
for sample 3 on both parent and patch:** A 10.8292 Å versus bound 10.7615 Å;
B 10.8411 Å versus 10.7939 Å. The other four samples pass. This is not a new
regression, but the three-seed check is not marked passed. One MSA-free target
and three seeds do not establish general accuracy.

Additional three-call tests (R0 means zero recycles / one trunk pass; all use
200 steps, five samples and seed 1, with no approximation flag; FP8 enabled
unless the row says otherwise):

| Case | Parent cold/warm changed files / 19 | Patch cold/warm changed files / 19 | Parent/patch changed files, calls 1/2/3 |
|---|---:|---:|---|
| OpenDDE 999, R0 | 0 | 0 | 0,0,0 |
| OpenDDE 1001, R0 | 15 | 0 | 14,14,14 |
| OpenDDE 1000, R0, memory 24.0 | 0 | 0 | 0,0,0 |
| OpenDDE 1000, R0, memory 24.8 | 0 | 0 | 0,0,0 |
| Protenix-2 1000, R0 | 0 | 0 | 0,0,0 |
| Mol-1 1000, R0 | 0 | 0 | 0,0,0 |
| OpenDDE 1000, R0, no FP8 | 0 | 0 | 0,0,0 |

Across 33 successful inference runs, 73 calls / 365 samples / 1,387 output
files pass finite-value and ranking checks. Every selected confidence JSON
also matches its ranking winner. [Recorded results](ada-small-grid-chunks-results.json)
include input hashes, output signatures, each call's timings, per-chain
comparisons, the gate log and the rejected unsupported-flag setup attempt.

The other-model tests are one-pass regression controls, not full-workload
Bench7 scores. The selected upstream AF3 gate passed all eight cold cases
against an external baseline first recorded from the untouched parent on this
RTX 4090, using the upstream tolerances. OpenDDE, OpenDDE-v2, Mol-1, Protenix-2,
OpenBind-0 and Chai-1 then passed the resident-server and batch arms with zero
failures. The resident cases include the first job again after the others,
and the batch harness checks its broken-line recovery. No official baseline
was overwritten. This is the selected six-model suite, not the full AF3 gate.

The maintainer reviewed the patch and [requested readiness after the odd-length
and served tests](https://github.com/sokrypton/colabfold-cuda/pull/1005#issuecomment-8161868107),
which now pass. They confirmed that FoldBench and the three-seed envelope are
not acceptance requirements for this batching-only change, and plan an L40S
check. The failed unchanged-parent control remains reported above. Full
FoldBench and physical small-card runtime checks have not been performed. A
`--memory` limit on a 4090 exercises allocator paths; it is not a measurement
on a physically smaller card.

## Reproduction

Use the [Bench7 input recipe](https://github.com/sokrypton/colabfold-agents/blob/main/BENCHMARK.md)
(first 1,024 records of `fixtures/5caj-a.a3m`, remove lowercase insertions,
repeat/crop each 261-column row to the requested length), then featurise once
with `cpp/featurise/af3-featurise INPUT --job=1000.json --family=opendde
--seed=1 --no-weights`. Use the same prepared input and bundle for both builds.
OpenDDE weights are from af3-any-model revision
`47c4b67e37ed606c959f91502bf260087de28a43` (`opendde/opendde.int8.bin.zst`).

```sh
./cf-af3 INPUT,INPUT,INPUT --bundle=BUNDLE --family=opendde --fp8 \
  --recycles=10 --steps=200 --samples=5 --seed=1 --out=f0.cif,f1.cif,f2.cif
```

For the shorter regression use `--recycles=0`; add `--mem` separately to trace
row budgets. The original 1,000-token input was prepared with cpp
`4bc4254b866c7856ce27d746a9377a29dfc9a2d4`; newer controls used the parent
pin above. Compare every sample, the selected structure, confidence JSONs
and rankings. Normalize only `data_f0`/`_entry.id f0`-style filename headers.
For main, omit `--fp8` (this pinned main does not accept it); use `--f32` for
the float32 reference. Do not compare differently prepared inputs or bundles.

Binary SHA-256:

| Build | SHA-256 |
|---|---|
| parent sm_89 | `5d417a1656c905993f33a8848f8dc3bf29a86867e2b7b5fd9f4309dd148b8741` |
| patch sm_89 | `4d2b1e49c5055bc1ac42d0ffb6f7044920a4feb3bc746aaeb9954e238204dc32` |
| patch sm_75 | `3b942799ae39c04716c5db13f34d4761067e10b95144f6a60dcf5f237061c310` |
| main sm_89 | `62609e622963603c8bebe876e94d973f5c0b3b4a8f18660b5fed31ce9483b8e2` |

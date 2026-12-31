# How the CUDA build is split

The compiler used to finish most of the small files and then spend minutes on one driver.
A single kernel definition in an included header can expand into hundreds of compiled versions.
We separated a few components behind small interfaces and divided the remaining expensive
definitions among five or six extra compiler jobs. Each program still produces one executable.

## Follow a kernel from source to object

Start with [`fusedtransition.cuh`](../af3/src/fusedtransition.cuh). Two functions in that file
illustrate why ownership is per definition. `fusedTransitionK` belongs to worker 2 and
`fusedTransitionSK` to worker 1. The callers still use the same names and template arguments.

```text
af3.cu                         LF_KSHARD=0    main and host dispatch, no kernels
kshard1_tu.cu  includes af3.cu LF_KSHARD=1    fusedTransitionSK and other kernels
kshard2_tu.cu  includes af3.cu LF_KSHARD=2    fusedTransitionK and other kernels
kshard3_tu.cu  includes af3.cu LF_KSHARD=3    bodies guarded by LF_OWN(3)
kshard4_tu.cu  includes af3.cu LF_KSHARD=4    bodies guarded by LF_OWN(4)
kshard5_tu.cu  includes af3.cu LF_KSHARD=5    bodies guarded by LF_OWN(5)
kshard6_tu.cu  includes af3.cu LF_KSHARD=6    bodies guarded by LF_OWN(0)
```

[Worker 2](../af3/src/kshard2_tu.cu) sets its number before including the driver.
[`kshard.h`](../af3/src/kshard.h) makes `LF_OWN(2)` true there. The other six compilations
see the same signature followed by a semicolon. A consumer that leaves `LF_KSHARD` undefined
gets every guarded body, so it can still include the header on its own.

```cpp
template <int C>
__global__ void example(float* output)
#if LF_OWN(2)
{
    // Kernel body.
}
#else
;
#endif
```

AF3, AF2, ESMFold2, BioEmu-2, RFD4-Proteina, [PLM](../plm/src/plm.cu) and
[MSAP](../msap/src/msap.cu) each build one object for the driver and one for each of its workers,
plus their separate implementation files. AF3 and ESMFold2 define `LF_ZERO_PART` as 6. The
kernels of `LF_OWN(0)` then compile in a sixth worker, and the driver holds host code alone.
The other five programs keep those kernels in the driver. A shared header uses the same assignment
across all seven programs.
For example, the AF2 workers include `af2.cu` and inherit the driver's thread-local settings.
A kernel may emit different versions, or none, in a particular program. In PLM and MSAP,
only the driver defines `main`. Workers see the same calls inside a file-local `partMain`.
It gives the compiler the template arguments without adding a second entry point.

To see the current assignments from the repository root, read the signature above each match.

```sh
git grep -n -E -B 6 '^#if LF_OWN\([1-5]\)' -- af3/src/fusedtransition.cuh
git grep -n -E '^#if LF_OWN\([1-5]\)' -- af3/src af2/src ef2/src bioemu2/src rfd4p/src plm/src msap/src
```

**Give each new kernel in a shared header an owner.** Preserve the signature and template
arguments on both sides of the guard. Keep a kernel with the code that writes its device state. Use `LF_OWN(0)` for
state written by the main driver, and `LF_OWN_DIFF` for AF3 diffusion state. Keep the definition and declaration of an empty probe consistent with `LF_PROBE`.
Run the [ownership check](check_kshard.py) from the root before submitting the change.

```sh
python3 dev/check_kshard.py
```

The checker follows local includes from all seven drivers. It reports source locations that
appear to lack an owner. Check the compiled symbols too, since includes and template
instantiations depend on the build configuration.

## Leave host-only code out of kernel workers

The [ESMFold2 driver](../ef2/src/ef2.cu) reads model weights using [walks.inc](../ef2/src/walks.inc)
and [small_walk.cuh](../ef2/src/small_walk.cuh) and compiles the full
[rescoring code](../ef2/src/rescore.cuh). The workers still parse the calls in `foldInput`
to instantiate their kernels. They only need names and types for the host operations they
never run. File-local definitions in each worker prevent the linker from selecting one
of those placeholders in place of the real implementation.

On `sm_90a`, a worker with no assigned kernels took 52 seconds of compiler time after
this change, down from 73 seconds. To apply the pattern elsewhere, first check that no
worker can call the omitted code at runtime and that it supplies no device definitions.

## Components with their own source files

| Component | What moved | What the caller keeps |
| --- | --- | --- |
| OFold | [`ofold_driver_tu.cu`](../af3/src/ofold_driver_tu.cu) includes the model and owns its precision setup. | AF3's diffusion unit owns the sampler and its callbacks. [`ofold_driver.h`](../af3/src/ofold_driver.h) connects them. |
| Sampler support | [`sampler_options.h`](../af3/src/sampler_options.h), [`sampler_shared.cuh`](../af3/src/sampler_shared.cuh) and [`sampler_pdb.cuh`](../af3/src/sampler_pdb.cuh) give both units the helpers they need. | AF3 parses the process flags. OFold saves the explicit `--no-fp8` choice before deriving its effective precision. |
| ESMFold2 projections | [`ef2gemm90_tu.cu`](../ef2/src/ef2gemm90_tu.cu) compiles the projection launches. [`tma_encoder.cuh`](../af3/src/tma_encoder.cuh) supplies tensor-map support. | [`diffusion.cuh`](../ef2/src/diffusion.cuh) uses the small [interface](../ef2/src/ef2gemm90.h) when linked and the implementation for standalone consumers. |
| AF3 diffusion | [`diffusion_driver_tu.cu`](../af3/src/diffusion_driver_tu.cu) owns the diffusion and sampler implementations. | [`diffusion_driver.h`](../af3/src/diffusion_driver.h) exposes the calls to AF3. The driver still uses [`sampler_io.cuh`](../af3/src/sampler_io.cuh) for input and output. |
| Hopper attention | AF3 and AF2 link the `af3/src/flash90*.cu` objects. | AF2 checks whether it can reuse a matching AF3 object with its `LF_TLS=thread_local` setting. |

[`build.sh`](../build.sh) queues the workers early so the long compilations overlap.
The driver and the workers use host `-O1`. There g++ drops the host functions that nothing in a
worker calls, which `-O0` compiles: 21 s for 56 in one AF3 worker, and an object of 10 MB for 48.
Builds that include a card before `sm_80` keep `-O0` for the workers, because the driver names launchers
of kernels that have no code on those cards.
Worker objects go last at link time so the optimized
objects can supply shared weak host functions. CUDA 13 defaults to local template launch stubs.
The driver and its workers use `--static-global-template-stub=false` so a launch can resolve
across objects. See [the NVCC documentation](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#static-global-template-stub).

### Follow the AF3 sampler offsets

NEON moved the sampler and diffusion code out of `af3.cu`. When compiled on its own,
`diffusion_driver_tu.cu` sets `LF_KSHARD=-1` and `LF_DIFF_OWNER=1`. This makes
`LF_OWN_DIFF` true for the unit that writes `LF_DT_OFF` and compiles the kernels
that read it. It also supplies the `rigidAlignK` instantiation used by the sampler.

The AF3 driver and its six numbered workers set `LF_DIFF_OWNER=0`. Each worker
includes both drivers so that its existing `LF_OWN(n)` kernels still see the calls
that instantiate them. In programs that leave `LF_DIFF_OWNER` undefined,
`LF_OWN_DIFF` follows `LF_OWN(0)`. Check both kinds of ownership when moving a kernel.

### Cold builds with 16 CPUs

The first build with the separate AF3 diffusion driver and the smaller ESMFold2
workers gave these wall times. Both columns are in seconds.

| Program | Target | Before | With these changes |
|---|---|---:|---:|
| AF3 | `sm_90a` | 522 | 539 |
| AF3 | `sm_89` | 277 | 273 |
| ESMFold2 | `sm_90a` | 260 | 244 |
| ESMFold2 | `sm_89` | 167 | 176 |

The machines varied by up to about 13%, so these measurements show no clear
change in wall time. AF3 on `sm_90a` used 8,532 CPU seconds. Even with perfect
scheduling, 16 CPUs would need about 533 seconds. Reducing the number of
template instantiations can lower that floor.

These timings precede the removal of unused Hopper attention variants and the
move of the 44 `gridInK` variants in [fusedtriangle.cuh](../af3/src/fusedtriangle.cuh)
from the AF3 driver to worker 2.

### When AF2 can reuse an AF3 object

In a joint, non-incremental build, AF3 starts first and keeps eligible `flash90*.cu`
objects in the build's private directory. AF2 compares the architecture, compiler
split settings and math mode, then compares the preprocessed source with and without
its thread-local override. A difference or a missing object makes AF2 compile its
own copy. AF2 can finish independently even if the AF3 build fails.

Setting `NVCC_CCBIN`, or supplying `NVCC_PREPEND_FLAGS` or `NVCC_APPEND_FLAGS`,
disables this sharing. For example, the same relative options filename can resolve
to different code generation flags in the two program directories. Incremental builds
continue to use each program's own object cache.

## C++ input processing and startup

The command-line featuriser and the CUDA programs link the same `cpp/featurise/standalone.o`.
The build compiles five C++ files concurrently and combines them with a relocatable link.
`tool_main.cpp` supplies the command-line entry point.

| Part | Source in `cpp/featurise/` | Main work |
| --- | --- | --- |
| 0 | `standalone_tools.cpp` | Runner and command-line implementation |
| 1 | `standalone_part1.cpp` | AF3 export |
| 2 | `standalone_part2.cpp` | BioEmu-2, ESMFold2 and InChI conversion |
| 3 | `standalone_part3.cpp` | Job input, protein and chemical features, OFold export and conformer tables |
| 4 | `standalone_part4.cpp` | AF2 export, templates, pairing, bonds and output assembly |

In `feat_parts.h`, `LF_PART_FN(n)` sets the linkage and `LF_PART_HAS(n)` selects the body.
Keep them on the same number. The unsplit case leaves the functions inline. Check for
file-local state before moving a function. If you change the C++ layout, compare the tool's
output files and at least one call through a CUDA program.

The partial link reads only this build's private directory. An interrupted build may
have left obsolete part objects beside `standalone.o`.

A single CPU and memory budget covers all the compilation jobs in one build. The automatic
limit accounts for available RAM and cgroups. `--jobs=N` overrides both limits with a fixed
number of jobs. AF3 also tries to load code for the workers while reading weights.
Use `--define=LF_KSHARD_PRELOAD=0` for a comparison with loading on first use. Keep the
loader declarations visible in all parts. In a comparison of nine fresh processes per
arm on H100 at 400 tokens, early loading showed no clear wall-time gain. OpenBind-0
took 1,348 ms with it and 1,278 ms without. Protenix-2 took 1,589 and 1,569 ms.
Time fresh and repeated processes separately.

## Name the two sides of a new split

Use `*_tu.cu` for a separately compiled implementation. For new code the two role markers
are local to the sources that need them. A test using `defined` treats a definition of zero
as present. Leave inactive markers undefined, including on the compiler command line.

| Context | Marker | Header supplies |
| --- | --- | --- |
| Implementation | `LF_<FAMILY>_TU` | Definitions owned by this file |
| Linked caller | `LF_<FAMILY>_TU_SPLIT` | Declarations for the external calls |
| Standalone consumer | Neither | Complete local implementation |

A shared header should diagnose both markers being present for the same family.
Earlier splits sometimes use a group marker. AF2's `LF_PAIR90_TU_SPLIT`, for example, also
controls the caller path in [`tout90.cuh`](../af3/src/tout90.cuh). Check which side each
marker selects before moving a guard between branches. `LF_KSHARD` is a separate numeric
selector, where zero explicitly selects the driver.

## Before moving another definition

1. **Choose the boundary.** Use measured compile time and the expanded kernel list for each
   target. A private implementation behind a small header can also reduce rebuilds.
   Every worker includes its driver, so editing a common header can still rebuild all of them.
2. **Preserve the declaration.** Keep qualifiers, default arguments and alternative signatures
   visible in every compilation. Move a macro used outside a guarded body to a shared location.
   Give exported host helpers one owner. For example, the other attention units call
   `fl90::failLong4xDomain` in the driver.
3. **Check device state.** The sampler writes two step offsets in `LF_DT_OFF`. A separately
   compiled kernel can read a private copy even when its instructions match exactly.
   Keep those readers with the writers or pass the live address explicitly. Exercise different
   nonzero offsets and distinguishable data at step zero and the selected step.
4. **Check the final executable.** Compare launch symbols, device entries and machine code.
   Compare outputs on matched inputs and seeds, including graph replay, a long input and a
   second job in the same process. If a result changes, reproduce it on the same seed first.
   Additional paired seeds help separate a systematic shift from run-to-run variation.
5. **Measure the edit loop.** Match the toolchain, CPU and memory limits, targets and flags.
   Time a clean build through link, two unchanged [incremental builds](README.md#building-quickly),
   a private-body edit and a shared-header edit. Record the slowest unit and the number rebuilt.
   The C++ featuriser can finish later than the last measured CUDA job.

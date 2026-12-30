# How the CUDA build is split

The compiler used to finish most of the small files and then spend minutes on one driver.
A single kernel definition in an included header can expand into hundreds of compiled versions.
We separated a few components behind small interfaces and divided the remaining expensive
definitions among five extra compiler jobs. Each program still produces one executable.

## Follow a kernel from source to object

Start with [`fusedtransition.cuh`](../af3/src/fusedtransition.cuh). Two functions in that file
illustrate why ownership is per definition. `fusedTransitionK` belongs to worker 2 and
`fusedTransitionSK` to worker 1. The callers still use the same names and template arguments.

```text
af3.cu                         LF_KSHARD=0    main, host dispatch, remaining kernels
kshard1_tu.cu  includes af3.cu LF_KSHARD=1    fusedTransitionSK and other kernels
kshard2_tu.cu  includes af3.cu LF_KSHARD=2    fusedTransitionK and other kernels
kshard3_tu.cu  includes af3.cu LF_KSHARD=3    bodies guarded by LF_OWN(3)
kshard4_tu.cu  includes af3.cu LF_KSHARD=4    bodies guarded by LF_OWN(4)
kshard5_tu.cu  includes af3.cu LF_KSHARD=5    bodies guarded by LF_OWN(5)
```

[Worker 2](../af3/src/kshard2_tu.cu) sets its number before including the driver.
[`kshard.h`](../af3/src/kshard.h) makes `LF_OWN(2)` true there. The other five compilations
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

AF3, AF2, ESMFold2, BioEmu-2 and RFD4-Proteina each build their **own** six objects,
plus their other CUDA files. A shared header uses one assignment across all five programs.
For example, the AF2 workers include `af2.cu` and inherit the driver's thread-local settings.
A kernel may emit different versions, or none, in a particular program.

To see the current assignments from the repository root, read the signature above each match.

```sh
git grep -n -E -B 6 '^#if LF_OWN\([1-5]\)' -- af3/src/fusedtransition.cuh
git grep -n -E '^#if LF_OWN\([1-5]\)' -- af3/src af2/src ef2/src bioemu2/src rfd4p/src plm
```

**Give each new kernel in a shared header an owner.** Preserve the signature and template
arguments on both sides of the guard. Use owner 0 for a kernel that reads device state written
by the driver. Keep the definition and declaration of an empty probe consistent with `LF_PROBE`.
Run the [ownership check](check_kshard.py) from the root before submitting the change.

```sh
python3 dev/check_kshard.py
```

The checker follows local includes from all five drivers. It reports source locations that
appear to lack an owner. Check the compiled symbols too, since includes and template
instantiations depend on the build configuration.

## Components with their own source files

| Component | What moved | What the caller keeps |
| --- | --- | --- |
| OFold | [`ofold_driver_tu.cu`](../af3/src/ofold_driver_tu.cu) includes the model and owns its precision setup. | AF3 owns the sampler, graph and guidance state. [`ofold_driver.h`](../af3/src/ofold_driver.h) connects them. |
| Sampler support | [`sampler_options.h`](../af3/src/sampler_options.h), [`sampler_shared.cuh`](../af3/src/sampler_shared.cuh) and [`sampler_pdb.cuh`](../af3/src/sampler_pdb.cuh) give both units the helpers they need. | AF3 parses the process flags. OFold saves the explicit `--no-fp8` choice before deriving its effective precision. |
| ESMFold2 projections | [`ef2gemm90_tu.cu`](../ef2/src/ef2gemm90_tu.cu) compiles the projection launches. [`tma_encoder.cuh`](../af3/src/tma_encoder.cuh) supplies tensor-map support. | [`diffusion.cuh`](../ef2/src/diffusion.cuh) uses the small [interface](../ef2/src/ef2gemm90.h) when linked and the implementation for standalone consumers. |
| Hopper attention | AF3 and AF2 both compile the `af3/src/flash90*.cu` files. | Each build uses its own flags. AF2's extra objects use `LF_TLS=thread_local`. |

[`build.sh`](../build.sh) queues the workers early so the long compilations overlap.
The driver uses host `-O1`, the workers `-O0`. Worker objects go last at link time so the optimized
objects can supply shared weak host functions. CUDA 13 defaults to local template launch stubs.
The driver and its workers use `--static-global-template-stub=false` so a launch can resolve
across objects. See [the NVCC documentation](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#static-global-template-stub).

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

A single CPU and memory budget covers all the compilation jobs in one build. The automatic
limit accounts for available RAM and cgroups. `--jobs=N` overrides both limits with a fixed
number of jobs. AF3 also tries to load code for the five workers while reading weights.
Use `--define=LF_KSHARD_PRELOAD=0` for a comparison with loading on first use. Keep the
loader declarations visible in all six parts. Time fresh and repeated processes separately.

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
   Every worker includes its driver, so editing a common header can still rebuild all six.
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

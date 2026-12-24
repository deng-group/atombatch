# Changelog

## 0.2.4 (2026-12-24)

Corrected results of joined Symmetrix batches (issues #8 and #9), and batching through Symmetrix-XL 0.3.

- Fixed wrong energies, forces, and stresses with Symmetrix-XL 0.2 after atoms moved by a whole lattice vector, for example when ASE's NEB aligns its images or positions are wrapped (issue #8). The trajectory's neighbor cache was reused although its shifts belonged to other periodic images. Atoms are now returned to the images of the cache before the edges are computed.
- Fixed wrong stresses from repeated `TaskContext.evaluate` calls after the neighbor list of a structure changed, with Symmetrix-XL 0.2 and with 0.3 on atombatch 0.2.3 (issue #9). Symmetrix merges the edges of successive calls, and the pair forces are now mapped back to the input edges before the stress is reduced. Symmetrix's native stress reduction is used only when both edge orders agree.
- With Symmetrix-XL 0.3, joined structures are evaluated by Symmetrix's own `symmetrix.batch.JoinedBatchEvaluator` (`JoinedBatcher`), which batches every model family, including MACE-POLAR-1, MACELES, and MACEField, with one neighbor cache per trajectory. Large standard-MACE and MACE-MH-1 structures keep atombatch's prepared path and dedicated calculators. Batches that Symmetrix refuses, such as those with D3 corrections on Symmetrix-XL 0.3.0, are evaluated one structure at a time. Symmetrix-XL 0.1 and 0.2 use the existing paths.
- The installation guide now explains which Symmetrix-XL provides which features: the PyPI release (0.3.0) for batches of every model family, and source builds of the `v0.3-deng` branch for D3 in batches, MACE-POLAR-1 on Metal, and MACE-POLAR-1 fine-tuning, with build recipes for Apple silicon and NVIDIA GPUs. The outdated `metal-preview-1` wheels are no longer recommended.

## 0.2.3 (2026-12-02)

Scheduler changes for long-running and streaming use, and corrected statements on reproducibility (issues #2 to #7).

- `Scheduler.submit` is thread-safe and may be called while `run` is running; such tasks start in the current batch as soon as `max_active` allows (#4). `run` returns every task that finished during the call, `run(on_result=...)` receives each `TaskResult` as its task finishes, and `run(until=event)` keeps serving while idle until `event` is set.
- `Scheduler(round_timeout=...)` starts a round once its first request has waited that many seconds, and later rounds do not wait for the tasks that missed it until they submit again, so a task doing slow Python work between evaluations, or a hung task, no longer holds back the others (#5). `Scheduler.waiting_on()` lists the running tasks without a pending request and the time since each last received a result.
- `Scheduler.batch_log` is a `collections.deque` of the most recent 100,000 calls (`Scheduler(batch_log=n)`, or `None` to keep none), and `Scheduler.batch_totals` counts calls, structures, and atoms per model over the whole run (#3). Code that compared `batch_log` with a list should compare `list(batch_log)`; the examples now report `batch_totals`.
- A task's context holds its calculators weakly, so a calculator the task no longer references releases its Source, and the backend its per-trajectory state such as a Symmetrix neighbor list, at once rather than when the task returns (#6).
- The documentation states that batched results equal independent runs to floating-point rounding, and bit for bit when the model evaluates deterministically (#2). Symmetrix-XL with several OpenMP threads or on a GPU reduces forces in an order that varies between calls, also for its own ASE calculator; with `OMP_NUM_THREADS=1` on a CPU, batched forces are bitwise independent of the batch-mates. See the new Reproducibility section of the design page.
- The performance page includes FP64 MD throughput on an RTX 5090 contributed in #7.
- The installation guide explains which Symmetrix-XL provides which features: the PyPI release (0.1.2) for standard MACE and MACE-MH-1, and source builds of the `v0.2-deng` branch for MACE-POLAR-1 batches and Metal, with build recipes for Apple silicon and NVIDIA GPUs. The outdated `metal-preview-1` wheels are no longer recommended.

## 0.2.2 (2026-11-13)

MACE-POLAR-1 is batched with the `v0.2-deng` branch of the deng-group fork of Symmetrix-XL, which provides `Symmetrix.calculate_polar_batch`.

- MACE-POLAR-1 requests are evaluated in shared native calls through `Symmetrix.calculate_polar_batch` where the installed Symmetrix provides it, instead of one structure at a time. Each structure keeps its own cell, `Atoms.info` inputs, and long-range solver, and the results equal the Symmetrix calculator's to rounding. Calculators with D3 corrections use the batch only when Symmetrix adds the corrections to batched results; the first version of `calculate_polar_batch` omitted them. Requests for properties the batch does not return are still evaluated one at a time.
- Tested on an RTX 4090 (FP32 and FP64) and an M1 Max: batched results match the Symmetrix calculator, and FIRE relaxations of 32 periodic water boxes and 64 isolated methanol molecules take the same number of steps as a sequential ASE loop. With other Symmetrix-XL versions, MACE-POLAR-1 is evaluated one structure at a time as in 0.2.1.

## 0.2.1 (2026-11-13)

Correct results for MACE-POLAR-1 with Symmetrix-XL 0.2, which 0.2.0 evaluated wrongly without an error.

- MACE-POLAR-1 with Symmetrix-XL 0.2 now gives correct results. Only model families whose energy is a sum over local graphs (standard MACE and MACE-MH-1) are joined into one graph; MACE-POLAR-1, MACELES, and other families are evaluated one structure at a time through the Symmetrix calculator. Before, a MACE-POLAR-1 calculator was joined and returned wrong energies and forces without an error (for eight-molecule water boxes, energies off by up to 6.4 eV and forces by up to 9.5 eV/Å).
- Calculators with the native dispersion corrections of Symmetrix-XL 0.2 (`corrections=[D3Correction(...)]` or `dispersion=True`) are evaluated one structure at a time, as with the separate dispersion calculator of 0.1.
- A change of `total_charge`, `total_spin`, `fermi_level`, or `electric_field` in `Atoms.info` causes a new evaluation, as in the Symmetrix calculator, which reads them for MACE-POLAR-1.
- Properties beyond energy, forces, and stress are passed to the backend, so tasks can read the MACE-POLAR-1 dipole with `atoms.get_dipole_moment()`.

## 0.2.0 (2026-11-12)

atombatch supports Symmetrix-XL 0.2, which evaluates its joined batches natively on the device, and remains compatible with Symmetrix-XL 0.1.

- Tested with Symmetrix-XL 0.2 (the `v0.2.0-prepare` branch at `541df62`) and 0.1.2, both built with the Apple GPU backend on an M1 Max. Symmetrix-XL 0.2 evaluates source-keyed joined batches as one prepared segment group on the device, and the atombatch test suite passes against it.
- Batched stress falls back to atombatch's NumPy reduction when the native segmented reduction of Symmetrix-XL 0.2 is unavailable for a call. That happens when the batch did not go through a segment group, for example for structures without a `Source`, and raised `ValueError` before.
- The documentation no longer describes `Symmetrix.calculate_batch` as part of a coming Symmetrix-XL release.

## 0.1.3 (2026-10-17)

Large structures with Symmetrix now run as fast through atombatch as with the Symmetrix calculator alone (issue #1), and atombatch gains random structure searching and an atomate2 integration.

- Large structures (1000 atoms or more by default, `SymmetrixBackend(native_atoms=...)`) are evaluated one at a time on Symmetrix's prepared-geometry path, which keeps the neighbor graph on the device and reduces forces and stress there, instead of in the joined graph, whose host-side work grows with the number of edges. `SymmetrixBackend.from_model(model_file, **options)` also gives up to `max_calculators` (4) large trajectories a calculator of their own, so that Symmetrix can build their neighbor graphs on the device; calculators return to a pool when their task finishes. On an RTX 4090 (FP32), one MD task of 10,648 Si atoms with energy, forces, and stress costs 1.00 times the Symmetrix calculator (4.2 times in 0.1.2), and three such structures per call cost 76.6 ms against 77.4 ms one after another (290 ms in 0.1.2). Each extra calculator costs one model load and about 0.8 GB of device memory at that size (see the performance page).
- `airss` and `hot_airss` run random structure searches, one task per sample, at a given pressure: a random structure relaxed in positions and cell, and for hot-AIRSS a Langevin anneal and a second relaxation. Random structures come from the AIRSS `buildcell` program (`atombatch.workflows.airss.buildcell`, with a seed file or an airsspy `SeedAtoms`) or from a built-in generator without symmetry (`random_structure`); `rank` sorts and merges the minima. `examples/airss_carbon.py` finds diamond, lonsdaleite, and graphite-like carbon at 20 GPa.
- `atombatch.integrations.atomate2.atomate2_task` runs atomate2 makers that go through ASE (`ForceFieldRelaxMaker`, `ForceFieldStaticMaker`, `AseRelaxMaker` subclasses) with batched evaluations and returns the documents the jobs would return. 28 Symmetrix cell relaxations ran 2.4 times faster than the same jobs one after another on an M1 Max. New `atomate2` extra (Python 3.11 or later).
- `molecular_dynamics` passes the moving `Atoms` to observers as a positional argument; observers with a parameter not named `atoms` failed.
- Requests identify their trajectory with a `Source` object, which the scheduler drops when a task finishes, so backends release per-trajectory state at once.
- The package is organized into `atombatch.backends` (base, Symmetrix, TorchSim) and `atombatch.workflows` (relax, NEB, MD, EOS, phonons, Monte Carlo, AIRSS). `from atombatch import ...` is unchanged, and `atombatch.tasks` and `atombatch.symmetrix` still re-export their 0.1.2 contents.
- Examples for every workflow (cell relaxations of all orderings, NEB, MD, phonons, swap Monte Carlo, AIRSS, atomate2) and a SLURM job template, in `examples/` and on the Examples page of the documentation.

## 0.1.2 (2026-10-15)

Faster batched relaxations, tested on CUDA. On an NVIDIA RTX 4090, 64 FIRE relaxations of 40-atom SrTiO3 cells with Symmetrix (FP32) run 4.2 times faster than a sequential ASE loop (1.5 times in 0.1.1), and 4.8 times on an Apple M1 Max, with identical step counts. Results remain identical to independent ASE runs.

- `BatchCalculator.check_state` compares arrays for exact equality before ASE's `np.allclose` tolerance, with the same result as ASE. ASE calls it about four times per optimizer step; overhead per evaluation fell from about 260 to 100 us.
- Batched Symmetrix evaluation keeps one Symmetrix neighbor cache per trajectory, so neighbor lists are rebuilt only when atoms move beyond the neighbor skin, as in the Symmetrix ASE calculator. Requests carry the identity of their calculator in `Atoms.info["atombatch_source"]`. The graph path is used even when `calculate_batch` is available.
- Cached neighbor edges are updated by one loop compiled with Numba (`atombatch.backends._edges`), identical bit for bit to Symmetrix's own (74 instead of 200 us per structure). The `symmetrix` extra installs Numba; without it, a NumPy version with the same results is used.
- The batched graph is passed to Symmetrix as `int32` arrays instead of Python lists, which were converted element by element.
- The check for Symmetrix's slow ASE neighbor-list fallback also works with the neighbor-list wrapper of symmetrix-xl PR #2.
- Tested on an RTX 4090 with the Symmetrix-XL 0.1.1 CUDA wheel and with MACE through TorchSim. The installation guide documents two CUDA environment problems found there: the Symmetrix CUDA wheels loading an older `libnvrtc.so` or `libcudart.so`, and Triton needing Python development headers.
- README restructured around installation and a Symmetrix quick start. `ATOMBATCH_MACE_DEVICE` selects the device of the MACE test, and the benchmark script takes `--dtype`.

## 0.1.1 (2026-10-15)

- The `symmetrix` extra installs matscipy. Without it, Symmetrix uses ASE's Python neighbor list, and batched relaxations with the `metal-preview-1` wheel ran three times slower than a sequential loop. atombatch now warns when Symmetrix has fallen back to the ASE neighbor list.
- Tested with the `metal-preview-1` Symmetrix-XL wheels (Metal, no `calculate_batch`): batched results match the Symmetrix calculator, and 64 FIRE relaxations ran 2.0 times faster than a sequential loop with identical step counts.
- Releases are published to PyPI from GitHub Actions with trusted publishing.

## 0.1.0 (2026-10-15)

First public release.

- Scheduler that runs unmodified ASE tasks in worker threads and evaluates their pending energy and force requests in one batched call per model, with refill from a queue (`max_active`) and a per-model atom budget (`max_atoms`).
- Tasks: single points, relaxations with any ASE optimizer and cell filter, NEB (regular and climbing image), and molecular dynamics with any ASE integrator.
- Batched workflows: `TaskContext.evaluate` for independent structures, force sets for phonopy and phono3py (`displacement_forces`), equations of state (`equation_of_state`), and swap Monte Carlo with replica exchange (`swap_monte_carlo`).
- Backends: Symmetrix-XL from 0.1.1 (native `calculate_batch` when available, otherwise one joined neighbor graph per call), TorchSim models (MACE, fairchem, SevenNet, ORB, MatterSim, NequIP, Nequix, metatomic), user functions, and any ASE calculator evaluated sequentially.
- Results agree with independent ASE runs and with the models' own ASE calculators to rounding.
- Benchmarks: on an Apple M1 Max GPU with Symmetrix, 6.2 times higher model throughput at 64 structures per call and 3.0 times faster FIRE relaxations than a sequential ASE loop.
- Documentation (Sphinx), unit and integration tests, and a benchmark script.

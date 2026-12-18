# Changelog

Notable changes to meerkat-monitor, newest first. Versions follow the release tags (`v<version>`) and the PyPI releases. When releasing, change the version's "unreleased" to the release date and use its section as the GitHub release notes.

## 0.4.2 - unreleased

### Fixed

- Child CPU time (`cpu_times_children`, and with it `cpu_cores_busy`) was undercounted when the work ran in short-lived child processes, such as a new `multiprocessing.Pool` for every call: a child's CPU after its last sample was lost when it exited, and a child that lived less than one sampling interval was never counted. simpeg's stitched 1D simulation opens a pool for every forward and Jacobian. On a synthetic check (8 workers, 0.5 s interval, a pool per call) 0.4.1 missed 37% of the children's CPU; 0.4.2 misses none. On Linux and macOS the CPU of exited children now comes from the operating system's own total (`getrusage(RUSAGE_CHILDREN)`), added to the live children's CPU from psutil.
- Under WSL2, child CPU could be counted twice: the start time psutil reports for a process can flip between two values a second apart there, which made a live child look like an exited one plus a new one. Seen as `cpu_cores_busy` of 39-155 cores on a 22-thread machine. The new method keeps no per-child record of exited children, so this cannot happen.
- Windows has no `resource` module and keeps the 0.4.1 method, with its undercount for short-lived children.

## 0.4.1 - 2026-12-11

### Changed

- The README has a meerkat icon at the top (`docs/images/meerkat_icon.svg` and `.png`), so the project page on PyPI shows it too. No code changes.

## 0.4.0 - 2026-12-11

### Added

- Child processes are monitored, on by default; `ResourceMonitor(children=False)` turns it off. Libraries that do their heavy work in a `multiprocessing.Pool` (simpeg's forward modeling and Jacobian, for one) run it in child processes, which a monitor of the calling process alone does not see: on a simpeg inversion of an AEM line, the pool workers used about 95% of the CPU time. New columns: `n_children`, `memory_rss_children` [GiB] and `cpu_times_children` [s]. A child's CPU time is kept after it exits, so workers that come and go with each pool call are still counted.
- `cpu_cores_busy`: how many cores' worth of CPU this process and its children used over each sampling interval, and `memory_rss_job`: the resident memory of this process and its children together [GiB].
- The machine's per-core CPU use, on by default; `ResourceMonitor(per_core=False)` turns it off. Columns `machine_core<i>_pct` [%]. This covers the whole machine, since the operating system moves processes between cores and which cores a process used cannot be told.
- `plot_logs()` adds child processes to the memory and CPU panels, a cores-busy panel, and the per-core use as a strip. `get_section_summary()` adds `mean_cpu_cores_busy` and, with children, `peak_rss_children_gb` and `peak_rss_job_gb`.
- The example notebook now covers sections, a process pool, PyTorch on a GPU and JAX, with its workloads in `example_notebooks/example_workloads.py`.

### Changed

- `plot_logs()` panel labels are shorter and give their units, and the default figure height grows with the number of panels.

### Known limits

- Child memory is each child's resident memory summed, so pages shared between processes are counted more than once and the total reads high.
- Work a child does after its last sample is not counted, so children that live only a few sampling intervals are undercounted. Sample faster for pools of short tasks.

## 0.3.0 - 2026-12-04

### Added

- GPU monitoring alongside CPU and RAM, on by default; `ResourceMonitor(gpu=False)` turns it off. Sources, each used only when present:
  - PyTorch: allocated and reserved memory per CUDA device (ROCm builds included) and on Apple MPS.
  - JAX: memory in use and peak per GPU device.
  - NVIDIA: whole-GPU memory and utilization, with the new `[nvidia]` extra.
  - AMD: whole-GPU VRAM and graphics activity, with the new `[amd]` extra.
  - Apple: GPU utilization and GPU memory in use, read from `ioreg`.
- GPU columns in `get_logs()` with the unit in the name, GPU memory and utilization panels in `plot_logs()`, and per-section GPU memory peaks in `get_section_summary()`.
- `section(..., sync=True)`: sections wait for queued PyTorch GPU work at their start and end, so their times include it.
- `scripts/gpu_check.py` to check GPU monitoring on a real machine.

### Tested on

- Apple M4 Max, macOS, torch 2.15 on MPS: PyTorch and Apple columns, section sync.
- NVIDIA RTX 500 Ada laptop GPU (4 GiB, driver 596.58), Windows, torch 2.14.1 and 2.15 with CUDA 13.2, on Python 3.10 and 3.12: PyTorch and NVIDIA columns, section sync.
- JAX on CPU only (it reports no memory there, so no columns). JAX on a GPU and AMD GPUs have only been tested with fakes.

### Problems found on real hardware, and what was done

NVIDIA utilization fails intermittently. On the Windows laptop GPU, NVML's utilization call failed with an "Unknown" error on every other call while the GPU was idle, and worked on the next call. Under load it never failed. The first version treated any error as a broken source and stopped NVIDIA monitoring after the second sample. Now a reading that fails with "Unknown" (or "Not supported") is NaN for that sample only, and the next sample tries again. Any other NVML error still stops NVIDIA monitoring with a printed warning.

GPU power draw is not recorded. On the same laptop GPU, about 1 in 10 NVML power readings was junk: 23 of 240 readings taken over a minute at idle were exactly 364.092 or 365.892 W, on a board whose power limit is 49.9 W. Every other reading was between 1.2 W (idle) and about 50 W (full load). Left in, the junk values would have made power plots and power peaks meaningless. The options considered were:

- keep every reading as the driver reports it, and document the junk;
- blank readings above a threshold, such as twice the board's power limit, to remove the junk while keeping real readings;
- blank anything above the board's limit, which would also cut real short spikes;
- drop power entirely.

Power was dropped. A threshold is a guess about one driver's failure mode that may not hold for the next one, and keeping junk values would mislead anyone reading the plots. Dropping it also keeps the sources consistent: the Apple source has no power reading at all without sudo, so every GPU source now reports the same two things, memory and utilization. The AMD power reading was dropped with it; its unit had not been confirmed on hardware anyway. If power is wanted later, it should come back with a test on a desktop or server GPU, where NVML power is expected to be reliable, and with a decision on how to handle junk values.

## 0.2.0 - 2026-12-02

First release under the name meerkat-monitor; previously released as emerald-monitor. Import `meerkat_monitor` instead of `emerald_monitor`. The monitoring code is unchanged from 0.1.0.

### Changed

- Package renamed to `meerkat-monitor` (import `meerkat_monitor`).
- License metadata is an SPDX `License-Expression: MIT`.
- The memory plot axes are labeled GiB, the unit `memory_rss` is in.
- Releases are built and uploaded by GitHub Actions through PyPI trusted publishing.

### Fixed

- The source distribution now includes `tests/conftest.py`, `tests/helpers.py` and `pytest.ini`, so its tests run.
- The `section()` docstring no longer says `plot_logs()` shades sections.

## 0.1.0 - 2026-09-29

Released as emerald-monitor.

### Added

- `resource_monitor()` context manager that starts and stops a monitor around a block.
- Sections: `section()` and `mark()` label spans of a run, and `get_section_summary()` gives each section's duration, peak memory and memory change.
- A pytest suite.

### Fixed

- `get_logs()` could raise `IndexError` when called while the monitor was sampling; each sample is now stored as one record.
- `stop_logging()` now waits for the sampling thread to exit, so no sample is added after it returns.

### Changed

- numpy is no longer pinned to 1.26.4.

## 0.0.2 - 2024-09-01

Released as emerald-monitor. First release: `ResourceMonitor` samples a process's CPU times and resident memory between `start_logging()` and `stop_logging()`, with `get_logs()` returning a DataFrame and `plot_logs()` plotting memory, CPU times and their changes.

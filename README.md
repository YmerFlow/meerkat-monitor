# meerkat-monitor

<p align="center">
  <img src="https://raw.githubusercontent.com/YmerFlow/meerkat-monitor/master/docs/images/meerkat_icon.png" alt="A pixel-art meerkat standing sentry over a green grid" width="160">
</p>

A small monitoring class built around psutil. It records the CPU, RAM and GPU use of the current Python process and its child processes between starting and stopping the monitor, so you can see afterwards what a run cost and when.

The name: in a group of meerkats, one stands sentry while the rest get on with foraging, and calls out when something is coming. This package does the same job for your code, from a background thread.

This package was previously released as `emerald-monitor` (0.1.0 and earlier). Replace `emerald_monitor` with `meerkat_monitor` in your imports. What changed in each release is in [CHANGELOG.md](https://github.com/YmerFlow/meerkat-monitor/blob/master/CHANGELOG.md).

## Install

```
pip install meerkat-monitor
```

For NVIDIA or AMD whole-GPU statistics, add the matching extra (see [GPUs](#gpus)):

```
pip install "meerkat-monitor[nvidia]"
pip install "meerkat-monitor[amd]"      # Linux x86-64 only
```

## Usage

The simplest way is the context manager, which starts the monitor on entry and stops it on exit, even if the code inside raises:

```python
from meerkat_monitor import resource_monitor

with resource_monitor() as monitor:
    run_my_job()

logs = monitor.get_logs()
```

You can also drive the monitor by hand:

```python
from meerkat_monitor import ResourceMonitor

monitor = ResourceMonitor(logging_interval=1)   # seconds between samples
monitor.start_logging()
run_my_job()
monitor.stop_logging()
```

A monitor runs once: create a new one for each run.

### Sections

The timeline says how much memory and CPU were used and when, but not what the code was doing at the time. Wrap the stages of a run in sections to record that:

```python
with resource_monitor() as monitor:
    with monitor.section('load'):
        data = load()
    with monitor.section('invert'):
        model = invert(data)

monitor.get_section_summary()
```

`get_section_summary()` returns one row per section with its duration in seconds, peak memory and memory change in GiB, the cores' worth of CPU it used on average, and its share of the total time.

### Plots and logs

View a plot of the logs with `monitor.plot_logs()`:

![image](https://github.com/user-attachments/assets/5b97d775-5d2e-4e13-91a9-86f9b593e2e4)

and the logs as a pandas DataFrame with `monitor_info = monitor.get_logs()`:

![image](https://github.com/user-attachments/assets/294ca81f-4cbf-4e37-a980-f0031438eac3)

`memory_rss` is the resident memory in GiB. The `cpu_times_*` columns are cumulative CPU seconds, and `elapsed_time` is seconds since the first sample. Export the logs with any pandas writer, for example `monitor_info.to_csv('monitor_log.csv', index=False)`.

See the example notebook in `example_notebooks/` for a fuller walk-through: NumPy, a process pool, PyTorch on a GPU and JAX, each in its own section.

### Child processes and CPU cores

Many libraries do their heavy work in other processes: a `multiprocessing.Pool`, joblib workers, a solver started as a subprocess. The monitor follows them by default and adds:

- `n_children`, `memory_rss_children` (their resident memory summed, in GiB) and `cpu_times_children` (their cumulative CPU seconds). Children of children are included, and a child's CPU time is kept after it exits, so pool workers that come and go are still counted.
- `memory_rss_job`: the memory of this process and its children together, in GiB.
- `cpu_cores_busy`: how many cores' worth of CPU this process and its children used over each sampling interval. 4.0 means four cores kept fully busy.
- `machine_core<i>_pct`: how busy each core of the machine was, in percent. This is the whole machine, other programs included: the operating system moves processes between cores, so which cores your job used cannot be told apart.

Here is `plot_logs()` for an AEM inversion with simpeg, which runs its forward modeling and Jacobian in a pool of 4 worker processes. The process itself sits at one core and then almost idle; the workers do nearly all the work, and the per-core strip shows them moving between the machine's cores:

![plot_logs with child processes and per-core use](https://raw.githubusercontent.com/YmerFlow/meerkat-monitor/master/docs/images/plot_logs_children.png)

`ResourceMonitor(children=False)` and `ResourceMonitor(per_core=False)` turn these off. Two things to know:

- Child memory is each child's resident memory added up, so memory the processes share is counted more than once and the total reads high.
- On Linux and macOS, the CPU time of children that have exited comes from the operating system's own total, so it is exact however short-lived they are. Windows has no such total: there a child's work after its last sample is not counted, so children that live for only a few sampling intervals are undercounted. Use a shorter `logging_interval` for pools of short tasks on Windows.

### GPUs

GPU monitoring is on by default and uses whatever it finds; `ResourceMonitor(gpu=False)` turns it off. Nothing changes in how you call the monitor:

```python
import torch
from meerkat_monitor import resource_monitor

with resource_monitor() as monitor:
    with monitor.section('train'):
        model = train(model.to('cuda'))   # or 'mps' on Apple Silicon

monitor.get_section_summary()   # now includes peak GPU memory per section
monitor.plot_logs()             # now includes GPU memory and utilization panels
```

Here is `plot_logs()` for a run on an Apple M-series Mac: matrix multiplications on the GPU for about 5 s, with idle time before and after. The bottom two panels are the GPU ones:

![plot_logs with GPU panels](https://raw.githubusercontent.com/YmerFlow/meerkat-monitor/master/docs/images/plot_logs_gpu.png)

There are two kinds of source:

| Source | What it measures | Needs | Columns |
|---|---|---|---|
| PyTorch | Memory held by this process's tensors, per device (CUDA, which includes ROCm builds, and Apple MPS) | torch imported by your code | `torch_cuda<i>_allocated_gib`, `torch_cuda<i>_reserved_gib`, `torch_mps_allocated_gib`, `torch_mps_driver_gib` |
| JAX | Memory in use and peak, per GPU device | jax imported and in use by your code | `jax_gpu<i>_in_use_gib`, `jax_gpu<i>_peak_gib` |
| NVIDIA | Whole-GPU memory and utilization | the `[nvidia]` extra and an NVIDIA driver | `nvidia<i>_mem_used_gib`, `nvidia<i>_mem_total_gib`, `nvidia<i>_util_pct` |
| AMD | Whole-GPU VRAM and graphics activity | the `[amd]` extra and ROCm | `amd<i>_mem_used_gib`, `amd<i>_mem_total_gib`, `amd<i>_util_pct` |
| Apple | GPU utilization and unified memory the GPU has in use | macOS (read from `ioreg`, no sudo) | `apple<i>_util_pct`, `apple<i>_mem_used_gib` |

The framework sources see only that framework's memory in this process; the device sources see the whole GPU, including other processes. Memory is in GiB and utilization in percent. GPU power draw is not recorded: some laptop drivers report junk power values, and the Apple source has none to match. When GPU data is present, `plot_logs()` adds a GPU memory and a GPU utilization panel, and `get_section_summary()` adds the peak of each GPU memory column per section.

A few things to know:

- The monitor never imports torch or JAX, and does not read a framework until your code has started using the GPU through it, so it never creates a GPU context or triggers JAX's memory preallocation. A framework first used after the monitor starts gets NaN in its columns for the earlier samples.
- GPU work runs asynchronously, so `section()` waits for queued PyTorch GPU work at its start and end, and its time includes that work. Pass `sync=False` to skip this. JAX work is not waited for.
- Inside a container, NVIDIA and AMD report the GPUs the container was given.
- Apple's `ioreg` statistics are not a documented interface. If a macOS update changes them, the monitor prints a warning, drops the Apple source and carries on with the rest.
- A single NVIDIA reading that fails with NVML's "Unknown" error (seen for utilization on an idle Windows laptop GPU) is NaN for that sample; the next sample tries again.
- If any GPU source fails during a run in any other way, it is dropped with a printed warning and CPU/RAM sampling continues.

## Running the tests

Install the test extra and run pytest from the repository root:

```
pip install -e .[test]
pytest
```

The tests use a short sampling interval and run headlessly (matplotlib is pinned to the Agg backend), so the whole suite takes a few seconds and never opens a plot window.

The GPU tests use fake GPU sources and fake vendor libraries, so they pass on any machine, GPU or not, and say nothing about real hardware. To check GPU monitoring on a real GPU, install the package with the matching extra and torch on that machine and run:

```
python -u scripts/gpu_check.py
```

It prints the GPU sources it found and their readings, loads the GPU with torch for a few seconds inside a section, and prints the GPU columns and the section summary.

## Releasing

Releases go to PyPI from GitHub Actions through PyPI trusted publishing, so no API token is stored anywhere. To release:

1. Bump `version` in `setup.py`, give the version's entry in [CHANGELOG.md](CHANGELOG.md) its release date, and merge that to `master`.
2. Create a GitHub release with a tag `v<version>` (for example `v0.2.0`), using the version's changelog section as the release notes.
3. The `Publish to PyPI` workflow builds the sdist and wheel, checks the tag matches the version, and uploads them.

import psutil
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from threading import Thread

import contextlib

try:
    import resource      # Linux and macOS: the OS's own CPU total of collected child processes
except ImportError:      # Windows has no resource module
    resource = None

from . import gpu as _gpu

@contextlib.contextmanager
def resource_monitor(*arg, **kw):
    monitor = ResourceMonitor(*arg, **kw)
    monitor.start_logging()
    try:
        yield monitor
    finally:
        monitor.stop_logging()
#
# with resource_monitor() as monitor:
#   do_inversion()

# logs = monitor.get_logs()


GIB = 1024 ** 3   # bytes per GiB


class ResourceMonitor(Thread):
    """Sample this process's CPU time, memory and GPU use on a background thread.

    Parameters
    ----------
    logging_interval : float
        Time between samples [s].
    gpu : bool
        Also sample GPUs (default True). Each GPU source is used only if it is present: PyTorch
        or JAX memory once the calling code has started using a GPU through them, and NVIDIA,
        AMD or Apple device statistics if the machine has that GPU (NVIDIA and AMD need the
        ``[nvidia]`` / ``[amd]`` extras). See ``meerkat_monitor.gpu``.
    children : bool
        Also sample this process's child processes, such as the workers of a
        ``multiprocessing.Pool`` (default True): their number, memory [GiB] and CPU time [s].
        See ``get_logs()`` for what is and is not counted.
    per_core : bool
        Also sample how busy each CPU core of the machine is [%] (default True). This is the
        whole machine, other programs included: the operating system moves processes between
        cores, so which cores a process used cannot be told apart.
    """

    def __init__(self, logging_interval=1, gpu=True, children=True, per_core=True):
        super().__init__()
        self.daemon = True  # Set as daemon to terminate with main program
        self.running = False
        # One list of (epoch, cpu_times, memory_info, gpu_values, other_values) tuples rather
        # than parallel lists. get_logs() used to size the frame from len(self.epoch_time) and
        # then index the others; called while run() was mid-append that raised IndexError on
        # the shorter lists.
        self.samples = []
        self.marks = []          # (name, t_start, t_end) spans, see mark()/section()
        self.kernel_process = psutil.Process()
        self.logging_interval = logging_interval
        self.gpu = gpu
        self.gpu_samplers = []   # (source name, sampler) pairs, opened in start_logging()
        self.children = children
        self.per_core = per_core
        self._child_cpu = {}     # (pid, create time) of each live child -> its CPU time [s] when last seen
        self._exited_cpu = 0.0   # Windows only: CPU time [s] of exited children, as last seen
        self._reaped_cpu0 = 0.0  # OS total of collected children's CPU [s] when monitoring started
        self._children_cpu = 0.0 # highest children's CPU total so far [s]; the column never dips
        self._core_times = None  # previous per-core psutil.cpu_times(percpu=True) reading

    # Kept so existing callers that read these keep working.
    @property
    def epoch_time(self):
        return [s[0] for s in self.samples]

    @property
    def cpu_times(self):
        return [s[1] for s in self.samples]

    @property
    def memory_info(self):
        return [s[2] for s in self.samples]

    def start_logging(self):
        # Check if already running to avoid conflicts
        if self.running:
            print("Monitoring already in progress.")
            return
        self.running = True
        # Find the GPU sources on this machine once, before the first sample
        if self.gpu:
            self.gpu_samplers = _gpu.open_samplers()
        # Per-core use is a difference between two readings; take the first one now
        if self.per_core:
            self._core_times = psutil.cpu_times(percpu=True)
        # Children collected before monitoring started are not this run's; count from here
        self._reaped_cpu0 = _reaped_cpu()
        self.start()  # Thread automatically calls run()

    def stop_logging(self, join=True, timeout=None):
        """Stop sampling.

        ``join`` waits for the sampling thread to actually exit before returning. Without it the
        thread can still be inside its ``time.sleep(logging_interval)`` and append one more
        sample after the caller believes logging has stopped.
        """
        self.running = False
        if join and self.is_alive():
            self.join(timeout if timeout is not None else self.logging_interval + 1.0)

    def run(self):
        while self.running:
            try:
                kernel_process = self.kernel_process
                now = time.time()
                cpu_times = kernel_process.cpu_times()
                memory_info = kernel_process.memory_info()

            except (psutil.NoSuchProcess, psutil.AccessDenied):
                # Handle potential issues with the kernel process
                print(f"Error monitoring process with PID {self.kernel_process.pid}. Stopping logging.")
                break
            # Children and per-core use, one dict of column -> value like the GPU values
            other = {}
            if self.children:
                other.update(self._sample_children())
            if self.per_core:
                other.update(self._sample_cores())
            # Appended as ONE tuple so a reader can never see a partially-written sample.
            self.samples.append((now, cpu_times, memory_info, self._sample_gpus(), other))
            time.sleep(self.logging_interval)  # Use the set logging interval # s

    def _sample_children(self):
        """Number, memory [GiB] and cumulative CPU time [s] of this process's child processes.

        Children of children are included. Memory is the sum of the live children's resident
        memory, which counts pages they share with this process or each other once per child,
        so it reads high.

        CPU time is that of the live children (from psutil) plus that of the children that have
        exited and been collected since monitoring started. On Linux and macOS the second part
        is the operating system's own total (``getrusage(RUSAGE_CHILDREN)``), so it is exact
        however short-lived the children are; a child moves from the live sum to that total, at
        its full CPU time, when it is collected. A child that has exited but is not yet
        collected is briefly in neither, so the total is held at its highest value so far.
        Windows has no such total: there an exited child counts with the CPU time it had at its
        last sample, so short-lived children are undercounted.
        """
        seen = {}       # child key -> CPU time [s], for the children alive now
        rss = 0         # bytes
        for child in self.kernel_process.children(recursive=True):
            try:
                # With the OS total, a child's key only has to tell live children apart, and
                # its pid does. Windows tracks exited children too, where a pid can be reused,
                # so there it is pid + start time. (Under WSL2 the start time psutil reports
                # can flip between two values, so it must not be the key there.)
                key = child.pid if resource is not None else (child.pid, child.create_time())
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            try:
                with child.oneshot():
                    t = child.cpu_times()
                    child_rss = child.memory_info().rss
            except psutil.NoSuchProcess:
                # Exited (or a zombie) since the list was taken: counted as exited below
                continue
            except psutil.AccessDenied:
                # Not readable right now: keep the CPU time it had, so it does not look exited
                if key in self._child_cpu:
                    seen[key] = self._child_cpu[key]
                continue
            seen[key] = t.user + t.system
            rss += child_rss
        live_cpu = sum(seen.values())
        if resource is not None:
            # Exited children: their full CPU time once collected, from the OS. No per-child
            # bookkeeping, so nothing is lost when a child exits between samples and nothing
            # is counted twice if a child's reported start time changes (seen under WSL2).
            total = (_reaped_cpu() - self._reaped_cpu0) + live_cpu
        else:
            # Windows: children seen last time and gone now keep the CPU time they had then
            for key, cpu in self._child_cpu.items():
                if key not in seen:
                    self._exited_cpu += cpu
            total = self._exited_cpu + live_cpu
        self._child_cpu = seen
        # Cumulative, so it never goes down: an exited child that is not yet collected is
        # briefly in neither part of the total
        self._children_cpu = max(self._children_cpu, total)
        return {'n_children': len(seen),
                'memory_rss_children': rss / GIB,
                'cpu_times_children': self._children_cpu}

    def _sample_cores(self):
        """How busy each CPU core of the machine was since the last sample [%], as columns."""
        now = psutil.cpu_times(percpu=True)
        busy = {f'machine_core{i}_pct': _busy_pct(a, b)
                for i, (a, b) in enumerate(zip(self._core_times, now))}
        self._core_times = now
        return busy

    def _sample_gpus(self):
        """Read every open GPU source into one dict; drop (with a warning) any that fails."""
        values = {}
        for name, sampler in list(self.gpu_samplers):
            try:
                values.update(sampler())
            except Exception as e:
                # Report and keep going: one broken GPU source should not end CPU/RAM monitoring.
                print(f"meerkat-monitor: {name} GPU monitoring failed ({e!r}); "
                      f"no more {name} samples this run.")
                self.gpu_samplers.remove((name, sampler))
        return values

    def mark(self, name, t_start, t_end):
        """Record a named span against the same clock as the samples (``time.time()``)."""
        self.marks.append({'section': name, 'start': float(t_start), 'end': float(t_end)})

    @contextlib.contextmanager
    def section(self, name, verbose=True, sync=True):
        """Label a span of the run.

        The sample timeline says how much memory and CPU were used and when; it has no idea what
        the process was doing. Wrapping work in a section records the boundaries so the timeline
        can be attributed afterwards: ``get_section_summary()`` gives per-section duration and
        peak memory. ``plot_logs()`` does not draw sections.

            with monitor.section('load'):
                ...

        Parameters
        ----------
        name : str
            Label for the span.
        verbose : bool
            Print the section name on entry and its duration [s] on exit.
        sync : bool
            Wait for queued PyTorch GPU work at the start and end of the section (default True).
            GPU work runs asynchronously, so without this a section can end while its GPU work is
            still running and its time would be too short. Has no effect when torch is not using
            a GPU. JAX work is not waited for.
        """
        # Let GPU work queued before the section finish, so it is not counted in this one
        if sync:
            _gpu.synchronize()
        t0 = time.time()
        if verbose:
            print(f"  -- {name} ...")
        try:
            yield self
        finally:
            # Let this section's queued GPU work finish before taking the end time
            if sync:
                _gpu.synchronize()
            t1 = time.time()
            self.mark(name, t0, t1)
            if verbose:
                print(f"  -- {name}: {t1 - t0:,.1f} s")

    def get_section_summary(self):
        """Per-section duration, peak RSS and RSS change. Empty if no sections were marked.

        Each row also has ``mean_cpu_cores_busy``: the cores' worth of CPU this process and its
        children used on average within the section [cores]. With ``children``,
        ``peak_rss_children_gb`` is the children's highest summed memory and ``peak_rss_job_gb``
        the highest of this process and its children together [GiB]. When GPU columns
        were sampled, each GPU memory column ``<col>_gib`` adds a ``peak_<col>_gib`` column: its
        highest value [GiB] within the section.
        """
        if not self.marks:
            return pd.DataFrame()
        logs = self.get_logs()
        # GPU memory columns, without the device totals (constant, so their peak says nothing)
        gpu_mem_columns = [c for c in _gpu_columns(logs) if c.endswith('_gib') and '_total_' not in c]
        rows = []
        for m in self.marks:
            w = logs[(logs.epoch_time >= m['start']) & (logs.epoch_time <= m['end'])]
            row = {
                'section': m['section'],
                'seconds': m['end'] - m['start'],
                'peak_rss_gb': w.memory_rss.max() if len(w) else np.nan,
                'delta_rss_gb': (w.memory_rss.iloc[-1] - w.memory_rss.iloc[0]) if len(w) > 1
                                else np.nan,
                'n_samples': len(w),
                'mean_cpu_cores_busy': w.cpu_cores_busy.mean() if len(w) else np.nan,
            }
            if 'memory_rss_children' in logs:
                row['peak_rss_children_gb'] = w.memory_rss_children.max() if len(w) else np.nan
                row['peak_rss_job_gb'] = w.memory_rss_job.max() if len(w) else np.nan
            # Highest GPU memory in the section, per GPU memory column
            for c in gpu_mem_columns:
                row[f'peak_{c}'] = w[c].max() if len(w) else np.nan
            rows.append(row)
        out = pd.DataFrame(rows)
        out['pct_time'] = 100 * out.seconds / out.seconds.sum()
        return out

    def get_logs(self):
        """The samples as a DataFrame, one row per sample.

        Returns
        -------
        pandas.DataFrame
            Always: ``epoch_time`` [s since 1970], ``elapsed_time`` [s since the first sample],
            ``memory_rss`` (this process's resident memory [GiB]), ``cpu_times_user``,
            ``cpu_times_system`` and ``cpu_times_total`` (this process's cumulative CPU time
            [s]), the UTC date and time, and ``cpu_cores_busy``: cores' worth of CPU used by this
            process and its children over the interval before each sample [cores], NaN in the
            first row, and ``memory_rss_job``: resident memory of this process and its children
            together [GiB].

            With ``children``: ``n_children``, ``memory_rss_children`` (their resident memory
            summed [GiB]; shared pages are counted once per child, so it reads high) and
            ``cpu_times_children`` (their cumulative CPU time [s]; exact for children that
            have exited and been collected on Linux and macOS, see ``_sample_children``).

            With ``per_core``: ``machine_core<i>_pct``, how busy each core of the machine was
            over the interval before each sample [%], whatever was running on it.

            With GPU sources: one column per GPU value, see ``meerkat_monitor.gpu``.
        """
        columns =['epoch_time', 'elapsed_time', 'memory_rss', 'cpu_times_user', 'cpu_times_system', 'cpu_times_total']
        samples = list(self.samples)          # snapshot; run() may still be appending
        monitor_info = pd.DataFrame(np.ones([len(samples), len(columns)]), columns=columns)
        for ii in range(0, len(samples), 1):
            now_time = samples[ii][0]
            gm_time = time.gmtime(now_time)

            numdec = 3
            dec_sec = f'0{np.round(gm_time.tm_sec + (now_time - np.floor(now_time)), numdec)}0'
            dec_sec = dec_sec.split('.')[0][-2:] + '.' + dec_sec.split('.')[1][:numdec]

            monitor_info.loc[ii, 'epoch_time'] = now_time
            monitor_info.loc[ii, 'elapsed_time'] = now_time - samples[0][0]
            monitor_info.loc[ii, 'gm_year'] = gm_time.tm_year
            monitor_info.loc[ii, 'gm_month'] = gm_time.tm_mon
            monitor_info.loc[ii, 'gm_day'] = gm_time.tm_mday
            monitor_info.loc[ii, 'gm_time'] = f"{gm_time.tm_hour}:{gm_time.tm_min}:{dec_sec}"
            monitor_info.loc[ii, 'memory_rss'] = samples[ii][2].rss / (1024 ** 3)
            monitor_info.loc[ii, 'cpu_times_user'] = samples[ii][1].user
            monitor_info.loc[ii, 'cpu_times_system'] = samples[ii][1].system
            monitor_info.loc[ii, 'cpu_times_total'] = samples[ii][1].user + samples[ii][1].system

        # Child-process and per-core columns, when they were sampled
        other = pd.DataFrame([s[4] for s in samples], index=monitor_info.index)
        if len(other.columns):
            monitor_info = pd.concat([monitor_info, other], axis=1)
        if len(samples):
            # Cores' worth of CPU used in each interval by this process and its children:
            # CPU seconds used / wall seconds passed. NaN in the first row, which has no interval.
            job_cpu = monitor_info.cpu_times_total + monitor_info.get('cpu_times_children', 0)
            monitor_info['cpu_cores_busy'] = job_cpu.diff() / monitor_info.epoch_time.diff()
            # Memory of this process and its children together [GiB]
            monitor_info['memory_rss_job'] = (monitor_info.memory_rss
                                              + monitor_info.get('memory_rss_children', 0))

        # GPU columns, one per value any GPU source reported. A source that starts mid-run (torch
        # first used after the monitor started) leaves NaN in its columns for the earlier rows.
        gpu_values = pd.DataFrame([s[3] for s in samples], index=monitor_info.index)
        if len(gpu_values.columns):
            monitor_info = pd.concat([monitor_info, gpu_values], axis=1)
        return monitor_info

    def plot_logs(self, time_key='elapsed_time', figsize=None):
        """Plot the logs, one panel per measure, against a shared time axis.

        Panels: memory [GiB] and its change per sample; cumulative CPU time [s] and its change
        per sample; cores busy (this process and its children) [cores]; then, when sampled, the
        machine's per-core use as a strip [%] and GPU memory [GiB] and utilization [%].

        Parameters
        ----------
        time_key : str
            Column for the time axis: ``'elapsed_time'`` [s since the first sample] or
            ``'epoch_time'`` [s since 1970].
        figsize : tuple of float, optional
            Figure size [inches]. Default: 10 wide and 1.6 per panel.
        """
        monitor_info = self.get_logs()
        t = monitor_info[time_key]
        has_children = 'memory_rss_children' in monitor_info
        core_columns = [c for c in monitor_info.columns if c.startswith('machine_core')]
        # One extra panel for GPU memory and one for GPU utilization, only if they were sampled
        gpu_columns = _gpu_columns(monitor_info)
        gpu_mem_columns = [c for c in gpu_columns if c.endswith('_gib') and '_total_' not in c]
        gpu_util_columns = [c for c in gpu_columns if c.endswith('_pct')]
        nrows = 5 + bool(core_columns) + bool(gpu_mem_columns) + bool(gpu_util_columns)

        fig, axs = plt.subplots(nrows=nrows, ncols=1, sharex=True,
                                figsize=figsize or (10, 1.6 * nrows))
        # Memory: this process, and its children and both together when sampled (GiB)
        axs[0].plot(t, monitor_info.memory_rss, label="this process", c='blue')
        if has_children:
            axs[0].plot(t, monitor_info.memory_rss_children, label="child processes", c='purple')
            axs[0].plot(t, monitor_info.memory_rss_job, label="this process + children", c='red')
            axs[0].legend()
        axs[0].set_ylabel("memory (GiB)")

        axs[1].plot(t, monitor_info.memory_rss.diff(), label="this process", c='blue')
        if has_children:
            axs[1].plot(t, monitor_info.memory_rss_children.diff(), label="child processes", c='purple')
            axs[1].legend()
        axs[1].set_ylabel("memory change (GiB)")

        axs[2].plot(t, monitor_info.cpu_times_total, label='total', c="red")
        axs[2].plot(t, monitor_info.cpu_times_system, label='system', c="green")
        axs[2].plot(t, monitor_info.cpu_times_user, label='user', c="orange")
        if has_children:
            axs[2].plot(t, monitor_info.cpu_times_children, label='child processes', c="purple")
        axs[2].legend()
        axs[2].set_ylabel("CPU time (s)")

        axs[3].plot(t, monitor_info.cpu_times_total.diff(), label="total_change", c='red')
        axs[3].plot(t, monitor_info.cpu_times_system.diff(), label="system_change", c='green')
        axs[3].plot(t, monitor_info.cpu_times_user.diff(), label="user_change", c='orange')
        if has_children:
            axs[3].plot(t, monitor_info.cpu_times_children.diff(), label="children_change", c='purple')
        axs[3].legend()
        axs[3].set_ylabel("CPU time change (s)")

        # Cores busy: this process and its children together, and this process alone
        n_cores = psutil.cpu_count()
        axs[4].plot(t, monitor_info.cpu_cores_busy, label="this process + children", c='red')
        if has_children:
            alone = monitor_info.cpu_times_total.diff() / monitor_info.epoch_time.diff()
            axs[4].plot(t, alone, label="this process", c='blue')
        axs[4].legend()
        axs[4].set_ylim(0, n_cores)
        axs[4].set_ylabel(f"cores busy (of {n_cores})")

        ax_i = 5
        if core_columns:
            # One row per core of the machine, darker = busier, whatever was running on it
            cores = np.arange(len(core_columns))
            mesh = axs[ax_i].pcolormesh(t, cores, monitor_info[core_columns].to_numpy().T,
                                        shading='nearest', cmap='Blues', vmin=0, vmax=100)
            # Colorbar in an inset just right of the panel, so the panel keeps the full width
            # and its time axis lines up with the panels above
            cax = axs[ax_i].inset_axes([1.01, 0, 0.012, 1])
            fig.colorbar(mesh, cax=cax, label="busy (%)")
            axs[ax_i].set_ylabel("machine core")
            ax_i += 1

        # GPU panels follow the CPU ones; the device total (a constant) is left out of the plot
        if gpu_mem_columns:
            for c in gpu_mem_columns:
                axs[ax_i].plot(monitor_info[time_key], monitor_info[c], label=c)
            axs[ax_i].legend()
            axs[ax_i].set_ylabel("GPU memory (GiB)")
            ax_i += 1
        if gpu_util_columns:
            for c in gpu_util_columns:
                axs[ax_i].plot(monitor_info[time_key], monitor_info[c], label=c)
            axs[ax_i].legend()
            axs[ax_i].set_ylabel("GPU utilization (%)")

        axs[-1].set_xlabel(f"{time_key} (s)")

        plt.tight_layout()
        plt.show()


def _reaped_cpu():
    """CPU time [s] of this process's exited children it has collected, from the OS; 0 on Windows."""
    if resource is None:
        return 0.0
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def _busy_pct(before, after):
    """How busy one CPU core was between two psutil.cpu_times() readings [%]; NaN if no time passed."""
    total = sum(after) - sum(before)
    # On Linux guest time is also counted in user time; take it out once, as psutil does
    for field in ('guest', 'guest_nice'):
        total -= getattr(after, field, 0) - getattr(before, field, 0)
    # Idle, and time waiting for disk or network (Linux iowait), is not busy
    idle = sum(getattr(after, f, 0) - getattr(before, f, 0) for f in ('idle', 'iowait'))
    if total <= 0:
        return np.nan
    # Clamped: rounding in the counters can put an idle core a hair below 0
    return min(100.0, max(0.0, 100 * (total - idle) / total))


def _gpu_columns(logs):
    """Names of the GPU columns in a get_logs() frame, in their original order."""
    return [c for c in logs.columns if c.startswith(_gpu.GPU_PREFIXES)]

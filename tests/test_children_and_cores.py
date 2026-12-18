"""Child processes, cores busy and the machine's per-core use.

The child-process tests run a real multiprocessing pool, the situation the feature exists for:
libraries such as simpeg do their heavy work in pool workers, which a monitor of this process
alone does not see.
"""

import collections
import contextlib
import multiprocessing
import time
from types import SimpleNamespace

import numpy as np
import psutil
import pytest

import meerkat_monitor
from meerkat_monitor import ResourceMonitor, _busy_pct, _reaped_cpu

from helpers import FAST_INTERVAL, SAMPLE_WINDOW, burn, drain

N_WORKERS = 2
WORK = 0.8          # seconds each worker keeps a core busy


@pytest.fixture(scope='module')
def pool_logs():
    """Logs of a monitor that watched a two-worker pool burn CPU and hold memory."""
    m = ResourceMonitor(logging_interval=0.05)
    m.start_logging()
    time.sleep(0.1)
    with m.section('pool', verbose=False):
        with multiprocessing.Pool(N_WORKERS) as pool:
            pool.map(burn, [WORK] * N_WORKERS)
    time.sleep(0.1)
    drain(m)
    return m.get_logs(), m.get_section_summary()


def test_sees_the_pool_workers(pool_logs):
    logs, _ = pool_logs
    assert logs.n_children.max() >= N_WORKERS
    # Each worker holds 50 MiB while working, on top of its interpreter
    assert logs.memory_rss_children.max() > N_WORKERS * 50 / 1024


def test_counts_the_workers_cpu_after_they_exit(pool_logs):
    logs, _ = pool_logs
    # The pool is gone by the last sample, and its CPU time is still counted. Each worker's
    # last interval may be missed (see _sample_children), so allow one interval per worker
    # and some slack for a loaded machine. Not zero children at the end: multiprocessing can
    # leave helper processes running (the resource tracker; the forkserver, the default start
    # method on Linux from Python 3.14), so check only that the workers went away.
    assert logs.n_children.iloc[-1] <= logs.n_children.max() - N_WORKERS
    assert logs.cpu_times_children.iloc[-1] > N_WORKERS * (WORK - 0.05) * 0.7
    # Cumulative, so it never goes down
    assert (logs.cpu_times_children.diff().dropna() >= -1e-9).all()


def test_cores_busy_includes_the_workers(pool_logs):
    logs, summary = pool_logs
    # This process alone sits mostly idle while the workers run; with them it is near N_WORKERS
    assert logs.cpu_cores_busy.max() > 1.2
    row = summary.set_index('section').loc['pool']
    assert row.mean_cpu_cores_busy > 1.0
    assert row.peak_rss_children_gb > N_WORKERS * 50 / 1024
    assert row.peak_rss_job_gb >= row.peak_rss_children_gb


def test_job_memory_is_process_plus_children(sampled_monitor):
    logs = sampled_monitor.get_logs()
    assert logs.memory_rss_job.tolist() == pytest.approx(
        (logs.memory_rss + logs.memory_rss_children).tolist())


def test_cores_busy_is_cpu_seconds_per_wall_second(sampled_monitor):
    logs = sampled_monitor.get_logs()
    job = logs.cpu_times_total + logs.cpu_times_children
    expected = job.diff() / logs.epoch_time.diff()
    assert np.isnan(logs.cpu_cores_busy.iloc[0])
    assert logs.cpu_cores_busy.iloc[1:].tolist() == pytest.approx(expected.iloc[1:].tolist())


def test_no_child_columns_when_turned_off():
    m = ResourceMonitor(logging_interval=FAST_INTERVAL, children=False)
    m.start_logging()
    time.sleep(SAMPLE_WINDOW)
    logs = drain(m).get_logs()
    assert not {'n_children', 'memory_rss_children', 'cpu_times_children'} & set(logs.columns)
    # Job memory is then this process alone
    assert logs.memory_rss_job.tolist() == pytest.approx(logs.memory_rss.tolist())
    # Cores busy is then this process alone
    expected = logs.cpu_times_total.diff() / logs.epoch_time.diff()
    assert logs.cpu_cores_busy.iloc[1:].tolist() == pytest.approx(expected.iloc[1:].tolist())


def test_one_per_core_column_per_core_of_the_machine(sampled_monitor):
    logs = sampled_monitor.get_logs()
    cores = [c for c in logs.columns if c.startswith('machine_core')]
    assert len(cores) == psutil.cpu_count()
    values = logs[cores].to_numpy()
    finite = values[np.isfinite(values)]
    assert ((finite >= 0) & (finite <= 100)).all()


def test_no_per_core_columns_when_turned_off():
    m = ResourceMonitor(logging_interval=FAST_INTERVAL, per_core=False)
    m.start_logging()
    time.sleep(SAMPLE_WINDOW)
    logs = drain(m).get_logs()
    assert not any(c.startswith('machine_core') for c in logs.columns)


def test_busy_pct_from_two_readings():
    T = collections.namedtuple('scputimes', 'user system idle')
    assert _busy_pct(T(1, 1, 8), T(4, 2, 9)) == pytest.approx(80.0)   # 4 of 5 s busy
    assert np.isnan(_busy_pct(T(1, 1, 8), T(1, 1, 8)))                # no time passed


def test_busy_pct_leaves_out_iowait_and_guest():
    T = collections.namedtuple('scputimes', 'user system idle iowait guest guest_nice')
    # 10 s: user 4 (of which guest 2, counted in user already), idle 3, iowait 3
    before = T(0, 0, 0, 0, 0, 0)
    after = T(4, 0, 3, 3, 2, 0)
    assert _busy_pct(before, after) == pytest.approx(100 * 4 / 10)


# --- Child CPU against the operating system's own count (0.4.2 fix) ---

needs_os_total = pytest.mark.skipif(meerkat_monitor.resource is None,
                                    reason='no resource module (Windows): no OS total to compare')


@needs_os_total
def test_a_new_pool_per_call_is_counted_in_full():
    """Short-lived workers, each living less than one sampling interval, all counted.

    0.4.1 kept a child's CPU only as of its last sample, so this missed most of it.
    """
    os_before = _reaped_cpu()
    m = ResourceMonitor(logging_interval=0.5, per_core=False)     # longer than each pool lives
    m.start_logging()
    for _ in range(4):
        with multiprocessing.Pool(N_WORKERS) as pool:             # a new pool for every call
            pool.map(burn, [0.3] * N_WORKERS)
    time.sleep(0.7)                                               # a sample after the last pool
    logs = drain(m).get_logs()
    os_total = _reaped_cpu() - os_before                          # CPU [s] of the collected workers
    assert os_total > 0.5
    # Exact up to the CPU of any helper process still alive at the end (resource tracker,
    # forkserver), which is counted live by the monitor and not yet by the OS
    assert logs.cpu_times_children.iloc[-1] == pytest.approx(os_total, rel=0.1)


class _FakeChild:
    """A live child whose reported start time flips on every read, as psutil's does under WSL2."""

    def __init__(self, pid, cpu):
        self.pid, self.cpu, self._reads = pid, cpu, 0

    def create_time(self):
        self._reads += 1
        return 1000.0 + self._reads % 2                           # [s since 1970], flips by 1 s

    def oneshot(self):
        return contextlib.nullcontext()

    def cpu_times(self):
        return SimpleNamespace(user=self.cpu, system=0.0)         # [s]

    def memory_info(self):
        return SimpleNamespace(rss=100 * 1024 ** 2)               # [bytes]


@needs_os_total
def test_a_flipping_start_time_is_not_counted_twice():
    """Two live children, start times flipping: child CPU stays their CPU, never double it."""
    kids = [_FakeChild(101, 2.0), _FakeChild(102, 3.0)]
    m = ResourceMonitor(per_core=False)
    m.kernel_process = SimpleNamespace(children=lambda recursive=True: kids)
    m._reaped_cpu0 = _reaped_cpu()                                # as start_logging() would
    for step in range(5):
        for k in kids:
            k.cpu += 1.0                                          # each child works 1 s per sample
        values = m._sample_children()
        assert values['n_children'] == 2
        assert values['cpu_times_children'] == pytest.approx(5.0 + 2.0 * (step + 1), abs=0.05)

"""ResourceMonitor.plot_logs(), rendered headlessly.

conftest pins matplotlib to the Agg backend, so ``plt.show()`` inside plot_logs() is a no-op and
nothing is drawn to a screen. These tests only check that the call builds the expected figure
without raising -- the appearance of the plot is not asserted.
"""

import time

import matplotlib.pyplot as plt
import pytest

from meerkat_monitor import ResourceMonitor

from helpers import FAST_INTERVAL, SAMPLE_WINDOW, drain, panels


def new_figure(before):
    """The single figure created since the ``before`` snapshot of plt.get_fignums()."""
    created = set(plt.get_fignums()) - set(before)
    assert len(created) == 1
    return plt.figure(created.pop())


@pytest.mark.parametrize('time_key', ['elapsed_time', 'epoch_time'])
def test_builds_one_panel_per_measure(sampled_monitor, time_key):
    before = plt.get_fignums()
    assert sampled_monitor.plot_logs(time_key=time_key) is None

    fig = new_figure(before)
    axs = panels(fig)
    # Memory, memory change, cpu times, cpu times change, cores busy -- each has lines --
    # then the machine's per-core strip, drawn as a mesh with its own colorbar.
    assert len(axs) == 6
    assert all(len(ax.lines) >= 1 for ax in axs[:5])
    assert axs[4].get_ylabel().startswith('cores busy')
    assert axs[5].get_ylabel() == 'machine core' and len(axs[5].collections) == 1
    assert len(axs[5].child_axes) == 1             # the strip's colorbar, inset beside it
    assert axs[-1].get_xlabel() == f'{time_key} (s)'


def test_without_children_or_per_core_there_is_no_strip():
    m = ResourceMonitor(logging_interval=FAST_INTERVAL, children=False, per_core=False)
    m.start_logging()
    time.sleep(SAMPLE_WINDOW)
    drain(m)
    before = plt.get_fignums()
    m.plot_logs()

    axs = panels(new_figure(before))
    assert len(axs) == 5
    # Only this process's memory line when children are not sampled
    assert len(axs[0].lines) == 1


def test_children_add_lines_to_the_memory_and_cpu_panels(sampled_monitor):
    before = plt.get_fignums()
    sampled_monitor.plot_logs()

    axs = panels(new_figure(before))
    assert [ln.get_label() for ln in axs[0].lines] == ['this process', 'child processes',
                                                       'this process + children']
    assert 'child processes' in [ln.get_label() for ln in axs[2].lines]
    assert [ln.get_label() for ln in axs[4].lines] == ['this process + children', 'this process']


def test_honors_the_figsize_argument(sampled_monitor):
    before = plt.get_fignums()
    sampled_monitor.plot_logs(figsize=(4, 3))

    fig = new_figure(before)
    # tight_layout adjusts the axes, not the canvas.
    assert tuple(fig.get_size_inches()) == (4, 3)


def test_default_height_grows_with_the_panels(sampled_monitor):
    before = plt.get_fignums()
    sampled_monitor.plot_logs()

    fig = new_figure(before)
    assert tuple(fig.get_size_inches()) == pytest.approx((10, 1.6 * 6))


def test_plots_the_memory_series_actually_sampled(sampled_monitor):
    before = plt.get_fignums()
    sampled_monitor.plot_logs()

    fig = new_figure(before)
    xdata, ydata = fig.axes[0].lines[0].get_data()
    logs = sampled_monitor.get_logs()
    assert len(xdata) == len(logs)
    assert ydata.tolist() == pytest.approx(logs.memory_rss.tolist())

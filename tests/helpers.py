"""Constants and helpers shared by the meerkat_monitor tests."""

# Fast enough that the whole suite stays well under a few seconds, slow enough that the
# sampling loop does not simply spin the CPU.
FAST_INTERVAL = 0.01

# How long a monitor is allowed to sample for. Many multiples of FAST_INTERVAL so that
# "at least one sample was collected" is not a coin flip on a loaded machine.
SAMPLE_WINDOW = 0.2

# Upper bound on any join()/settle wait, so a hung thread fails the test instead of the suite.
JOIN_TIMEOUT = 5.0


def panels(fig):
    """The plot panels of a plot_logs() figure, without the colorbar of the per-core strip."""
    return [ax for ax in fig.axes if ax.get_label() != '<colorbar>']


def burn(seconds):
    """Keep one core busy for ``seconds`` [s] and hold some memory; a pool worker task.

    Module level, so a multiprocessing pool can import it under the spawn start method.
    """
    import time
    block = bytearray(50 * 1024 ** 2)   # 50 MiB held while working
    end = time.perf_counter() + seconds
    x = 0
    while time.perf_counter() < end:
        x += 1
    return len(block) + x * 0


def drain(monitor, timeout=JOIN_TIMEOUT):
    """Stop a running monitor and wait for its sampling thread to actually exit.

    ``ResourceMonitor.stop_logging()`` only clears the ``running`` flag; the thread can still be
    parked in ``time.sleep(logging_interval)`` and append one more sample afterwards. Tests must
    not read ``get_logs()`` while ``run()`` may be mid-append, because ``get_logs()`` sizes the
    frame from ``epoch_time`` and then indexes ``cpu_times``/``memory_info``, which are appended
    a moment later. Joining here keeps the tests deterministic without asserting anything about
    that timing.
    """
    monitor.stop_logging()
    if monitor.is_alive():
        monitor.join(timeout)
    return monitor

"""GPU monitoring, tested with fake GPU sources and fake vendor libraries.

CI machines have no GPU, so nothing here touches a real one. The fakes mimic only the parts of
torch, JAX, nvidia-ml-py (pynvml) and amdsmi that meerkat_monitor.gpu calls.
"""

import math
import sys
import time
import types

import matplotlib.pyplot as plt
import pytest

from meerkat_monitor import ResourceMonitor, gpu

from helpers import FAST_INTERVAL, SAMPLE_WINDOW, drain, panels

GIB = 1024 ** 3

# The real open_samplers, kept before conftest's autouse fixture swaps it out in every test
OPEN_SAMPLERS = gpu.open_samplers


@pytest.fixture
def fake_sources(monkeypatch):
    """Make open_samplers() return a fake device: memory used/total and utilization."""
    def fake_device():
        return {'nvidia0_mem_used_gib': 2.0, 'nvidia0_mem_total_gib': 8.0, 'nvidia0_util_pct': 50.0}
    monkeypatch.setattr(gpu, 'open_samplers', lambda: [('fake', fake_device)])


@pytest.fixture
def sampled_gpu_monitor(fake_sources):
    m = ResourceMonitor(logging_interval=FAST_INTERVAL)
    m.start_logging()
    time.sleep(SAMPLE_WINDOW)
    return drain(m)


# --- the monitor with GPU sources -----------------------------------------------------------

def test_gpu_values_become_log_columns(sampled_gpu_monitor):
    logs = sampled_gpu_monitor.get_logs()
    assert len(logs) > 0
    assert (logs.nvidia0_mem_used_gib == 2.0).all()
    assert (logs.nvidia0_util_pct == 50.0).all()
    # the CPU/RAM columns are still there and come first
    assert list(logs.columns[:3]) == ['epoch_time', 'elapsed_time', 'memory_rss']


def test_gpu_false_never_opens_gpu_sources(monkeypatch):
    def must_not_be_called():
        raise AssertionError('open_samplers called with gpu=False')
    monkeypatch.setattr(gpu, 'open_samplers', must_not_be_called)
    m = ResourceMonitor(logging_interval=FAST_INTERVAL, gpu=False)
    m.start_logging()
    time.sleep(SAMPLE_WINDOW)
    logs = drain(m).get_logs()
    assert not any(c.startswith(gpu.GPU_PREFIXES) for c in logs.columns)


def test_a_failing_source_is_dropped_and_the_rest_keep_sampling(monkeypatch, capsys):
    def broken():
        raise RuntimeError('driver went away')
    def working():
        return {'apple0_util_pct': 10.0}
    monkeypatch.setattr(gpu, 'open_samplers', lambda: [('broken', broken), ('apple', working)])
    m = ResourceMonitor(logging_interval=FAST_INTERVAL)
    m.start_logging()
    time.sleep(SAMPLE_WINDOW)
    logs = drain(m).get_logs()

    out = capsys.readouterr().out
    assert out.count('broken GPU monitoring failed') == 1   # reported once, then dropped
    assert 'driver went away' in out
    assert [name for name, _ in m.gpu_samplers] == ['apple']
    assert len(logs) > 1 and (logs.apple0_util_pct == 10.0).all()


def test_a_source_that_starts_mid_run_leaves_nan_before_it(monkeypatch):
    calls = {'n': 0}
    def late():
        calls['n'] += 1
        return {'torch_cuda0_allocated_gib': 1.0} if calls['n'] > 2 else {}
    monkeypatch.setattr(gpu, 'open_samplers', lambda: [('torch', late)])
    m = ResourceMonitor(logging_interval=FAST_INTERVAL)
    m.start_logging()
    time.sleep(SAMPLE_WINDOW)
    logs = drain(m).get_logs()
    assert logs.torch_cuda0_allocated_gib.iloc[:2].isna().all()
    assert (logs.torch_cuda0_allocated_gib.iloc[2:] == 1.0).all()


def test_plot_adds_gpu_memory_and_utilization_panels(sampled_gpu_monitor):
    before = plt.get_fignums()
    sampled_gpu_monitor.plot_logs()
    fig = plt.figure((set(plt.get_fignums()) - set(before)).pop())
    # Memory, memory change, cpu times, cpu times change, cores busy, per-core strip, then GPU
    axs = panels(fig)
    assert len(axs) == 8
    assert axs[6].get_ylabel() == 'GPU memory (GiB)'
    # the device total is a constant and is left off the memory panel
    assert [ln.get_label() for ln in axs[6].lines] == ['nvidia0_mem_used_gib']
    assert axs[7].get_ylabel() == 'GPU utilization (%)'
    assert axs[-1].get_xlabel() == 'elapsed_time (s)'


def test_section_summary_has_gpu_memory_peaks(fake_sources):
    m = ResourceMonitor(logging_interval=FAST_INTERVAL)
    m.start_logging()
    with m.section('work', verbose=False):
        time.sleep(SAMPLE_WINDOW)
    summary = drain(m).get_section_summary()
    assert summary.loc[0, 'peak_nvidia0_mem_used_gib'] == 2.0
    assert 'peak_nvidia0_mem_total_gib' not in summary.columns


@pytest.mark.parametrize('sync, expected_calls', [(True, 2), (False, 0)])
def test_section_syncs_the_gpu_at_both_edges(monkeypatch, monitor, sync, expected_calls):
    calls = []
    monkeypatch.setattr(gpu, 'synchronize', lambda: calls.append(time.time()))
    with monitor.section('s', verbose=False, sync=sync):
        pass
    assert len(calls) == expected_calls


# --- framework sources -------------------------------------------------------------------------

def fake_torch(cuda_initialized=True, n_cuda=2, mps=False, mps_allocated=0):
    """A stand-in for the torch module: CUDA devices i hold i GiB allocated, i + 1 reserved."""
    synced = []
    cuda = types.SimpleNamespace(
        is_initialized=lambda: cuda_initialized,
        device_count=lambda: n_cuda,
        memory_allocated=lambda i: i * GIB,
        memory_reserved=lambda i: (i + 1) * GIB,
        synchronize=lambda i: synced.append(('cuda', i)),
    )
    mps_mod = types.SimpleNamespace(
        current_allocated_memory=lambda: mps_allocated,
        driver_allocated_memory=lambda: 3 * GIB,
        synchronize=lambda: synced.append(('mps',)),
    )
    backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps))
    torch = types.SimpleNamespace(cuda=cuda, mps=mps_mod, backends=backends)
    return torch, synced


def test_torch_sampler_is_empty_without_torch(monkeypatch):
    monkeypatch.delitem(sys.modules, 'torch', raising=False)
    assert gpu.sample_torch() == {}


def test_torch_sampler_does_not_read_uninitialized_cuda(monkeypatch):
    torch, _ = fake_torch(cuda_initialized=False)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    assert gpu.sample_torch() == {}


def test_torch_sampler_reads_each_cuda_device(monkeypatch):
    torch, _ = fake_torch()
    monkeypatch.setitem(sys.modules, 'torch', torch)
    assert gpu.sample_torch() == {
        'torch_cuda0_allocated_gib': 0.0, 'torch_cuda0_reserved_gib': 1.0,
        'torch_cuda1_allocated_gib': 1.0, 'torch_cuda1_reserved_gib': 2.0,
    }


def test_torch_sampler_reads_mps(monkeypatch):
    torch, _ = fake_torch(cuda_initialized=False, mps=True, mps_allocated=GIB // 2)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    assert gpu.sample_torch() == {'torch_mps_allocated_gib': 0.5, 'torch_mps_driver_gib': 3.0}


def test_synchronize_waits_on_every_cuda_device_and_used_mps(monkeypatch):
    torch, synced = fake_torch(mps=True, mps_allocated=1)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    gpu.synchronize()
    assert synced == [('cuda', 0), ('cuda', 1), ('mps',)]


def test_synchronize_skips_unused_mps_and_missing_torch(monkeypatch):
    torch, synced = fake_torch(cuda_initialized=False, mps=True, mps_allocated=0)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    gpu.synchronize()
    assert synced == []
    monkeypatch.delitem(sys.modules, 'torch')
    gpu.synchronize()   # no torch: nothing to do, no error


def install_fake_jax(monkeypatch, initialized):
    """Put a fake jax with one GPU and one CPU device into sys.modules."""
    gpu_device = types.SimpleNamespace(
        platform='gpu', id=0,
        memory_stats=lambda: {'bytes_in_use': 2 * GIB, 'peak_bytes_in_use': 3 * GIB})
    cpu_device = types.SimpleNamespace(platform='cpu', id=0, memory_stats=lambda: None)
    jax = types.SimpleNamespace(local_devices=lambda: [gpu_device, cpu_device])
    xla_bridge = types.SimpleNamespace(backends_are_initialized=lambda: initialized)
    monkeypatch.setitem(sys.modules, 'jax', jax)
    monkeypatch.setitem(sys.modules, 'jax._src.xla_bridge', xla_bridge)


def test_jax_sampler_waits_for_jax_to_be_initialized(monkeypatch):
    install_fake_jax(monkeypatch, initialized=False)
    assert gpu.sample_jax() == {}


def test_jax_sampler_reads_gpu_devices_only(monkeypatch):
    install_fake_jax(monkeypatch, initialized=True)
    assert gpu.sample_jax() == {'jax_gpu0_in_use_gib': 2.0, 'jax_gpu0_peak_gib': 3.0}


# --- device sources ---------------------------------------------------------------------------

def fake_pynvml(driver=True, util_supported=True, util_flaky=False):
    """A stand-in for nvidia-ml-py's pynvml module with one GPU.

    ``util_flaky`` makes utilization fail with NVMLError_Unknown on every other call, as a
    Windows laptop GPU does while idle.
    """
    class NVMLError(Exception):
        pass
    errors = {name: type(name, (NVMLError,), {}) for name in
              ('NVMLError_LibraryNotFound', 'NVMLError_DriverNotLoaded', 'NVMLError_NotSupported',
               'NVMLError_Unknown', 'NVMLError_GpuIsLost')}
    util_calls = []

    def init():
        if not driver:
            raise errors['NVMLError_DriverNotLoaded']()

    def util(handle):
        util_calls.append(handle)
        if not util_supported:
            raise errors['NVMLError_NotSupported']()
        if util_flaky and len(util_calls) % 2 == 0:
            raise errors['NVMLError_Unknown']()
        return types.SimpleNamespace(gpu=75)

    return types.SimpleNamespace(
        NVMLError=NVMLError, **errors,
        nvmlInit=init,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda i: f'handle{i}',
        nvmlDeviceGetMemoryInfo=lambda h: types.SimpleNamespace(used=4 * GIB, total=16 * GIB),
        nvmlDeviceGetUtilizationRates=util,
    )


def test_nvidia_sampler_reads_memory_and_utilization(monkeypatch):
    monkeypatch.setitem(sys.modules, 'pynvml', fake_pynvml())
    assert gpu.open_nvidia()() == {
        'nvidia0_mem_used_gib': 4.0, 'nvidia0_mem_total_gib': 16.0,
        'nvidia0_util_pct': 75,
    }


def test_nvidia_unsupported_reading_is_nan(monkeypatch):
    monkeypatch.setitem(sys.modules, 'pynvml', fake_pynvml(util_supported=False))
    assert math.isnan(gpu.open_nvidia()()['nvidia0_util_pct'])


def test_nvidia_unknown_error_is_nan_for_that_sample_only(monkeypatch):
    monkeypatch.setitem(sys.modules, 'pynvml', fake_pynvml(util_flaky=True))
    sample = gpu.open_nvidia()
    readings = [sample()['nvidia0_util_pct'] for _ in range(4)]
    assert readings[0] == 75 and readings[2] == 75
    assert math.isnan(readings[1]) and math.isnan(readings[3])


def test_nvidia_other_errors_still_raise(monkeypatch):
    pynvml = fake_pynvml()
    def lost(handle):
        raise pynvml.NVMLError_GpuIsLost()
    pynvml.nvmlDeviceGetMemoryInfo = lost
    monkeypatch.setitem(sys.modules, 'pynvml', pynvml)
    with pytest.raises(pynvml.NVMLError_GpuIsLost):
        gpu.open_nvidia()()


def test_nvidia_without_a_driver_is_not_opened(monkeypatch):
    monkeypatch.setitem(sys.modules, 'pynvml', fake_pynvml(driver=False))
    assert gpu.open_nvidia() is None


def test_nvidia_without_the_package_is_not_opened(monkeypatch):
    monkeypatch.setitem(sys.modules, 'pynvml', None)   # makes "import pynvml" raise ImportError
    assert gpu.open_nvidia() is None


def fake_amdsmi(driver=True):
    """A stand-in for the amdsmi module with one GPU whose activity reading is unsupported."""
    class AmdSmiLibraryException(Exception):
        pass

    def init():
        if not driver:
            raise AmdSmiLibraryException()

    def usage(handle, mem_type):
        assert mem_type == 'VRAM'
        return 6 * GIB   # bytes

    return types.SimpleNamespace(
        AmdSmiLibraryException=AmdSmiLibraryException,
        AmdSmiMemoryType=types.SimpleNamespace(VRAM='VRAM'),
        amdsmi_init=init,
        amdsmi_get_processor_handles=lambda: ['handle0'],
        amdsmi_get_gpu_memory_usage=usage,
        amdsmi_get_gpu_memory_total=lambda h, t: 64 * GIB,
        amdsmi_get_gpu_activity=lambda h: {'gfx_activity': 'N/A'},
    )


def test_amd_sampler_reads_memory_with_na_as_nan(monkeypatch):
    monkeypatch.setitem(sys.modules, 'amdsmi', fake_amdsmi())
    values = gpu.open_amd()()
    assert values['amd0_mem_used_gib'] == 6.0
    assert values['amd0_mem_total_gib'] == 64.0
    assert not any('power' in k for k in values)
    assert math.isnan(values['amd0_util_pct'])


def test_amd_without_a_driver_is_not_opened(monkeypatch):
    monkeypatch.setitem(sys.modules, 'amdsmi', fake_amdsmi(driver=False))
    assert gpu.open_amd() is None


# ioreg output from an Apple M-series Mac, cut down to the part the parser reads
IOREG_TEXT = ('+-o AGXAcceleratorG16X  <class AGXAcceleratorG16X>\n'
              '    "PerformanceStatistics" = {"In use system memory (driver)"=0,'
              '"Alloc system memory"=102774112256,"Tiler Utilization %"=0,'
              '"Renderer Utilization %"=3,"Device Utilization %"=12,'
              '"In use system memory"=1393704960}\n')


def test_parse_ioreg_reads_utilization_and_memory():
    assert gpu.parse_ioreg(IOREG_TEXT) == [(12.0, 1393704960.0)]


def test_parse_ioreg_without_gpu_statistics_is_empty():
    assert gpu.parse_ioreg('+-o IOAccelerator  <class IOAccelerator>\n') == []


def test_apple_sampler_converts_memory_to_gib(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'darwin')
    monkeypatch.setattr(gpu, '_run_ioreg', lambda: IOREG_TEXT)
    assert gpu.open_apple()() == {'apple0_util_pct': 12.0,
                                  'apple0_mem_used_gib': 1393704960 / GIB}


def test_apple_is_not_opened_off_macos(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'linux')
    assert gpu.open_apple() is None


# --- opening the sources ------------------------------------------------------------------------

def test_open_samplers_skips_a_source_that_errors_while_opening(monkeypatch, capsys):
    # conftest replaces open_samplers for the whole suite; this test needs the real one
    monkeypatch.setattr(gpu, 'open_samplers', OPEN_SAMPLERS)
    def broken():
        raise OSError('library is the wrong architecture')
    monkeypatch.setattr(gpu, 'open_nvidia', broken)
    monkeypatch.setattr(gpu, 'open_amd', lambda: None)
    monkeypatch.setattr(gpu, 'open_apple', lambda: (lambda: {}))
    names = [name for name, _ in gpu.open_samplers()]
    assert names == ['torch', 'jax', 'apple']
    assert 'could not open nvidia GPU monitoring' in capsys.readouterr().out

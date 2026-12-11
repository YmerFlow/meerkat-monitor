"""Small workloads for the example notebook: NumPy, a process pool, PyTorch and JAX.

They live in a module, not in notebook cells, because pool workers have to import the function
they run: under the spawn start method (the default on macOS and Windows) a function defined in
a notebook cannot be found by the workers.
"""
import multiprocessing
import time

import numpy as np

MIB = 1024 ** 2   # bytes per MiB


def numpy_work(n=2000):
    """Multiply some random integer arrays, with a short pause before and after.

    Parameters
    ----------
    n : int
        Side of the square arrays; memory grows as n**2 (about 32 MiB each at the default).
    """
    time.sleep(0.25)                                     # idle, so the work stands out on the plot
    a = np.random.randint(0, 1000, (1, n))
    b = np.tile(a, (n, 1))                               # n x n
    c = a * b
    d = np.random.randint(0, 1000, c.shape)
    e = c * d
    time.sleep(0.25)
    return e.sum()


def burn(seconds, mib=100):
    """Keep one core busy for ``seconds`` [s] while holding ``mib`` [MiB] of memory; a pool task."""
    block = np.ones(int(mib * MIB) // 8)                 # float64, 8 bytes each
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        block[:1000] += 1.0                              # touch the memory, use the CPU
    return float(block[0])


def pool_work(n_workers=4, seconds=3.0, mib=100):
    """Run ``n_workers`` busy tasks of ``seconds`` [s] each in a process pool.

    The work happens in child processes, which is what the monitor's child-process columns
    and the cores-busy line are for.
    """
    with multiprocessing.Pool(n_workers) as pool:
        return pool.starmap(burn, [(seconds, mib)] * n_workers)


def torch_device():
    """The GPU PyTorch can use here ('cuda' or 'mps'), or None without torch or a GPU."""
    try:
        import torch
    except ImportError:
        return None
    if torch.cuda.is_available():                        # NVIDIA, or AMD with a ROCm build
        return 'cuda'
    if torch.backends.mps.is_available():                # Apple Silicon
        return 'mps'
    return None


def torch_work(device, seconds=5.0, n=4096):
    """Multiply two n x n float32 matrices on ``device`` for ``seconds`` [s]; returns the count."""
    import torch
    a = torch.randn(n, n, device=device)                 # n*n*4 bytes each, 64 MiB at the default
    b = torch.randn(n, n, device=device)
    count, end = 0, time.perf_counter() + seconds
    while time.perf_counter() < end:
        c = a @ b
        count += 1
        if device == 'cuda':
            torch.cuda.synchronize()                     # wait, so the loop paces the GPU
        else:
            torch.mps.synchronize()
    del a, b, c
    return count


def jax_available():
    """The platform JAX runs on here ('gpu', 'cpu', ...), or None without JAX."""
    try:
        import jax
    except ImportError:
        return None
    return jax.default_backend()


def jax_work(seconds=5.0, n=4096):
    """Multiply two n x n float32 matrices with JAX for ``seconds`` [s]; returns the count.

    Runs on JAX's default device: a GPU when JAX has one, otherwise the CPU.
    """
    import jax
    import jax.numpy as jnp
    key_a, key_b = jax.random.split(jax.random.PRNGKey(0))
    a = jax.random.normal(key_a, (n, n), dtype=jnp.float32)
    b = jax.random.normal(key_b, (n, n), dtype=jnp.float32)
    count, end = 0, time.perf_counter() + seconds
    while time.perf_counter() < end:
        (a @ b).block_until_ready()                      # JAX is asynchronous; wait for each product
        count += 1
    return count

"""Run with pytest -q -s test_fft2_benchmark.py to see timings."""

import os
import platform
from statistics import median
from time import perf_counter

import numpy as np
import pytest
import scipy
from scipy import fft


# Adjust these settings to compare other timing configurations.
REPEATS = 7
ITERATIONS = 5


def time_calls(transform, data, iterations):
    start = perf_counter()
    for _ in range(iterations):
        transform(data)
    return (perf_counter() - start) / iterations


def benchmark(data, workers, repeats, iterations):
    def numpy_fft(array):
        return np.fft.fft2(array)

    def scipy_fft(array):
        return fft.fft2(array, workers=workers)

    # Check correctness and warm up both functions outside the timing loop.
    numpy_result = numpy_fft(data)
    scipy_result = scipy_fft(data)
    tolerance = 1e-5 if data.dtype == np.float32 else 1e-12
    input_norm = np.linalg.norm(data)
    np.testing.assert_allclose(
        numpy_result,
        scipy_result,
        rtol=tolerance,
        atol=tolerance * input_norm,
    )
    output_types = str(numpy_result.dtype), str(scipy_result.dtype)
    del numpy_result, scipy_result

    transforms = (numpy_fft, scipy_fft)
    samples = ([], [])
    for repeat in range(repeats):
        # Alternate which implementation goes first in each round.
        order = (0, 1) if repeat % 2 == 0 else (1, 0)
        for index in order:
            samples[index].append(time_calls(transforms[index], data, iterations))
    return tuple(median(times) * 1_000 for times in samples), output_types


@pytest.fixture(scope="module")
def scipy_workers():
    value = os.environ.get("SCIPY_WORKERS", "1")
    try:
        workers = int(value)
    except ValueError:
        pytest.fail("SCIPY_WORKERS must be a positive integer", pytrace=False)
    if workers < 1:
        pytest.fail("SCIPY_WORKERS must be a positive integer", pytrace=False)
    return workers


@pytest.fixture(scope="module", autouse=True)
def print_benchmark_header(scipy_workers):
    print(
        f"\nPython {platform.python_version()} | NumPy {np.__version__} | "
        f"SciPy {scipy.__version__} | {platform.system()} {platform.machine()}"
    )
    print(
        f"SciPy workers: {scipy_workers} | Median ms/call over "
        f"{REPEATS} rounds of {ITERATIONS} calls"
    )


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize(
    "shape",
    [(256, 256), (512, 1024), (1024, 1024), (1000, 1000)],
    ids=lambda shape: f"{shape[0]}x{shape[1]}",
)
def test_fft2_benchmark(shape, dtype, scipy_workers):
    data = np.random.default_rng(0).standard_normal(shape, dtype=dtype)
    (numpy_ms, scipy_ms), (numpy_dtype, scipy_dtype) = benchmark(
        data, scipy_workers, REPEATS, ITERATIONS
    )
    rows, cols = shape
    print(
        f"\n{rows}x{cols} {dtype}: "
        f"NumPy {numpy_ms:.3f} ms ({numpy_dtype}), "
        f"SciPy {scipy_ms:.3f} ms ({scipy_dtype}), "
        f"NumPy/SciPy {numpy_ms / scipy_ms:.2f}x"
    )

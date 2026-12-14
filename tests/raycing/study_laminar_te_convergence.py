"""Sweep laminar groove depth at fixed Fourier truncation.

Run from the repository root with
    python -m tests.raycing.study_laminar_te_convergence --backend both

The CSV on stdout records power by order, total reflected power, and
differences from the tightest RK tolerance at each depth. Timings and
the OpenCL device go to stderr. Set PYOPENCL_CTX to select a local device.
"""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from xrt.backends.raycing.materials import boots_laminar_te


ENERGY_EV = 100.0
PERIOD_UM = 0.2
VALLEY_WIDTH_UM = 0.08
DIRECTION_XY = (0.8, -0.6)
REFRACTIVE_INDEX = 0.97 + 0.005j


def numpy_solver(truncation):
    """Prepare the constant operator for the direct TE RK45 calculation."""
    orders = np.arange(-truncation, truncation + 1)
    size = orders.size
    k = 2 * np.pi / (boots_laminar_te._HC_EV_UM / ENERGY_EV)
    alpha = k * DIRECTION_XY[0] + (2 * np.pi / PERIOD_UM) * orders
    substrate_k_squared = (k * REFRACTIVE_INDEX)**2
    beta_vacuum = np.sqrt((k*k - alpha**2).astype(complex))
    beta_vacuum[truncation] = -k * DIRECTION_XY[1]
    beta_substrate = np.sqrt(substrate_k_squared - alpha**2)
    beta_substrate[beta_substrate.imag < 0] *= -1

    valley = VALLEY_WIDTH_UM / PERIOD_UM
    ridge_width = 1 - valley
    ridge_center = (1 + valley) / 2
    differences = orders[:, None] - orders
    ridge = ridge_width * np.sinc(ridge_width * differences)
    phase = np.exp(-2j * np.pi * ridge_center * differences)
    matrix = np.diag(alpha**2 - k*k) - (substrate_k_squared - k*k) * ridge * phase

    # Rows are field components [u, u']; columns are substrate trials.
    initial = np.vstack((np.eye(size), np.diag(-1j * beta_substrate)))
    incident = (orders == 0).astype(complex)
    i_beta = 1j * beta_vacuum
    propagating = beta_vacuum.real > 0
    beta_incident = beta_vacuum[truncation].real
    outgoing = beta_vacuum[propagating].real
    flux_scale = np.sqrt(outgoing / beta_incident)

    def solve(depth_um, tolerance):
        state = initial
        height, step = 0.0, depth_um
        with np.errstate(over="ignore", invalid="ignore"):
            while height < depth_um:
                step = min(step, depth_um - height)
                next_height = min(height + step, depth_um)
                if next_height == height:
                    raise ArithmeticError("RK45 step became too small to advance")

                slopes = []
                for weights in boots_laminar_te._STAGE_WEIGHTS:
                    weighted_slope = np.zeros_like(state)
                    for weight, slope in zip(weights, slopes):
                        weighted_slope += weight * slope
                    trial = state + step * weighted_slope
                    slopes.append(np.vstack((trial[size:], matrix @ trial[:size])))

                weighted_slope = np.zeros_like(state)
                for weight, slope in zip(boots_laminar_te._FOURTH_ORDER, slopes):
                    weighted_slope += weight * slope
                fourth = state + step * weighted_slope
                scale = tolerance * (1 + np.maximum(np.abs(state), np.abs(trial)))
                error = float(np.max(np.abs(trial - fourth) / scale))
                if not np.isfinite(error):
                    error = np.inf
                if error <= 1:
                    state, height = trial, next_height
                factor = 5 if error == 0 else np.clip(0.9 * error**(-0.2), 0.2, 5)
                step *= float(factor)

            field, derivative = state[:size], state[size:]
            matching = i_beta[:, None] * field - derivative
            downward = np.linalg.solve(matching, 2 * i_beta * incident)
            reflected = field @ downward - incident
            amplitudes = np.zeros(size, dtype=complex)
            phase = np.exp(-1j * (outgoing + beta_incident) * depth_um)
            amplitudes[propagating] = reflected[propagating] * phase * flux_scale
            return amplitudes

    return solve


def opencl_solver(truncation):
    """Build the existing FP64 kernel. Depth is shared within each launch."""
    import pyopencl as cl

    context = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(context)
    print(f"OpenCL device: {queue.device.name}", file=sys.stderr)
    source_path = Path(boots_laminar_te.__file__).with_name("boots_laminar_te_rays.cl")
    program = cl.Program(context, source_path.read_text(encoding="utf-8")).build(
        options=["-I", str(source_path.parent), f"-DFOURIER_TRUNCATION={truncation}"])
    kernel = program.boots_laminar_te_rays
    flags = cl.mem_flags
    inputs = [cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=array)
              for array in (np.array([ENERGY_EV]), np.array([DIRECTION_XY]),
                            np.array([REFRACTIVE_INDEX]))]
    amplitudes = np.empty(2 * truncation + 1, dtype=np.complex128)
    status = np.empty(1, dtype=np.int32)
    output = cl.Buffer(context, flags.WRITE_ONLY, amplitudes.nbytes)
    status_buffer = cl.Buffer(context, flags.WRITE_ONLY, status.nbytes)

    def solve(depth_um, tolerance):
        kernel(queue, (1,), None, *inputs, np.int32(1), np.float64(PERIOD_UM),
               np.int32(truncation), np.float64(depth_um), np.float64(VALLEY_WIDTH_UM),
               np.float64(tolerance), output, status_buffer)
        cl.enqueue_copy(queue, status, status_buffer)
        if status[0]:
            raise ArithmeticError(f"OpenCL solver status {status[0]}")
        cl.enqueue_copy(queue, amplitudes, output)
        return amplitudes

    return solve


def measure(solve, depth_nm, tolerance, size):
    start = perf_counter()
    try:
        amplitudes = solve(depth_nm * 1e-3, tolerance)
        with np.errstate(over="ignore", invalid="ignore"):
            reflectivity = np.abs(amplitudes)**2
        if not np.all(np.isfinite(reflectivity)):
            raise ArithmeticError("nonfinite reflectivity")
        return reflectivity, perf_counter() - start, "ok"
    except (ArithmeticError, np.linalg.LinAlgError) as error:
        return np.full(size, np.nan), perf_counter() - start, str(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("numpy", "opencl", "both"), default="numpy")
    parser.add_argument("--truncation", type=int, default=15)
    parser.add_argument("--depth-min-nm", type=float, default=2)
    parser.add_argument("--depth-max-nm", type=float, default=50)
    parser.add_argument("--points", type=int, default=9)
    parser.add_argument("--tolerances", type=float, nargs="+", default=[1e-5, 1e-7, 1e-9])
    args = parser.parse_args()
    if args.truncation < 0 or args.points < 1:
        parser.error("Truncation must be nonnegative and points must be positive")
    if not 0 < args.depth_min_nm <= args.depth_max_nm < np.inf:
        parser.error("Use finite, positive, increasing depth bounds")
    tolerances = sorted(set(args.tolerances), reverse=True)
    if any(not 0 < tolerance < np.inf for tolerance in tolerances):
        parser.error("Tolerances must be positive and finite")

    print(f"Laminar TE, N={args.truncation}, E={ENERGY_EV:g} eV, "
          f"direction={DIRECTION_XY}, refractive index={REFRACTIVE_INDEX}, "
          f"period={PERIOD_UM:g} um, valley width={VALLEY_WIDTH_UM:g} um", file=sys.stderr)
    solvers = {}
    if args.backend in ("numpy", "both"):
        solvers["numpy"] = numpy_solver(args.truncation)
    if args.backend in ("opencl", "both"):
        solvers["opencl"] = opencl_solver(args.truncation)

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["depth_nm", "rk_tolerance", "backend", "status", "seconds",
                     "R_total", "max_order_delta_vs_tightest", "max_order_delta_vs_numpy",
                     *(f"R_{order}" for order in range(-args.truncation, args.truncation + 1))])
    tightest = tolerances[-1]
    size = 2 * args.truncation + 1
    totals = dict.fromkeys(solvers, 0.0)
    for depth_nm in np.linspace(args.depth_min_nm, args.depth_max_nm, args.points):
        measurements = {
            (backend, tolerance): measure(solve, depth_nm, tolerance, size)
            for backend, solve in solvers.items() for tolerance in tolerances
        }
        for tolerance in tolerances:
            for backend in solvers:
                power, seconds, status = measurements[backend, tolerance]
                reference = measurements[backend, tightest][0]
                tolerance_delta = np.max(np.abs(power - reference))
                backend_delta = ""
                if backend == "opencl" and "numpy" in solvers:
                    backend_delta = np.max(np.abs(power - measurements["numpy", tolerance][0]))
                writer.writerow([depth_nm, tolerance, backend, status, seconds,
                                 power.sum(), tolerance_delta, backend_delta, *power])
                totals[backend] += seconds
        sys.stdout.flush()

    for backend, seconds in totals.items():
        print(f"{backend}: {seconds:.3f} s for the sweep after setup", file=sys.stderr)


if __name__ == "__main__":
    main()

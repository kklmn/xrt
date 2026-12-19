"""Time both Laue polarizations with and without endpoint derivatives.

    python tests/speed/5_bentLaue_speed.py --backend numpy
    python tests/speed/5_bentLaue_speed.py --backend float32 --target auto
    python tests/speed/5_bentLaue_speed.py --backend float64 --repeat 10

Timings include the material calculation and OpenCL transfers. The scans
use fixed local geometry and exclude ray tracing and kernel compilation.
"""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from xrt.backends.raycing import materials as rm, myopencl as mcl  # noqa: E402
from xrt.backends.raycing.materials import crystals  # noqa: E402


def scan(name, rays):
    if name == 'sagittal':
        # Si(111) settings from 03_LaueMono/04_sagittal_bending.py.
        crystal = rm.CrystalSi(t=0.5, geom='Laue reflected')
        energy = np.linspace(29975., 30025., rays)
        theta = np.full(rays, crystal.get_Bragg_angle(30000.))
        alpha = np.radians(-35.)
        rm_mm, rs_mm = -25000., 500.
    else:
        crystal = crystals.Si(hkl=(1, 1, 1), t=5., geom='Laue reflected')
        energy = np.full(rays, 50000.)
        theta = crystal.get_Bragg_angle(50000.) + np.linspace(-80., 1020., rays)*1e-6
        alpha = np.radians(44.)
        rm_mm, rs_mm = 10000., np.inf
    args = (energy, -np.cos(theta+alpha), -np.cos(theta-alpha), -np.sin(theta))
    kw = dict(alphaAsym=alpha, Ry=rm_mm, Rx=rs_mm, inPlaneRotation=0.)
    return crystal, args, kw


def benchmark(name, rays, repeat, ucl):
    crystal, args, kw = scan(name, rays)
    if ucl is None:
        solve = crystal.get_amplitude_pytte_numpy
    else:
        solve = crystal.get_amplitude_pytte_opencl
        kw['ucl'] = ucl

    # Warm both kernels and check that asking for dA/dq preserves A.
    plain = solve(*args, **kw)
    full = solve(*args, **kw, returnDerivative=True)
    if not np.isfinite(full).all():
        raise FloatingPointError('Nonfinite Laue result')
    tol = 2e-4 if ucl is not None and ucl.cl_precisionF == np.float32 else 1e-9
    np.testing.assert_allclose(full[:2], plain, atol=tol, rtol=0)
    timings = np.empty((repeat, 2))
    for i in range(repeat):
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            start = perf_counter()
            solve(*args, **kw, returnDerivative=bool(j))
            timings[i, j] = perf_counter() - start
    base, derivative = np.median(timings, axis=0)
    print(f'{name:10s}  {base*1e3:8.2f} ms  {derivative*1e3:8.2f} ms'
          f'  {derivative/base-1:+6.1%}  {rays/derivative:,.0f} rays/s')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rays', type=int, default=100000)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--backend', choices=('numpy', 'float32', 'float64'),
                        default='numpy')
    parser.add_argument('--target', default='auto')
    args = parser.parse_args()
    if min(args.rays, args.repeat) < 1:
        parser.error('Both --rays and --repeat must be positive')
    ucl = None
    if args.backend != 'numpy':
        ucl = mcl.XRT_CL('materials.cl', targetOpenCL=args.target,
                         precisionOpenCL=args.backend)
    print(f'{args.backend}, {args.rays:,} rays, median of {args.repeat} runs')
    print('scan            s,p       s,p + d/dq   overhead   with derivative')
    for name in ('sagittal', 'thick'):
        benchmark(name, args.rays, args.repeat, ucl)


if __name__ == '__main__':
    main()

"""Time an energy scan of laminar or blazed grating efficiencies.

Run either geometry from the repository checkout.

    python tests/speed/4_gratingEfficiency_speed.py laminar
    python tests/speed/4_gratingEfficiency_speed.py blazed
    python tests/speed/4_gratingEfficiency_speed.py blazed --reduced-solver auto
    python tests/speed/4_gratingEfficiency_speed.py laminar --reduced-solver auto --depth-nm inf
    python tests/speed/4_gratingEfficiency_speed.py laminar --reduced-solver auto --substrate Si --coating Au --coating-nm 20
    python tests/speed/4_gratingEfficiency_speed.py laminar --rk45
    python tests/speed/4_gratingEfficiency_speed.py laminar --rk45 --numpy --depth-nm 85
    python tests/speed/4_gratingEfficiency_speed.py laminar --reduced-solver 4+4
    python tests/speed/4_gratingEfficiency_speed.py laminar --reduced-solver 4+4+4 --polarization s
    python tests/speed/4_gratingEfficiency_speed.py laminar --reduced-solver 4+4+4 --numpy
    python tests/speed/4_gratingEfficiency_speed.py --reduced-solver 8+4+4 --max-order 7
    python tests/speed/4_gratingEfficiency_speed.py --reduced-solver 16+4+4 --max-order 15
    python tests/speed/4_gratingEfficiency_speed.py --reduced-solver auto --max-order 5 --truncation 25 --repeat 5

Set targetOpenCL below to choose NumPy, a local OpenCL device or a ZMQ
endpoint in host:port form. Pass --numpy to force the CPU for one run.
Timing covers one get_amplitude call for all requested orders and polarizations.
Set substrateElement and optional coatingElement to elemental symbols
to use their tabulated densities. Set coatingThicknessNm in nm.

Set reducedSolver to None or pass --rk45 to use the full solver.
The Reduced Fourier Basis (RFB) method supports finite and infinite laminar
depths and uses the C-method for blazed gratings. Use --depth-nm inf for
infinite depth. With 'auto', the Bethe predictor selects the RFB rank for
each ray and order. RK45 and '4+4' default to s polarization in this benchmark.
The other RFB configurations default to both polarizations.
The script then plots the diffraction efficiencies versus photon energy.
"""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from xrt.backends.raycing import materials as rm  # noqa: E402
from xrt.backends.raycing.materials import elemental  # noqa: E402
from xrt.backends.raycing.materials.grating_reduced import (  # noqa: E402
    REDUCED_SOLVERS, select_reduced_solver)


targetOpenCL = (0, 0)  # None for NumPy, or select an exact device name or (platform, device).
precisionOpenCL = 'float32'
reducedSolver = None  # None, 'auto', '4+4', '4+4+4', '8+4+4' or '16+4+4'.
gratingGeometry = 'laminar'
truncation = None  # Use the material default of 25 for RFB and 15 otherwise.
integrationTolerance = 1e-5
polarization = None  # Override with ('s',), ('p',) or ('s', 'p').
substrateElement = 'Au'
coatingElement = None
coatingThicknessNm = 0.
lineDensity = 800.  # lines/mm
grazingAngle = 2.  # degrees
orders = (0, -1, -2, -3, -4, -5, -6 , -7)
energies = np.linspace(100., 1000., 100_000)
geometries = {
    'laminar': dict(depth=85e-6, aspect=0.6),  # 85 nm depth, as in calc_grating.py
    'blazed': dict(blaze=np.deg2rad(1.5), antiblaze=np.deg2rad(6.)),
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('geometry', choices=geometries, nargs='?', default=gratingGeometry)
    parser.add_argument('--numpy', action='store_true', help='Run on the CPU.')
    solver = parser.add_mutually_exclusive_group()
    solver.add_argument('--rk45', action='store_true',
                        help='Use RK45 for the full Fourier system.')
    solver.add_argument('--reduced-solver', choices=REDUCED_SOLVERS,
                        help='Use RFB for laminar or blazed gratings.')
    parser.add_argument('--max-order', type=int,
                        help='Scan from order 0 to the negative of this magnitude.')
    parser.add_argument('--truncation', type=int, default=truncation)
    parser.add_argument('--repeat', type=int, default=1,
                        help='For multiple runs, warm up once and report the median.')
    parser.add_argument('--polarization', choices=('s', 'p', 'sp'),
                        help='Time s, p or both polarizations.')
    parser.add_argument('--depth-nm', type=float,
                        help='Laminar depth in nm, or inf for a semi-infinite grating.')
    parser.add_argument('--substrate', default=substrateElement, help='Substrate element.')
    parser.add_argument('--coating', default=coatingElement, help='Coating element.')
    parser.add_argument('--coating-nm', type=float, default=coatingThicknessNm,
                        help='Vertical thickness of the coating in nm.')
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    geometry = geometries[args.geometry].copy()
    if args.depth_nm is not None:
        if args.geometry != 'laminar':
            parser.error('--depth-nm requires a laminar grating')
        if not args.depth_nm >= 0:
            parser.error('--depth-nm must be nonnegative')
        geometry['depth'] = args.depth_nm*1e-6
    args.reduced_solver = None if args.rk45 else (args.reduced_solver or reducedSolver)
    if (not args.reduced_solver and args.geometry == 'laminar'
            and not 0 < geometry['depth'] < np.inf):
        parser.error('RK45 requires positive finite depth')

    pols = tuple(args.polarization) if args.polarization else polarization
    if pols is None:
        pols = ('s',) if args.reduced_solver in (None, '4+4') else ('s', 'p')
    if args.reduced_solver == '4+4' and pols != ('s',):
        parser.error('4+4 supports only s polarization')
    for symbol in (args.substrate, args.coating):
        if symbol is not None and symbol not in elemental.__all__:
            parser.error(f'{symbol!r} has no predefined elemental material')
    if not np.isfinite(args.coating_nm) or args.coating_nm < 0:
        parser.error('--coating-nm must be nonnegative and finite')
    if args.coating_nm and not args.coating:
        parser.error('Set --coating when using a positive coating thickness')
    substrate = getattr(elemental, args.substrate)()
    coating = getattr(elemental, args.coating)() if args.coating else None
    composition = args.substrate
    if args.coating_nm:
        composition = f'{args.coating_nm:g} nm {args.coating} on {composition}'

    material = rm.Grating(substrate=substrate, coating=coating, cThickness=10*args.coating_nm,
                          truncation=args.truncation,
                          integrationTolerance=integrationTolerance,
                          reducedSolver=args.reduced_solver)
    if args.max_order is not None and not 0 <= args.max_order <= material.truncation:
        parser.error('--max-order must be between zero and the Fourier truncation')
    scanOrders = orders if args.max_order is None else tuple(range(0, -args.max_order-1, -1))
    if args.reduced_solver:
        try:
            selected = select_reduced_solver(args.reduced_solver, scanOrders, material.truncation)
        except ValueError as error:
            parser.error(str(error))

    ucl = None
    backend = 'NumPy'
    if not args.numpy and targetOpenCL not in (None, 'None'):
        from xrt.backends.raycing import myopencl as mcl

        if (isinstance(targetOpenCL, str) and ':' not in targetOpenCL
                and targetOpenCL not in mcl.ALL_CL_DEVICES):
            raise ValueError(f'Unknown OpenCL device {targetOpenCL!r}. '
                             f'Available devices {list(mcl.ALL_CL_DEVICES)}.')
        ucl = mcl.XRT_CL('materials.cl', targetOpenCL=targetOpenCL,
                         precisionOpenCL=precisionOpenCL)
        if ucl.useZMQ:
            backend = f'OpenCL {np.dtype(ucl.cl_precisionF).name} via ZMQ at {ucl.ZMQendpoint}'
        elif ucl.cl_queue:
            devices = ', '.join(queue.device.name for queue in ucl.cl_queue)
            backend = f'OpenCL {np.dtype(ucl.cl_precisionF).name} on {devices}'
        else:
            raise RuntimeError(ucl.lastOpenCLError or
                               f'Could not initialize OpenCL on {targetOpenCL!r}')

    if args.reduced_solver:
        choice = 'per-ray Bethe' if selected == 'auto' else selected
        backend += f' (RFB {choice})'
    else:
        backend += ' (RK45)'
    print(f'{args.geometry.capitalize()} {composition} grating, {lineDensity:g} lines/mm, '
          f'{grazingAngle:g} degrees grazing, Fourier truncation {material.truncation}')
    if args.geometry == 'laminar':
        print(f"Groove depth {geometry['depth']*1e6:g} nm, land fraction {geometry['aspect']:g}")
    print(f'{energies.size} points from {energies[0]:g} to {energies[-1]:g} eV, '
          f'orders {scanOrders}, polarization {pols}, {backend}', flush=True)

    timings = []
    for run in range(-1 if args.repeat > 1 else 0, args.repeat):
        start = perf_counter()
        amplitudes = material.get_amplitude(
            energies, np.sin(np.deg2rad(grazingAngle)), rho=lineDensity,
            order=scanOrders, ucl=ucl, polarization=pols, **geometry)
        if run >= 0:
            timings.append(perf_counter()-start)
        if not np.all(np.isfinite(amplitudes)):
            raise RuntimeError('The grating scan returned nonfinite amplitudes')
    label = f'Median of {args.repeat} runs' if args.repeat > 1 else 'Grating calculation'
    print(f'{label} took {np.median(timings):.4f} s', flush=True)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(pols), 1, sharex=True, sharey=True, squeeze=False,
        figsize=(8, 3*len(pols)), constrained_layout=True)
    axes = axes[:, 0]
    fig.suptitle(f'{args.geometry.capitalize()} {composition} grating '
                 f'at {grazingAngle:g}° grazing')
    for ax, pol, scan in zip(axes, pols, amplitudes):
        if len(scanOrders) > 10:
            ax.set_prop_cycle(color=plt.get_cmap('tab20').colors)
        for order, amplitude in zip(scanOrders, scan):
            ax.semilogy(energies, np.abs(amplitude)**2, label=f'Order {order}')
        ax.set_title(f'{pol} polarization')
        ax.set_ylabel('Diffraction efficiency')
        ax.grid(alpha=0.25)
    axes[0].legend(ncol=min(4, len(scanOrders)))
    axes[-1].set_xlabel('Photon energy (eV)')
    plt.show()


if __name__ == '__main__':
    main()

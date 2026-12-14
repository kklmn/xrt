"""Time an energy scan of laminar or blazed grating efficiencies.

Run either geometry from the repository checkout.

    python tests/speed/4_gratingEfficiency_speed.py laminar
    python tests/speed/4_gratingEfficiency_speed.py blazed

Set targetOpenCL below to choose NumPy, a local OpenCL device or a ZMQ
endpoint in host:port form. Timing covers one
get_amplitude call for the selected polarizations and all requested orders.
Set numpySolver below to select the CPU solver. Use --numpy-solver to
override that setting for one run.
Set substrateElement to an elemental symbol to use its tabulated density.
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


#targetOpenCL = None
targetOpenCL = (0, 0)  # None for NumPy, or select an exact device name or (platform, device).
precisionOpenCL = 'float32'
numpySolver = 'solve_ivp'  # SciPy RK45, or 'expm' for laminar gratings.
#numpySolver = 'expm'
truncation = 15
integrationTolerance = 1e-5
#polarization = ('s', 'p')  # Choose ('s',) or ('p',) to time one polarization.
polarization = ('s',)
substrateElement = 'Ni'
lineDensity = 800.  # lines/mm
grazingAngle = 2.  # degrees
orders = (0, -1, -2, -3)
geometries = {
    'laminar': dict(depth=85e-6, aspect=0.6),  # 85 nm depth, as in calc_grating.py
    'blazed': dict(blaze=np.deg2rad(1.5), antiblaze=np.deg2rad(6.)),
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('geometry', choices=geometries, nargs='?', default='laminar')
    parser.add_argument('--numpy-solver', choices=('solve_ivp', 'expm'), default=numpySolver,
                        help='CPU solver (default: %(default)s). expm requires a laminar grating.')
    args = parser.parse_args()
    if substrateElement not in elemental.__all__:
        parser.error(f'{substrateElement!r} has no predefined elemental material')
    substrate = getattr(elemental, substrateElement)()

    ucl = None
    backend = f'NumPy ({args.numpy_solver})'
    if targetOpenCL not in (None, 'None'):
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

    energies = np.linspace(100., 1000., 9001)
    geometry = geometries[args.geometry]
    material = rm.Grating(substrate=substrate,
                          truncation=truncation,
                          integrationTolerance=integrationTolerance,
                          numpySolver=args.numpy_solver)
    print(f'{args.geometry.capitalize()} {substrateElement} grating, {lineDensity:g} lines/mm, '
          f'{grazingAngle:g} degrees grazing, Fourier truncation {truncation}')
    print(f'{energies.size} points from {energies[0]:g} to {energies[-1]:g} eV, '
          f'orders {orders}, polarization {polarization}, {backend}', flush=True)

    start = perf_counter()
    amplitudes = material.get_amplitude(
        energies, np.sin(np.deg2rad(grazingAngle)), rho=lineDensity,
        order=orders, ucl=ucl, polarization=polarization, **geometry)
    elapsed = perf_counter() - start
    if not np.all(np.isfinite(amplitudes)):
        raise RuntimeError('The grating scan returned nonfinite amplitudes')
    print(f'Grating calculation took {elapsed:.3f} s', flush=True)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(polarization), 1, sharex=True, sharey=True, squeeze=False,
        figsize=(8, 3*len(polarization)), constrained_layout=True)
    axes = axes[:, 0]
    fig.suptitle(f'{args.geometry.capitalize()} {substrateElement} grating '
                 f'at {grazingAngle:g}° grazing')
    for ax, pol, scan in zip(axes, polarization, amplitudes):
        for order, amplitude in zip(orders, scan):
            ax.semilogy(energies, np.abs(amplitude)**2, label=f'Order {order}')
        ax.set_title(f'{pol} polarization')
        ax.set_ylabel('Diffraction efficiency')
        ax.grid(alpha=0.25)
    axes[0].legend(ncol=len(orders))
    axes[-1].set_xlabel('Photon energy (eV)')
    plt.show()


if __name__ == '__main__':
    main()

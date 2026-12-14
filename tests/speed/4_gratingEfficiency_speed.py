"""Time an energy scan of laminar or blazed grating efficiencies.

Run either geometry from the repository checkout.

    python tests/speed/4_gratingEfficiency_speed.py laminar
    python tests/speed/4_gratingEfficiency_speed.py blazed

Set targetOpenCL below to choose the backend. Timing covers one
get_amplitude call for both polarizations and all requested orders.
The script then plots the diffraction efficiencies versus photon energy.
"""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from xrt.backends.raycing import materials as rm  # noqa: E402


targetOpenCL = (0, 0) #None  # NumPy, or select an exact device name or (platform, device).
precisionOpenCL = 'float32'
truncation = 15
integrationTolerance = 1e-5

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
    args = parser.parse_args()

    ucl = None
    backend = 'NumPy'
    if targetOpenCL not in (None, 'None'):
        from xrt.backends.raycing import myopencl as mcl

        if isinstance(targetOpenCL, str) and targetOpenCL not in mcl.ALL_CL_DEVICES:
            raise ValueError(f'Unknown OpenCL device {targetOpenCL!r}. '
                             f'Available devices {list(mcl.ALL_CL_DEVICES)}.')
        ucl = mcl.XRT_CL('materials.cl', targetOpenCL=targetOpenCL,
                         precisionOpenCL=precisionOpenCL)
        if not getattr(ucl, 'cl_queue', ()):
            raise RuntimeError(f'Could not initialize OpenCL on {targetOpenCL!r}')
        devices = ', '.join(queue.device.name for queue in ucl.cl_queue)
        backend = f'OpenCL {np.dtype(ucl.cl_precisionF).name} on {devices}'

    energies = np.linspace(100., 1000., 901)
    geometry = geometries[args.geometry]
    material = rm.Grating(substrate=rm.Material('Au', rho=19.3),
                          truncation=truncation,
                          integrationTolerance=integrationTolerance)
    print(f'{args.geometry.capitalize()} Au grating, {lineDensity:g} lines/mm, '
          f'{grazingAngle:g} degrees grazing, Fourier truncation {truncation}')
    print(f'{energies.size} points from {energies[0]:g} to {energies[-1]:g} eV, '
          f'orders {orders}, {backend}', flush=True)

    start = perf_counter()
    amplitudes = material.get_amplitude(
        energies, np.sin(np.deg2rad(grazingAngle)), rho=lineDensity,
        order=orders, ucl=ucl, **geometry)
    elapsed = perf_counter() - start
    if not np.all(np.isfinite(amplitudes)):
        raise RuntimeError('The grating scan returned nonfinite amplitudes')
    print(f'Grating calculation took {elapsed:.3f} s', flush=True)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2, 1, sharex=True, sharey=True, figsize=(8, 6), constrained_layout=True)
    fig.suptitle(f'{args.geometry.capitalize()} Au grating at {grazingAngle:g}° grazing')
    for ax, polarization, scan in zip(axes, ('s', 'p'), amplitudes):
        for order, amplitude in zip(orders, scan):
            ax.plot(energies, np.abs(amplitude)**2, label=f'Order {order}')
        ax.set_title(f'{polarization} polarization')
        ax.set_ylabel('Diffraction efficiency')
        ax.grid(alpha=0.25)
    axes[0].legend(ncol=len(orders))
    axes[-1].set_xlabel('Photon energy (eV)')
    plt.show()


if __name__ == '__main__':
    main()

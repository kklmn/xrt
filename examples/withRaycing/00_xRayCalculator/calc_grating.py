# -*- coding: utf-8 -*-
"""Plot s- and p-polarized diffraction efficiencies from a grating."""

import matplotlib.pyplot as plt
import numpy as np
import os, sys; sys.path.append(os.path.join('..', '..', '..'))  # analysis:ignore
import xrt.backends.raycing.materials as rm
import xrt.backends.raycing.oes as roe


targetOpenCL = 'auto'  # Use (platform, device) or an exact device name to select one.
precisionOpenCL = 'float32'


def main():
    from xrt.backends.raycing import myopencl as mcl

    matCL = None
    if targetOpenCL is not None and mcl.isOpenCL:
        if isinstance(targetOpenCL, str) and targetOpenCL != 'auto' and \
                targetOpenCL not in mcl.ALL_CL_DEVICES:
            devices = ', '.join(mcl.ALL_CL_DEVICES)
            raise ValueError(
                f'Unknown OpenCL target {targetOpenCL!r}. Available: {devices}')
        matCL = mcl.XRT_CL('materials.cl', targetOpenCL=targetOpenCL,
                           precisionOpenCL=precisionOpenCL)

    if getattr(matCL, 'cl_queue', ()):
        devices = ', '.join(queue.device.name for queue in matCL.cl_queue)
        print(f'Grating solver: OpenCL {np.dtype(matCL.cl_precisionF).name} on {devices}',
              flush=True)
    elif targetOpenCL is None or targetOpenCL == 'auto':
        matCL = None
        print('Grating solver: NumPy', flush=True)
    else:
        raise RuntimeError(f'Could not select a local OpenCL device for {targetOpenCL!r}')

    gold = rm.Material('Au', rho=19.3, kind='mirror')
    grating = rm.Grating(substrate=gold)
    laminar = roe.LaminarGrating(
        rho=625, aspect=0.5, depth=85e-6,
        material=grating, propagationMode='rays')
    blazed = roe.BlazedGrating(
        rho=625, blaze=np.deg2rad(3.2), antiblaze=np.deg2rad(30),
        material=grating, propagationMode='rays')

    E = np.linspace(100, 300, 41)
    theta = np.deg2rad(2)  # Grazing angle to the macroscopic surface
    orders = [0, -1, -2, -3]
    fig, axes = plt.subplots(2, 1, sharex=True, constrained_layout=True)
    for ax, oe, label in zip(axes, (laminar, blazed), ('Laminar', 'Blazed')):
        rs, rp = grating.get_amplitude(
            E, np.sin(theta), rho=oe.rho, order=orders, ucl=matCL,
            **oe.get_grating_geometry())
        for i, order in enumerate(orders):
            s, = ax.plot(E, abs(rs[i])**2, label=f'{order} s')
            ax.plot(E, abs(rp[i])**2, '--', color=s.get_color(),
                    label=f'{order} p')
        ax.set_title(f'{label} Au grating at {np.rad2deg(theta):g}° grazing')
        ax.set_ylabel('Reflected power fraction')
        ax.legend(ncol=4)
    axes[-1].set_xlabel('Photon energy (eV)')
    plt.show()


if __name__ == '__main__':
    main()

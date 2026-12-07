# -*- coding: utf-8 -*-
"""Compare Grating.get_amplitude with the REFLEC tables used by waveGrating.

The tables contain energy in eV and absolute diffraction efficiency. The
comparison uses the horizontal (s) polarization of the waveGrating example.
The p-polarized curves are shown for reference.
"""

from pathlib import Path
import sys
 
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import xrt.backends.raycing.materials as rm


# Choose which gratings to compare.
#gratings = ('LEG', 'IMP', 'MEG')
gratings = ('LEG',)
truncation = 15
targetOpenCL = None  # Set to (platform, device) or an exact device name.
precisionOpenCL = 'auto'
output = None  # Set to a filename to save the plot.


# Groove and incidence parameters from waveGrating.py.
LEG = dict(name='LEG', material='Au', massDensity=19.3, rho=600.,
           pitch=4., blaze=1.85, antiblaze=90.,
           tables={1: 'LEG_1st_1p85.dat', 2: 'LEG_2nd_1p85.dat'})
IMP = dict(name='IMP', material='Ni', massDensity=8.902, rho=900.,
           pitch=3., blaze=1.11, antiblaze=90.,
           tables={1: 'IMP_1st_1p11.dat', 2: 'IMP_2nd_1p11.dat'})
MEG = dict(name='MEG', material='Ni', massDensity=8.902, rho=1200.,
           pitch=2., blaze=1.48, antiblaze=90.,
           tables={1: 'MEG_1st_1p48.dat', 2: 'MEG_2nd_1p48.dat'})
IMP_SHALLOW_BACK = dict(IMP, antiblaze=3., tables={1: 'apex175p9.dat'})
CASES = (LEG, IMP, MEG, IMP_SHALLOW_BACK)


def main():
    cases = [case for case in CASES if case['name'] in gratings]
    if not cases:
        raise ValueError('Select a grating from LEG, IMP and MEG')
    if truncation < 2:
        raise ValueError('truncation must be at least 2 for the saved orders')
    ucl = None
    if targetOpenCL is None:
        print('Grating solver: NumPy', flush=True)
    else:
        from xrt.backends.raycing import myopencl as mcl
        if isinstance(targetOpenCL, str) and targetOpenCL not in mcl.ALL_CL_DEVICES:
            devices = ', '.join(mcl.ALL_CL_DEVICES)
            raise ValueError(
                f'Unknown OpenCL target {targetOpenCL!r}. Available: {devices}')
        ucl = mcl.XRT_CL('materials.cl', targetOpenCL=targetOpenCL,
                         precisionOpenCL=precisionOpenCL)
        if not getattr(ucl, 'cl_queue', ()):
            raise RuntimeError(f'Could not select a local OpenCL device for {targetOpenCL!r}')
        devices = ', '.join(queue.device.name for queue in ucl.cl_queue)
        print(f'Grating solver: OpenCL {np.dtype(ucl.cl_precisionF).name} on {devices}',
              flush=True)

    ncols = min(2, len(cases))
    nrows = (len(cases) + ncols - 1) // ncols
    fig, ax = plt.subplots(nrows, ncols, squeeze=False, constrained_layout=True,
                           figsize=(6.2*ncols, 4.0*nrows))
    for axis in ax.flat[len(cases):]:
        axis.set_visible(False)

    for axis, case in zip(ax.flat, cases):
        orders = list(case['tables'])
        tables = [np.loadtxt(HERE / case['tables'][order], unpack=True)
                  for order in orders]
        E = np.unique(np.concatenate([energy for energy, _ in tables]))
        substrate = rm.Material(case['material'], rho=case['massDensity'],
                                kind='mirror')
        grating = rm.Grating(substrate=substrate, truncation=truncation)
        pitch, blaze, antiblaze = np.deg2rad(
            [case['pitch'], case['blaze'], case['antiblaze']])
        print(f"{case['name']} {case['material']}, {case['rho']:g} lines/mm, "
              f"{case['pitch']:g}° pitch, {case['blaze']:g}° blaze, "
              f"{case['antiblaze']:g}° anti-blaze ({len(E)} energies)", flush=True)

        # waveGrating uses local_g = (0, -rho, 0) for its order labels.
        rs, rp = grating.get_amplitude(
            E, np.sin(pitch), rho=-case['rho'], order=orders,
            blaze=blaze, antiblaze=antiblaze, ucl=ucl)
        efficiencyS, efficiencyP = abs(rs)**2, abs(rp)**2

        for i, (order, (energy, saved)) in enumerate(zip(orders, tables)):
            line, = axis.plot(E, 100*efficiencyS[i], label=f'{order} s')
            color = line.get_color()
            axis.plot(E, 100*efficiencyP[i], '--', color=color, label=f'{order} p')
            axis.plot(energy, 100*saved, '.', color=color, markersize=3,
                      label=f'{order} REFLEC')

            error = 100*(efficiencyS[i, np.searchsorted(E, energy)] - saved)
            iMax = np.argmax(abs(error))
            rms = np.sqrt(np.mean(error**2))
            print(f'  Order {order}: RMS {rms:.3f} percentage points, '
                  f'max |difference| {abs(error[iMax]):.3f} at {energy[iMax]:g} eV',
                  flush=True)

        axis.set_title(f"{case['name']} {case['material']} at {case['pitch']:g}° pitch, "
                       f"{case['antiblaze']:g}° anti-blaze")
        axis.set_xlabel('Photon energy (eV)')
        axis.set_ylabel('Diffraction efficiency (%)')
        axis.set_ylim(bottom=0)
        axis.legend(ncol=len(orders))

    if output is None:
        plt.show()
    else:
        fig.savefig(output, dpi=160)


if __name__ == '__main__':
    main()

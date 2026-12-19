"""Sample bent Laue exit positions directly from the two dispersion branches.

    python -m tests.raycing.study_bent_laue_branches --target auto
    python -m tests.raycing.study_bent_laue_branches --energy 30000 \
        --thickness 0.5 --alpha 0 --offset 10 --sigma 1 --compare

The calculation is local to each ray. Only --compare uses the Fourier packet
reference from study_bent_laue_fan. The incident packet in that comparison
is a test beam, not a width parameter for the branch model.

Use the existing reduced amplitude for the total reflected flux. The
probabilities below describe where that flux goes in the resolved-ray
approximation. They cannot reproduce interference between overlapping spots.
"""
import argparse
from time import perf_counter

import numpy as np

from tests.raycing.study_bent_laue_fan import Patch
from xrt.backends.raycing.materials import crystals
from xrt.backends.raycing.materials.laue_volume import branch_populations


def ray_branches(patch, offsets, pi=False, *, exchange=True):
    """Offsets are measured from Bragg in urad in the local entrance frame."""
    pol = patch.pi_factor if pi else 1.
    d = patch.d0 + patch.d_per_urad*np.asarray(offsets)
    return branch_populations(d, patch.gradient, patch.B*pol, patch.H*pol,
                              patch.t, exchange=exchange)


def packet_rays(patch, offset, sigma, count, rng):
    """Draw the entrance phase space of the Gaussian used by Patch.packets."""
    spread = abs(patch.t*patch.d_per_urad)*sigma
    x = rng.normal(size=count)/(2*spread)
    angles = rng.normal(offset, sigma, size=count)
    # Account for the local shift of the rocking curve across the footprint.
    angles += patch.lateral*patch.width*x/patch.d_per_urad
    return x, angles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--energy', type=float, default=50000., help='eV')
    parser.add_argument('--thickness', type=float, default=5., help='mm')
    parser.add_argument('--alpha', type=float, default=44., help='degrees')
    parser.add_argument('--radius', type=float, default=10., help='m')
    parser.add_argument('--offset', type=float, default=470., help='urad')
    parser.add_argument('--sigma', type=float, default=2., help='rms urad')
    parser.add_argument('--rays', type=int, default=100000)
    parser.add_argument('--target', default='None', help='OpenCL target or None')
    parser.add_argument('--compare', action='store_true', help='check against FFT')
    parser.add_argument('--no-exchange', action='store_true')
    args = parser.parse_args()
    if args.sigma <= 0 or args.rays < 1:
        parser.error('Choose a positive rms width and ray count')
    crystal = crystals.Si(hkl=(1, 1, 1), t=args.thickness, geom='Laue reflected')
    patch = Patch.from_crystal(crystal, args.energy, np.deg2rad(args.alpha),
                               args.radius*1000)
    ucl = None
    if args.target != 'None':
        from xrt.backends.raycing import myopencl
        ucl = myopencl.XRT_CL('materials.cl', targetOpenCL=args.target,
                              precisionOpenCL='float64')
        patch.transfer(np.zeros(1), ucl)
    rng = np.random.default_rng(2026)
    x, angles = packet_rays(patch, args.offset, args.sigma, args.rays, rng)
    start = perf_counter()
    flux = abs(patch.transfer(patch.frequency(angles), ucl))**2
    print(f'{args.rays} rays, reduced reflectivity for both polarizations '
          f'in {perf_counter()-start:.3f} s')
    if args.compare:
        grid, reference = patch.packets([args.offset], args.sigma, ucl)
    for pol, weight in enumerate(flux):
        start = perf_counter()
        branches = ray_branches(patch, angles, pi=bool(pol),
                                exchange=not args.no_exchange)
        sample = x + branches.sample(rng)
        elapsed = perf_counter()-start
        print(f'{"pi" if pol else "sigma"} positions, probabilities and '
              f'sampling in {elapsed:.3f} s, R = {weight.mean():.6f}')
        # Integrate over all four possible outcomes for each incident ray.
        # Drawing just one can miss a weak satellite even at 100,000 rays.
        masses = branches.probability*weight
        positions = branches.position+x
        mean = np.average(positions, weights=masses)
        rms = np.sqrt(np.average((positions-mean)**2, weights=masses))
        print('  ++, --, +-, -+ fractions', masses.sum(axis=1)/masses.sum())
        print(f'  Sample mean {np.average(sample, weights=weight)*patch.width:.3f}'
              f' um, expected mean {mean*patch.width:.3f} um, '
              f'rms {rms*patch.width:.3f} um')
        if args.compare:
            y = reference[pol, 0]
            center = np.average(grid, weights=y)
            width = np.sqrt(np.average((grid-center)**2, weights=y))
            print(f'  FFT mean {center*patch.width:.3f} um, '
                  f'rms {width*patch.width:.3f} um, R = {y.sum():.6f}')
            # Compare at bin edges, including any simulated rays beyond
            # the FFT window. A centroid alone can hide interference fringes.
            edges = grid + (grid[1]-grid[0])/2
            bins = np.searchsorted(edges, positions.ravel())
            hist = np.bincount(bins, weights=masses.ravel(), minlength=grid.size+1)
            cdf = hist[:-1].cumsum()/masses.sum()
            ref = y.cumsum()/y.sum()
            print(f'  Maximum cumulative probability error '
                  f'{abs(cdf-ref).max():.4f}')


if __name__ == '__main__':
    main()

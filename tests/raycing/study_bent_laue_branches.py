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
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.special import expit

from tests.raycing.study_bent_laue_fan import Patch
from xrt.backends.raycing.materials import crystals


@dataclass
class Branches:
    """Leading axis orders the paths as ++, --, +-, -+ (entrance to exit)."""
    position: np.ndarray
    probability: np.ndarray

    def sample(self, rng):
        """One uniform variate per ray, including the rare switched paths."""
        u = rng.random(self.position.shape[1:])
        # Put the small satellite probabilities first in the cumulative sum.
        pp, _, pm, mp = self.probability
        xpp, xmm, xpm, xmp = self.position
        satellite = np.where(u < pm, xpm, xmp)
        main = np.where(u < pm+mp+pp, xpp, xmm)
        return np.where(u < pm+mp, satellite, main)


def branch_populations(d0, gradient, B, H, thickness, *, exchange=True):
    """Conditional diffracted powers for one polarization. All inputs broadcast.

    Use pytte_reduced units and signs, with B and H already multiplied by
    the polarization factor. Positive physical depth z gives d = d0 - g*z.
    With gap² = -4BH, w = sqrt(d² + gap²) and eta = asinh(d/gap),
    the two instantaneous projectors have diagonal factors (1 ± d/w)/2.
    The product of the forward entrance and diffracted exit factors for
    branch s = ±1 is proportional to exp(s*(eta_in - eta_out)).

    The phase on that branch includes s*integral(w dz)/2. Its intensity
    therefore has log weight s*A, up to a common constant, where

        A = Re(eta_in - eta_out) - Im(integral(w dz)).

    Normalization removes common absorption and flux factors. The conditional
    probability of + among rays staying on their branch is sigmoid(2*A).

    For a crossing, let X use the difference of the phase integrals before
    and after resonance, and the sum of the endpoint mixing angles. Before
    normalization the four powers are

        (1-J)*exp(A), (1-J)*exp(-A), J*exp(X), J*exp(-X)

    where J = exp(-pi*Re(gap²)/(2*abs(g))) in the complete-passage limit.
    These are conditional weights. Multiplying the ray's reflectivity by
    their sum would count the diffraction process twice.
    """
    d, g, B, H, t = np.broadcast_arrays(d0, gradient, B, H, thickness)
    sweep = g*t
    e = d-sweep
    gap2 = -4.*B*H + 0j
    # A polarization with zero coupling carries no diffracted flux. Give
    # it a neutral conditional distribution without evaluating asinh(0/0).
    dark = gap2 == 0
    gap2 = np.where(dark, 1., gap2)
    gap = np.sqrt(gap2)
    w1, w2 = np.sqrt(d*d+gap2), np.sqrt(e*e+gap2)
    eta1, eta2 = np.arcsinh(d/gap), np.arcsinh(e/gap)
    diff = eta1-eta2
    m = (d+e)/(w1+w2)

    # F(d) = (d*w + gap²*eta)/2 is a primitive of w. Rearrange its
    # divided difference so the flat limit never subtracts two large phases.
    resolved = abs(sweep) > np.sqrt(np.finfo(float).eps)*abs(w1+w2)
    slope = np.divide(diff, sweep, out=np.array(2/(w1+w2)), where=resolved)
    mean_w = ((w1+w2) + (d+e)*m + 2*gap2*slope)/4
    A = np.where(dark, 0., diff.real - t*mean_w.imag)
    f = np.where(dark, 0.5, (1-m.real)/2)

    # A complete avoided crossing also permits + -> - and - -> +.
    # Landau-Zener assumes distant endpoints and a real gap. Use the
    # weak-absorption limit for the jump, retaining absorption in each leg.
    # Near a surface crossing this is only an asymptotic estimate.
    # For finite passage effects see Vitanov, Phys. Rev. A 59, 988 (1999).
    crossing = (d.real*e.real < 0) & (gap2.real > 0) & ~dark
    stay = np.ones(d.shape)
    pm = np.zeros(d.shape)
    mp = np.zeros(d.shape)
    if exchange and crossing.any():
        i = crossing
        # The second leg changes sign, so the primitive and the two
        # endpoint mixing angles now enter as sums instead of differences.
        eta_sum = eta1[i]+eta2[i]
        integral = (d[i]*w1[i]+e[i]*w2[i]+gap2[i]*eta_sum)/(2*g[i])
        X = eta_sum.real - integral.imag
        # Relative path powers are (1-J)*exp(±A) and J*exp(±X).
        # Work in log space, including for almost perfectly adiabatic rays.
        log_jump = -np.pi*gap2[i].real/(2*abs(g[i]))
        log_odds = log_jump - np.log(-np.expm1(log_jump))
        log_odds += np.logaddexp(X, -X) - np.logaddexp(A[i], -A[i])
        switched = expit(log_odds)
        stay[i] = expit(-log_odds)
        pm[i] = switched*expit(2*X)
        mp[i] = switched*expit(-2*X)

    # In the far-detuned limit a switched path follows the forward or
    # diffracted characteristic through the slab, at one edge of the fan.
    edge = (g < 0).astype(float)
    return Branches(np.stack((f, 1-f, edge, 1-edge)),
                    np.stack((stay*expit(2*A), stay*expit(-2*A), pm, mp)))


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

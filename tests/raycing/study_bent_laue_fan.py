"""Bent Laue diffraction in a local, constant-gradient crystal patch.

    python -m tests.raycing.study_bent_laue_fan --check --plot
    python -m tests.raycing.study_bent_laue_fan --target auto

The reduced solver propagates the angular spectrum of the incident field.
Use its complex amplitudes, including the trace phase, before taking the
inverse Fourier transform. The two dispersion branches can interfere.

f is the exit position in units of the signed separation of the forward and
diffracted characteristics. For a point on the entrance face, f=0 follows
the forward ray and f=1 follows the diffracted ray. A broken straight ray
would turn at depth (1-f)*t. A finite packet can extend beyond both ends.

This is a local exit-plane intensity study. The packet width is an explicit
illumination assumption. It does not predict the outgoing ray direction.
"""
import argparse
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.fft import ifft, next_fast_len

from xrt.backends.raycing.materials import crystals, pytte_reduced


@dataclass
class Patch:
    """Linearized Laue coefficients at Bragg incidence, in micrometres."""
    t: float
    gradient: float
    lateral: float
    d0: complex
    d_per_urad: float
    B: complex
    H: complex
    g0: complex
    pi_factor: float
    flux_factor: float
    width: float

    @classmethod
    def from_crystal(cls, crystal, energy, alpha, radius, sagittal=np.inf,
                     rotation=0.):
        """Angles in radians, radii in mm, energy in eV."""
        if crystal.geom != 'Laue reflected' or not crystal.t or crystal.t < 0:
            raise ValueError('Use a Laue reflected crystal of finite thickness')
        theta = crystal.get_Bragg_angle(energy)
        incident = -np.cos(theta + alpha)
        outgoing = -np.cos(theta - alpha)
        if max(incident, outgoing) >= 0:
            raise ValueError('Both characteristics must exit through the back')
        h = 2*np.pi / crystal.d
        chi = crystal.get_F_chi(energy, 0.5/crystal.d)[3:]
        beta, c0, H, B, g0 = crystal._pytte_coefficients(
            energy, incident, outgoing, -np.sin(theta), h, *chi)
        crystal.set_OE_properties(alpha, radius, sagittal, rotation)
        c1, c2, invR = crystal.djparams[:3]
        phi = alpha + np.pi/2
        sp, cp = np.sin(phi), np.cos(phi)
        sh, ch = np.sin(theta-phi), np.cos(theta-phi)
        # Project pyTTE's displacement gradient along the incident ray,
        # in the surface convention of Crystal._get_amplitude_pytte_reduced.
        scale = h*1e4/outgoing
        lateral = scale*invR*(cp*ch - sp*sh)
        gradient = (scale*(sp*sh*c2 - sp*ch*invR + cp*sh*c1)
                    - lateral/np.tan(theta+phi))
        t = crystal.t*1e3
        return cls(t, gradient, lateral, c0 + scale*beta, scale*np.cos(theta)*1e-6,
                   B, H, g0, np.cos(2*theta), np.sqrt(outgoing/incident),
                   t*np.sin(2*theta)/(incident*outgoing))

    def frequency(self, offsets):
        """Real Fourier variable conjugate to f, centered on the strain sweep."""
        return self.t*(self.d0.real + self.d_per_urad*np.asarray(offsets)
                       - self.gradient*self.t/2)

    def transfer(self, q, ucl=None, *, returnDerivative=False):
        """Flux-normalized sigma and pi transfer, optionally followed by d/dq."""
        q = np.atleast_1d(q)
        d = q/self.t + self.gradient*self.t/2 + 1j*self.d0.imag
        args = (d, np.full(q.size, self.gradient), np.full(q.size, self.B),
                np.full(q.size, self.H), np.full(q.size, self.pi_factor),
                self.t, True, False)
        if ucl is None:
            values = pytte_reduced.numpy(*args, returnDerivative=returnDerivative)
        else:
            values = pytte_reduced.opencl(
                *args, ucl, None, returnDerivative=returnDerivative)
        phase = self.g0*self.t - (q + 1j*self.d0.imag*self.t)/2
        return np.asarray(values)*self.flux_factor*np.exp(1j*phase)

    def branch_positions(self, offsets, pi=False):
        """Cheap adiabatic estimate of the two possible positions.

        Differentiate the leading phases of pytte_reduced._wing with
        respect to q. For w = sqrt(d**2 - 4*B*H) the mean of d/w through
        the slab is (w_in - w_out)/(d_in - d_out). Rationalize to cover
        weak curvature too. This predicts neither populations nor fringes.
        """
        d1 = self.d0 + self.d_per_urad*np.asarray(offsets)
        d2 = d1 - self.gradient*self.t
        gap = -4*self.B*self.H*(self.pi_factor**2 if pi else 1.)
        w1 = np.sqrt(d1*d1 + gap)
        w2 = np.sqrt(d2*d2 + gap)
        shift = 0.5*((d1+d2)/(w1+w2)).real
        return np.array([0.5-shift, 0.5+shift])

    def point_field(self, size, ucl=None):
        """Fourier series on [0, 1]. Remove the known endpoint jumps first."""
        q = 2*np.pi*np.fft.fftfreq(size, 1./size)
        field = self.transfer(q, ucl)
        pol = np.array([1., self.pi_factor])[:, None]
        start = -1j*self.H*pol*self.t*self.flux_factor*np.exp(1j*self.g0*self.t)
        a = self.d0.imag*self.t
        end = start*np.exp(a)
        # Subtract slope*f + bow*f*(1-f) to match value and derivative
        # across the periodic seam. Its nonzero Fourier coefficients are
        # i*slope/q - 2*bow/q**2. Restore the polynomial after the FFT.
        slope = end - start
        curvature = (0.5j*self.gradient + self.B*self.H*pol**2)*self.t**2
        bow = ((start + end)*curvature - a*slope)/2
        field[:, :1] -= slope/2 + bow/6
        field[:, 1:] -= 1j*slope/q[1:] - 2*bow/q[1:]**2
        f = np.arange(size)/size
        result = ifft(field)*size + f*(slope + bow*(1-f))
        result[:, :1] = start
        return f, result

    def kummer(self, f):
        """Independent point response for a constant strain gradient.

        Guigay & Sanchez del Rio (2022), eq. 11, doi:10.1107/S1600577521012480.
        Expressed in xrt's depth and phase conventions, with the linear
        carrier removed by centering q. Only used for sparse reference checks.
        """
        import mpmath as mp

        g = self.gradient
        arg = self.t**2*f*(1-f)
        phase = np.exp(1j*self.g0*self.t + self.d0.imag*self.t*f + 0.5j*g*arg)
        result = []
        with mp.workdps(30):
            for pol in (1., self.pi_factor):
                coupling = self.B*self.H*pol**2
                if g:
                    m = [mp.hyp1f1(1j*coupling/g, 1, -1j*g*x) for x in arg]
                else:
                    m = [mp.hyp0f1(1, coupling*x) for x in arg]
                result.append(-1j*self.H*pol*self.t*self.flux_factor*phase *
                              np.asarray(m, complex))
        return np.array(result)

    def packets(self, offsets, sigma, ucl=None):
        """Exit intensities for Gaussian packets of rms angular width sigma (urad).

        A common detuning grid covers the scan. Only the occupied frequency
        window of each packet enters its FFT. The absolute carrier frequency
        drops out of the intensity. Zero padding resolves the narrow spots.
        """
        centers = self.frequency(offsets)
        spread = abs(self.t*self.d_per_urad)*sigma
        if spread <= 0:
            raise ValueError('Packet width must be positive')
        # The incident rms footprint is 1/(2*spread) fan widths. Keep the
        # periodic images at least 8 rms widths away from either fan edge.
        period = 1 + 8/spread
        step = 2*np.pi/period
        bins = np.rint(centers/step).astype(int)
        # In the frame moving with the incident ray the additional detuning
        # is lateral*X. Removing it from the two transport equations adds
        # exp(i*lateral*width*t*f**2/2) to the incident envelope. The exit
        # phase cancels in intensity. Fourier transform this chirped Gaussian.
        variance = spread**2 - 0.5j*self.lateral*self.width*self.t
        half = int(np.ceil(9*abs(variance)/spread/step))
        first = bins.min() - half
        q = step*np.arange(first, bins.max()+half+1)
        transfer = self.transfer(q, ucl)
        size = next_fast_len(8*half)
        f = np.arange(size)*period/size
        f[f > (1+period)/2] -= period
        order = np.argsort(f)
        power = np.empty((2, len(offsets), size))
        for j, (center, index) in enumerate(zip(centers, bins)):
            window = slice(index-first-half, index-first+half+1)
            beam = np.exp(-0.25*(q[window]-center)**2/variance)
            wave = ifft(transfer[:, window]*beam, n=size)
            # Bin power sums to the packet-averaged reflectivity by Parseval.
            power[:, j] = abs(wave[:, order])**2 * (size/np.vdot(beam, beam).real)
        return f[order], power


class FanSampler:
    """Interpolate bin power between tabulated angles for one polarization."""

    def __init__(self, angles, f, power):
        self.angles = np.asarray(angles)
        self.f = f
        cdf = np.cumsum(power, axis=1)
        self.reflectivity = cdf[:, -1].copy()
        if (len(angles) < 2 or np.any(np.diff(angles) <= 0) or
                not np.isfinite(cdf).all() or np.any(self.reflectivity <= 0)):
            raise ValueError('Need increasing angles and finite, positive flux')
        # Offset each conditional CDF by its row number for one vectorized
        # search. No ray-by-position workspace.
        cdf /= self.reflectivity[:, None]
        cdf += np.arange(len(angles))[:, None]
        self.cdf = cdf.ravel()

    def sample(self, angles, rng):
        """Return normalized fan coordinate and packet reflectivity per ray."""
        angles = np.asarray(angles)
        if not np.all((angles >= self.angles[0]) & (angles <= self.angles[-1])):
            raise ValueError('Ray outside the tabulated scan')
        right = np.searchsorted(self.angles, angles).clip(1, len(self.angles)-1)
        left = right-1
        weight = (angles-self.angles[left])/(self.angles[right]-self.angles[left])
        high = weight*self.reflectivity[right]
        total = (1-weight)*self.reflectivity[left] + high
        row = left + (rng.random(angles.shape)*total < high)
        index = np.searchsorted(self.cdf, row + rng.random(angles.shape), 'right')
        position = self.f[index % len(self.f)]
        position += (rng.random(angles.shape)-0.5)*(self.f[1]-self.f[0])
        return position, total


def check_point_source(patch, size, ucl):
    start = perf_counter()
    f, field = patch.point_field(size, ucl)
    elapsed = perf_counter()-start
    interior = np.linspace(0.001, 0.999, 101)
    index = np.rint(interior*size).astype(int).clip(1, size-1)
    edges = np.arange(1, 17)
    points = np.r_[index, edges, size-edges]
    ref = patch.kummer(f[points])
    error = abs(field[:, points]-ref)/abs(ref).max()
    print(f'{size} point-source modes in {elapsed:.3f} s. '
          f'Peak-normalized complex field errors against Kummer, '
          f'interior {error[:, :len(index)].max():.3g}, '
          f'edge {error[:, len(index):].max():.3g}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--energy', type=float, default=50000., help='eV')
    parser.add_argument('--thickness', type=float, default=5., help='mm')
    parser.add_argument('--alpha', type=float, default=44., help='degrees')
    parser.add_argument('--radius', type=float, default=10., help='m')
    parser.add_argument('--scan', nargs=2, type=float, default=(-80., 1020.),
                        help='angular offsets from Bragg in urad')
    parser.add_argument('--sigma', type=float, default=2., help='rms urad')
    parser.add_argument('--rays', type=int, default=100000)
    parser.add_argument('--target', default='None', help='OpenCL target or None')
    parser.add_argument('--check', action='store_true', help='requires mpmath')
    parser.add_argument('--modes', type=int, default=131072, help='point FFT size')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    if args.sigma <= 0 or args.scan[0] >= args.scan[1] or args.modes < 32:
        parser.error('Choose positive sigma, increasing limits and >=32 modes')
    crystal = crystals.Si(hkl=(1, 1, 1), t=args.thickness, geom='Laue reflected')
    patch = Patch.from_crystal(crystal, args.energy, np.deg2rad(args.alpha),
                               args.radius*1000)
    print(f'Fan width {patch.width:.3f} um, gradient {patch.gradient:.6g} /um^2')
    ucl = None
    if args.target != 'None':
        from xrt.backends.raycing import myopencl
        ucl = myopencl.XRT_CL('materials.cl', targetOpenCL=args.target,
                              precisionOpenCL='float64')
        patch.transfer(np.zeros(1), ucl)  # warm up before timing
    if args.check:
        check_point_source(patch, args.modes, ucl)

    n = int(np.ceil(2*(args.scan[1]-args.scan[0])/args.sigma))+1
    angles = np.linspace(*args.scan, n)
    start = perf_counter()
    f, power = patch.packets(angles, args.sigma, ucl)
    samplers = [FanSampler(angles, f, pol) for pol in power]
    print(f'{n} angles, {len(f)} bins, both polarizations and CDFs '
          f'in {perf_counter()-start:.3f} s')
    rng = np.random.default_rng(2026)
    rays = rng.uniform(*args.scan, args.rays)
    start = perf_counter()
    positions, weights = samplers[0].sample(rays, rng)
    print(f'{args.rays} sigma rays in {perf_counter()-start:.3f} s, '
          f'mean reflected fraction {weights.mean():.5f}')
    start = perf_counter()
    patch.branch_positions(rays)
    print(f'Two adiabatic positions only, {args.rays} rays '
          f'in {perf_counter()-start:.3f} s')
    branches = patch.branch_positions(angles)*patch.width
    x = f*patch.width
    for i in np.linspace(0, n-1, 7, dtype=int):
        w = power[0, i]
        mean = np.average(x, weights=w)
        rms = np.sqrt(np.average((x-mean)**2, weights=w))
        print(f'{angles[i]:8.2f} urad   Rs {w.sum():.5f}   '
              f'mean {mean:7.2f} um   rms {rms:6.2f} um   '
              f'branches {branches[0,i]:7.2f}, {branches[1,i]:7.2f} um')
    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        ax[0].hist2d(rays, positions*patch.width, weights=weights, bins=200)
        ax[0].plot(angles, branches.T, 'w--', linewidth=1, alpha=0.65)
        ax[0].set(xlabel='Incident offset (µrad)', ylabel='Exit position (µm)',
                  title='Sampled σ intensity')
        for i in np.linspace(0.2*(n-1), 0.8*(n-1), 3, dtype=int):
            ax[1].plot(x, power[0, i]/(x[1]-x[0]), label=f'{angles[i]:g} µrad')
        ax[1].set(xlabel='Exit position (µm)', ylabel='Reflected fraction per µm',
                  title='Reduced σ profiles')
        ax[1].legend()
        plt.show()


if __name__ == '__main__':
    main()

"""Resolved-ray approximation to the exit fan of a Laue-reflected beam.

The projected position f in the fan runs from the forward exit (0) to the
diffracted exit (1). A broken ray reaches that position if it travels along
the incident direction for a fraction 1-f of the slab thickness. This is an
effective depth in geometrical optics. It does not localize a microscopic
scattering event.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit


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


def endpoint_branches(d0, gradient, B, H, thickness, amplitude, derivative):
    """Separate the two rays using their complex amplitude and q derivative.

    In a locally resolved pair, A = A+ + A- and i*dA/dq = z+ A+ + z- A-.
    The branch phase slopes give f± = (1 ∓ Re(m))/2. Include the derivative
    of the endpoint mixing factors exp(±(eta1-eta2)/2)/sqrt(w1*w2) in z±.
    The common determinant cancels when normalizing the two powers.

    A sweep through resonance can populate four paths. Two complex numbers
    then underdetermine the split, so use the crossing model for those rays.
    The measured coherent intensity of each input ray is retained separately.
    """
    d, g, B, H, a, da = np.broadcast_arrays(
        d0, gradient, B, H, amplitude, derivative)
    t = thickness
    e = d-g*t
    gap2 = -4.*B*H + 0j
    coupled = gap2 != 0
    crossing = (d.real*e.real < 0) & (gap2.real > 0)
    # A dark polarization contributes no power. Keep its position finite.
    gap2 = np.where(coupled, gap2, 1.)
    w1, w2 = np.sqrt(d*d+gap2), np.sqrt(e*e+gap2)
    m = (d+e)/(w1+w2)
    f = np.clip(0.5*(1-m.real), 0., 1.)
    center = 0.5 - 0.5j*(d/w1**2 + e/w2**2)/t
    split = 0.5*m - 0.5j*(1/w1 - 1/w2)/t
    residual = 1j*da - center*a
    plus = abs(residual - split*a)**2
    minus = abs(residual + split*a)**2
    p = np.divide(plus, plus+minus, out=np.full(d.shape, 0.5),
                  where=(plus+minus > 0) & coupled)
    zero = np.zeros_like(p)
    positions = np.stack((f, 1-f, zero, zero))
    probabilities = np.stack((p, 1-p, zero, zero))
    if crossing.any():
        i = crossing
        paths = branch_populations(d[i], g[i], B[i], H[i], t)
        positions[:, i] = np.clip(paths.position, 0., 1.)
        probabilities[:, i] = paths.probability
    return Branches(positions, probabilities)


def sample_depth(d0, gradient, B, H, polarization, thickness, fields,
                 intensities, rng):
    """Choose one effective depth per ray using local reflected s and p power."""
    s, p, ds, dp = fields
    ws = intensities[0]*abs(s)**2
    wp = intensities[1]*abs(p)**2
    # The flux factor is common to both polarizations. Preserve the complete
    # Jones amplitudes for the subsequent update of the coherency matrix.
    pi = rng.random(s.shape)*(ws+wp) < wp
    factor = np.where(pi, polarization, 1.)
    paths = endpoint_branches(d0, gradient, B*factor, H*factor, thickness,
                              np.where(pi, p, s), np.where(pi, dp, ds))
    return 1-paths.sample(rng)

"""Sixth-order strain-gradient expansion for two-beam crystal diffraction.

In micrometres, after removing the trace, the propagation matrix is
i * [[-d/2, -B], [H, d/2]], where d(z) = d0 + g*z. Away from the
dispersion-branch edges we correct the two perfect-crystal modes and
integrate their phases analytically. In the coupled region we expand
the transfer matrix of each interval in g about its midpoint crystal.
"""
import math
from functools import lru_cache

import numpy as np
from numpy.polynomial import Polynomial


@lru_cache(maxsize=1)
def _coefficients():
    """Generate the same real polynomials for NumPy and OpenCL.

    For splitting w = sqrt(d**2 - 4*B*H), m = d/w and z = i*g/w**2,
    the logarithmic derivative of the forward field on branch s is
    i*s*w*sum(R_n(s*m)*z**n). Substitution into the two-beam equation
    gives the recurrence below. R_0 and R_1 are included analytically
    in the phase. Each higher phase integral is a polynomial in m.
    """
    x = Polynomial([0., 1.])
    R = [Polynomial([0.5]), (1+x)/2]
    for n in range(1, 6):
        conv = sum(R[j]*R[n+1-j] for j in range(1, n+1))
        R.append((1-2*n)*x*R[n] + (1-x*x)*R[n].deriv() - conv)

    # Factor the perfect-crystal amplitude (1+x)/2 out of each mode.
    modes = [(2*r // (1+x)).coef for r in R[1:]]
    phases = []
    for sign in (1, -1):
        branch = []
        for n in range(1, 6):
            # Integrate s*R_(n+1)(s*m)*(1-m**2)**(n-1) in x = m-1.
            # Keep x**n separate. Subtracting two unshifted primitives
            # loses the entire correction for weak reflections at large g.
            poly = sign*R[n+1](sign*(1+x)) * (-2-x)**(n-1)
            branch.append(poly.coef / (n + np.arange(len(poly.coef))))
        phases.append(branch)
    return modes, phases


def _wing(d1, d2, g, B, H, u, v, laue):
    """Propagate both corrected modes through a non-resonant region."""
    modes, phases = _coefficients()
    C = -4*B*H
    # Keep w on one sheet throughout the interval, including a possible
    # Laue crossing. Choose m near +1 on either far-detuned side.
    sheet = np.where((d1.real < 0) & (d2.real < 0), -1., 1.)

    def endpoint(d):
        w = sheet * np.sqrt(d*d + C)
        m = d/w
        z = 1j*g/(w*w)
        # (d+w)*(d-w) = 4*B*H. Form the smaller factor by division.
        positive = m.real >= 0
        large = np.where(positive, d+w, d-w)
        small = -C/large
        plus = np.where(positive, large, small)
        minus = np.where(positive, small, large)
        # t = i*g*(m-1)/C, evaluated without subtracting nearly equal terms.
        t = -1j*g/(w*plus)
        shift = -C/(w*plus)

        def mode(sign, factor, phase):
            correction = 0.
            for poly in reversed(modes):
                correction = np.polynomial.polynomial.polyval(sign*m, poly) + z*correction
            ratio = -factor/(2*B) * (1 + z*correction)
            integral = 0.
            for poly in reversed(phase):
                integral = np.polynomial.polynomial.polyval(shift, poly) + t*integral
            return ratio, -t*integral

        return (w, plus, mode(1, plus, phases[0]), mode(-1, minus, phases[1]))

    w1, p1, (r1, a1), (s1, b1) = endpoint(d1)
    w2, p2, (r2, a2), (s2, b2) = endpoint(d2)
    logp = np.log(p2/p1)
    phase = 0.25j*(d2*w2 - d1*w1 + C*logp)/g - 0.5*logp
    a = phase + (a2-a1)
    b = -phase + (b2-b1)
    if laue:
        common = -0.5*np.log(w2/w1)
        scale = 1/(s1-r1)
    else:
        # Only v/u is needed in Bragg geometry.
        common = -np.maximum(a.real, b.real)
        scale = 1.
    f = (s1*u-v)*np.exp(common+a)
    h = (v-r1*u)*np.exp(common+b)
    u, v = (f+h)*scale, (r2*f+s2*h)*scale
    return (u, v) if laue else (1., v/u)


def _functions(q, laue):
    """Return f_0 = cosh(sqrt(q)), f_1 = sinh(sqrt(q))/sqrt(q),
    f_(j+1) = f_j'/j for j >= 1. Use a common scale in Bragg geometry.
    """
    root = np.sqrt(q)
    scale = 0. if laue else np.maximum(0., root.real-4)
    ep, em = np.exp(root-scale), np.exp(-root-scale)
    c = (ep+em)*0.5
    s = np.divide(ep-em, 2*root, out=np.ones_like(q), where=root != 0)
    f = [c, s.copy()]
    # Forward recurrence is stable for large arguments. For small ones
    # recurse backwards on (2j-1)! f_j, normalizing against both c and s
    # so that zeros of either function are harmless.
    small = np.abs(q) < 121
    large = ~small
    for j in range(1, 10):
        f.append(np.empty_like(q))
        f[j+1][large] = ((f[j-1][large] - (4*j-2)*(j-1)*f[j][large]) /
                         (4*j*(j-1)*q[large]) if j > 1 else
                         (c[large]-s[large])/(2*q[large]))
    if small.any():
        x = q[small]
        a, b = 1., 0.
        for j in range(35, 0, -1):
            if j <= 10:
                f[j][small] = a/math.factorial(2*j-1)
            a, b = a+x*b/(4*j*j-1), a
        factor = ((a.conj()*c[small] + b.conj()*s[small]) /
                  (abs(a)**2 + abs(b)**2))
        for item in f[1:]:
            item[small] *= factor
    return f


def _interval_coefficients(d, g, B, H, h, laue):
    """Correct exp(A*h) through sixth order in the gradient.

    With fixed midpoint, the transfer matrix obeys
    dU/dh = (A U + U A)/2 + h [A', U]/4. Odd corrections are
    antisymmetric in the two off-diagonal factors. Even corrections
    change the trace and both diagonal and off-diagonal factors.
    """
    a = -0.5j*d*h
    b = B*H*h**2
    k = -0.5j*g*h**2
    k2 = k*k
    f = _functions(b+a*a, laue)
    c = f[0] + b*k2*(f[3]/3 + k2*(
        2/15*(25*b*f[6]+18*f[5]) + k2*8/63*(
            980*b*b*f[9]+1323*b*f[8]+405*f[7])))
    t = f[1] + b*k2*(2*f[4] + k2*(
        8*(5*b*f[7]+3*f[6]) + k2*16*(
            140*b*b*f[10]+168*b*f[9]+45*f[8])))
    # Keep (x-t)/k² and w/k available even at zero gradient.
    dx = 2*f[3] + k2*(
        8*(5*b*f[6]+3*f[5]) + k2*16*(
            140*b*b*f[9]+168*b*f[8]+45*f[7]))
    dw = f[2] + k2*(2*(4*b*f[5]+3*f[4]) + k2*8*(
        35*b*b*f[8]+48*b*f[7]+15*f[6]))
    return c, a*t, t+k2*dx, k, dx, dw


def _interval(d, g, B, H, h, u, v, laue):
    c, at, x, k, _, dw = _interval_coefficients(d, g, B, H, h, laue)
    w = k*dw
    u, v = ((c+at)*u - 1j*h*B*(x+w)*v,
            (c-at)*v + 1j*h*H*(x-w)*u)
    return (u, v) if laue else (1., v/u)


def _propagate(d0, g, B, H, length, laue, transmitted, *, bothColumns=False):
    """Start at the rear surface for Bragg and the entrance for Laue."""
    d1, d2 = (d0, d0+g*length) if laue else (d0-g*length, d0)
    # Keep |g/w**2| small in the wings. For a short interval use the
    # midpoint expansion directly, including the g = 0 limit.
    root = np.sqrt(abs(g))
    edge = (np.sqrt(np.maximum(0., 64*abs(g)+4*(B*H).real)) if laue else
            2*np.sqrt(abs(B*H)) + 8*root)
    split = (abs(length)*root > np.sqrt(2.)) & (B != 0) & (H != 0)
    sweep = np.where(split, g*length, 1.)
    left = np.clip((-edge-d1.real)/sweep, 0., 1.)
    right = np.clip((edge-d1.real)/sweep, 0., 1.)
    start = np.where(split, np.minimum(left, right), 0.)
    stop = np.where(split, np.maximum(left, right), 1.)
    start = np.where(split & (edge == 0), 1., start)
    stop = np.where(split & (edge == 0), 1., stop)
    u, v = np.ones_like(d0), np.zeros_like(d0)
    if bothColumns:
        # Broadcast the same mode factors and interval coefficients over
        # the two initial states (1, 0) and (0, 1).
        u, v = np.stack((u, v)), np.stack((v, u))

    def wing(mask, first, last):
        if mask.any():
            if mask.all():
                mask = slice(None)
            u[..., mask], v[..., mask] = _wing(
                first[mask], last[mask], g[mask], B[mask], H[mask],
                u[..., mask], v[..., mask], laue)

    dl = np.where(start == 1, d2, d1+g*length*start)
    dr = np.where(stop == 1, d2, d1+g*length*stop)
    wing(start > 0, d1, dl)
    # Choose the count up front so |g| h**2 <= 2 in every interval.
    span = (stop-start)*length
    count = np.maximum(1, np.ceil(abs(span)*root/np.sqrt(2.)).astype(int))
    h = span/count
    for j in range(count.max()):
        ix = (span != 0) & (j < count)
        if ix.any():
            if ix.all():
                ix = slice(None)
            d = dl[ix] + g[ix]*h[ix]*(j+0.5)
            u[..., ix], v[..., ix] = _interval(
                d, g[ix], B[ix], H[ix], h[ix], u[..., ix], v[..., ix], laue)
    wing(stop < 1, dr, d2)
    if bothColumns:
        return u, v
    return u if transmitted else v


def _laue_derivative(d0, g, B, H, thickness, transmitted):
    """Return S and the derivative of the physical field divided by its trace phase.

    q changes by thickness * delta(d0) at fixed gradient and geometry.
    In positive physical depth, d(z) = d0 - g*z. Varying d0 translates
    both endpoints by -delta(d0)/g. Thus U_q = i(U M_in - M_out U)/(g*t)
    for the physical propagator U. The common trace phase factors out.
    Never divide by the amplitude, which can vanish at a diffraction zero.
    """
    t = thickness
    short = np.abs(g)*t*t <= 2
    long = ~short
    amp, dq = np.empty_like(d0), np.empty_like(d0)
    if short.any():
        # A single midpoint interval. Cancel the factor g analytically
        # before subtracting nearly equal endpoint terms. Includes g=0.
        if short.all():
            short = slice(None)
        b, h = B[short], H[short]
        d = d0[short] - 0.5*g[short]*t
        c, at, x, k, dx, dw = _interval_coefficients(d, g[short], b, h, -t, True)
        if transmitted:
            amp[short] = c + at
            dq[short] = -1j*t*t*b*h*dw
        else:
            amp[short] = -1j*t*h*(x-k*dw)
            dq[short] = 0.5j*(t*t*h*d*(dw-k*dx) - amp[short])

    if long.any():
        if long.all():
            long = slice(None)
        d, slope, b, h = d0[long], g[long], B[long], H[long]
        (u, u2), (v, v2) = _propagate(
            d, slope, b, h, -t, True, transmitted, bothColumns=True)
        sweep = slope*t
        if transmitted:
            amp[long] = u
            dq[long] = -1j*(b*v + h*u2)/sweep
        else:
            amp[long] = v
            dq[long] = 1j*((d-sweep)*v + h*(u-v2))/sweep
    return amp, dq


def numpy(d0, gradient, cb, ch, polarization, thickness, laue, transmitted,
          *, returnDerivative=False):
    """Compute both polarizations, optionally followed by their Laue q derivatives."""
    if returnDerivative:
        if not laue:
            raise ValueError('Endpoint derivatives require Laue geometry')
        s, ds = _laue_derivative(d0, gradient, cb, ch, thickness, transmitted)
        p, dp = _laue_derivative(d0, gradient, cb*polarization, ch*polarization,
                                 thickness, transmitted)
        return s, p, ds, dp
    length = -thickness if laue else thickness
    return tuple(_propagate(d0, gradient, cb*p, ch*p, length, laue, transmitted)
                 for p in (1., polarization))


def opencl(d0, gradient, cb, ch, polarization, thickness, laue, transmitted,
           ucl, signal, *, returnDerivative=False):
    """Send the same quantities and the two polynomial families to XRT_CL."""
    real, comp = ucl.cl_precisionF, ucl.cl_precisionC
    modes, phases = _coefficients()
    polynomials = np.concatenate(modes + phases[0] + phases[1]).astype(real)
    inputs = [np.ascontiguousarray(a, dtype=dtype) for a, dtype in (
        (d0, comp), (gradient, real), (cb, comp), (ch, comp),
        (polarization, real))]
    kernel = 'get_amplitudes_pytte_reduced'
    if laue and real == np.float32:
        # The two polarizations share a large phase at each surface.
        # Reduce it modulo 2*pi before rounding the ray data to FP32.
        # Short intervals (including g = 0) never use the wing phases.
        def surface_phase(d):
            phase = np.divide(d.real**2 - d.imag**2, 4*gradient,
                              out=np.zeros_like(gradient), where=gradient != 0)
            return phase - (2*np.pi)*np.rint(phase/(2*np.pi))

        entrance = surface_phase(d0)
        exit_phase = surface_phase(d0-gradient*thickness)
        inputs.append((entrance + 1j*exit_phase).astype(comp))
        kernel = 'get_amplitudes_pytte_reduced_laue'
    if returnDerivative:
        if not laue:
            raise ValueError('Endpoint derivatives require Laue geometry')
        kernel += '_derivative'
    outputs = [np.zeros(d0.size, dtype=comp)
               for _ in range(4 if returnDerivative else 2)]
    return ucl.run_parallel(
        kernel,
        [real(thickness), np.int32(laue), np.int32(transmitted)],
        inputs, [polynomials], outputs, None, dimension=d0.size, signal=signal)

# -*- coding: utf-8 -*-
"""Reduced C-method for uncoated triangular gratings in classical incidence.

Translate the height coordinate by the surface profile. The same propagation
operator then describes s and p in each homogeneous half-space. Only the
boundary conditions differ. See Granet, Coordinate Transformation Methods,
Gratings: Theory and Numeric Applications, chapter 8, Eqs. (8.24)-(8.25).
"""

from functools import lru_cache

import numpy as np


# Rotate before taking the matrix sign to separate propagating and decaying
# modes. The tilted facets displace evanescent roots off the imaginary axis.
_ROTATION = np.exp(-1j*np.deg2rad(70.))
# The sign should have n positive and n negative eigenvalues. A misplaced
# mode changes its trace by 2. Leave room for roundoff and incomplete convergence.
_TRACE_TOLERANCE = 1e-2


@lru_cache(maxsize=16)
def _geometry(solver, truncation, blaze, antiblaze):
    from .grating_reduced import _projection

    front, back = np.tan([blaze, antiblaze])
    a = front/(front+back)  # horizontal fraction of the antiblaze
    height = a*back  # groove depth / period
    mask, _, basis = _projection(solver, truncation, a)
    modes = np.arange(-truncation, truncation+1)
    # Center the antiblaze so that the slope and all projections are real.
    # For the unprojected mask F, F[j-p]/(j-p) at j != p is proportional to
    # the profile height coefficient h[j-p], as in the first-order modes
    # of Wagner & Zandi, Phys. Rev. A 90, 012516 (2014), arXiv Eq. (51).
    # X = tangent*I + step*P is the tangential wave number divided by k.
    p = basis.T @ (modes[:, None]*basis)
    eye = np.eye(len(mask))
    slope = front*eye - (front+back)*mask
    c = np.linalg.inv(eye + slope @ slope)
    b = c @ slope
    # Precompute the coefficients of B X and epsilon I - X C X.
    # Compute I-C as BS to preserve precision at grazing incidence.
    coeffs = np.stack((c, b, b @ p, b @ slope, p @ c + c @ p, p @ c @ p))
    return a, height, basis, coeffs


def _admittance(coeffs, normal, tangent, step, chi, sign):
    """Select the outgoing field and its scaled normal derivative.

    For X = tangent I + step P, the first order C-method operator is
    Z = [[B X, C], [epsilon I - X C X, X B]]. Its two outgoing subspaces
    are selected with (I +/- sign(Z))/2, one in each medium.
    """
    c, b, bp, bs, pc, pcp = coeffs
    n = len(c)
    eye = np.eye(n)
    x, g = tangent[:, None, None], step[:, None, None]
    a = x*b + g*bp
    d = (normal**2+chi)[:, None, None]*eye + x*x*bs - x*g*pc - g*g*pcp

    def norm(m):
        return np.linalg.norm(m, axis=(1, 2), keepdims=True)

    scale = np.sqrt(norm(d)/np.linalg.norm(c))
    z = np.empty((len(normal), 2*n, 2*n), complex)
    z[:, :n, :n] = a
    z[:, n:, n:] = a.transpose(0, 2, 1)
    z[:, :n, n:] = scale*c
    z[:, n:, :n] = d/scale
    z *= _ROTATION
    for _ in range(7):
        inverse = np.linalg.inv(z)
        gain = np.sqrt(norm(inverse)/norm(z))
        z = 0.5*(gain*z + inverse/gain)

    # Solve for W/U using the right block column of the outgoing projector.
    failed = abs(np.trace(z, axis1=1, axis2=2)) > _TRACE_TOLERANCE
    y = np.linalg.solve(z[:, :n, n:].transpose(0, 2, 1),
                        z[:, n:, n:].transpose(0, 2, 1) + sign*eye)
    return scale*y.transpose(0, 2, 1), failed


def _facets(q, t, a, height):
    """Integrals of a plane wave and its slope-weighted counterpart.

    q is the Fourier order difference and t is the normal phase across
    the groove in turns. The phase common to both facets is restored later.
    """
    back = np.sinc(t - a*q)
    front = np.sinc(t + (1-a)*q)*np.where(q % 2, -1., 1.)
    return a*back + (1-a)*front, height*(front-back)


def _numpy(rays, contrast, selected, geometry, polarizations):
    a, height, basis, coeffs = geometry
    modes = np.arange(len(basis)) - len(basis)//2
    n = basis.shape[1]
    result = np.empty((len(rays), len(polarizations), selected.shape[1]), complex)
    failed = np.zeros(len(rays), dtype=bool)
    # Limit temporary storage for the two 2n x 2n sign iterations.
    tile = max(1, (4*1024**2)//((2*n)**2*np.dtype(complex).itemsize))
    for start in range(0, len(rays), tile):
        block = slice(start, start+tile)
        normal, tangent, step = rays[block].T
        chi = contrast[block]
        try:
            top, badTop = _admittance(coeffs, normal, tangent, step, 0., 1)
            sub, badSub = _admittance(coeffs, normal, tangent, step, chi, -1)
        except np.linalg.LinAlgError:
            failed[block] = True
            result[block] = 0.
            continue
        failed[block] = badTop | badSub

        # The projection uses the centered antiblaze. Positive orders
        # reverse the Fourier indices without reversing the groove itself.
        direction = np.sign(step)
        t = height*normal/abs(step)
        f, s = _facets(direction[:, None]*modes, t[:, None], a, height)
        incident = f @ basis
        derivative = (-normal[:, None]*f - tangent[:, None]*s) @ basis
        rhs = (top @ incident[:, :, None])[:, :, 0] - derivative

        for ipol, pol in enumerate(polarizations):
            y = sub / (1+chi[:, None, None]) if pol else sub
            try:
                field = np.linalg.solve(top-y, rhs[:, :, None])
            except np.linalg.LinAlgError:
                failed[block] = True
                result[block] = 0.
                break
            u = field[:, :, 0] @ basis.T
            w = (y @ field)[:, :, 0] @ basis.T
            for j, order in enumerate(selected[block].T):
                shift = -order*step
                beta = np.sqrt(normal**2 - shift*(2*tangent+shift))
                q = -direction[:, None]*(order[:, None]+modes)
                f, s = _facets(q, (height*beta/abs(step))[:, None], a, height)
                # Green's identity on the two facets gives the outgoing
                # amplitude directly, without a Rayleigh expansion inside.
                weight = beta[:, None]*f - (tangent+shift)[:, None]*s
                result[block, ipol, j] = (f*w + weight*u).sum(axis=1)/(2*beta)
    return result, failed


def _opencl(rays, contrast, selected, geometry, polarizations, ucl, groupSize):
    real, cmplx = ucl.cl_precisionF, ucl.cl_precisionC
    a, height, basis, coeffs = geometry
    modes, n = basis.shape
    orders = selected.shape[1]
    size = np.dtype(cmplx).itemsize
    packed = n*(2*n+1)
    sweep = packed + 16*n + 16
    match = n*(n+1) + 2 + 2*n + 3*modes
    surfaces = 2*n*n
    dims = [np.int32(i) for i in (n, modes, orders, polarizations[0], len(polarizations))]
    constants = [real(v) for v in (a, height, np.linalg.norm(coeffs[0]),
                                   _ROTATION.real, _ROTATION.imag, _TRACE_TOLERANCE)]
    output = np.zeros((len(rays), len(polarizations), orders), dtype=cmplx)
    status = np.zeros(len(rays), np.int32)
    reply = ucl.run_parallel(
        'get_amplitude_grating_blazed_reduced', dims + [np.int32(0)] + constants,
        [np.ascontiguousarray(rays, dtype=real),
         np.ascontiguousarray(contrast, dtype=cmplx),
         np.ascontiguousarray(selected, dtype=np.int32)],
        [np.ascontiguousarray(coeffs, dtype=real),
         np.ascontiguousarray(basis, dtype=real)], [output, status], dimension=len(rays),
        workGroupSize=groupSize, workGroupSizeHint=n*n,
        scratchBytesPerPoint=surfaces*size,
        localMemoryBytes=max(sweep+packed, match)*size,
        localMemoryFallback=(dims + [np.int32(1)] + constants,
                             (surfaces+packed)*size, max(sweep, match)*size))
    if isinstance(reply[0], str) and reply[0] == 'ERROR':
        raise RuntimeError(reply[1])
    return reply[0].reshape(output.shape), reply[1] != 0


def solve_blazed(solver, truncation, angles, normal, tangent, step, contrast,
                 selected, polarizations, ucl, groupSize):
    geometry = _geometry(solver, truncation, *angles)
    a, height = geometry[:2]
    rays = np.column_stack((normal, tangent, step))
    args = rays, contrast, selected, geometry, polarizations
    values, failed = _numpy(*args) if ucl is None else _opencl(*args, ucl, groupSize)
    shift = -selected*step[:, None]
    beta = np.sqrt(normal[:, None]**2 - shift*(2*tangent[:, None]+shift))
    phase = (height*(normal[:, None]+beta) - a*shift) / abs(step[:, None])
    return values*np.exp(1j*np.pi*phase)[:, None, :], failed

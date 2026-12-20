# -*- coding: utf-8 -*-
"""Reduced C-method for triangular gratings in classical incidence.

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
# Relative scaled Newton correction. Its square bounds the normalized
# involution defect in exact arithmetic.
_SIGN_TOLERANCE = 1e-8
_SIGN_TOLERANCE_FP32 = 3e-4
# A slow vacuum mode near a Rayleigh cutoff can need 17 FP64 steps.
_MAX_SIGN_STEPS = 20


@lru_cache(maxsize=16)
def _geometry(solver, truncation, blaze, antiblaze):
    from .grating_reduced import _projection, _SIZES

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
    # The explicit orders are already eigenvectors of P. Diagonalize only
    # its auxiliary block, once per geometry. The OpenCL sweep starts at
    # the last column. Eliminate the explicit quartet containing order zero
    # first, then the remaining explicit orders and finally the auxiliaries
    # in increasing order of |p|.
    count, _ = _SIZES[solver]
    aux = basis[:, count:]
    p, vectors = np.linalg.eigh(aux.T @ (modes[:, None]*aux))
    order = np.argsort(abs(p))
    rotation = np.eye(len(mask))
    rotation[count:, count:] = vectors[:, order]
    rotation = rotation[:, ::-1]
    basis = basis @ rotation
    mask = rotation.T @ mask @ rotation
    p = np.r_[-np.arange(count), p[order]][::-1]
    eye = np.eye(len(mask))
    slope = front*eye - (front+back)*mask
    c = np.linalg.inv(eye + slope @ slope)
    b = c @ slope
    # Compute I-C as B times the slope to preserve grazing-angle precision.
    coeffs = np.stack((c, b, b @ slope, slope)), p
    return a, height, basis, coeffs


def _norm(m):
    return np.linalg.norm(m, axis=(1, 2), keepdims=True)


def _diagonal(p, normal, tangent, step, chi):
    """Return X and epsilon I - X^2 in grazing coordinates."""
    shift = step[:, None]*p
    return tangent[:, None]+shift, (normal**2+chi)[:, None]-shift*(2*tangent[:, None]+shift)


def _operator(coeffs, normal, tangent, step, chi):
    """Balance the blocks of Z = [[B X, C], [epsilon I - X C X, X B]]."""
    (c, b, bs, _), p = coeffs
    n = len(c)
    x, beta2 = _diagonal(p, normal, tangent, step, chi)
    a = b*x[:, None, :]
    d = (x[:, :, None]*bs*x[:, None, :]).astype(complex)
    diagonal = np.arange(n)
    d[:, diagonal, diagonal] += beta2

    scale = np.sqrt(_norm(d)/np.linalg.norm(c))
    z = np.empty((len(normal), 2*n, 2*n), complex)
    z[:, :n, :n] = a
    z[:, n:, n:] = a.transpose(0, 2, 1)
    z[:, :n, n:] = scale*c
    z[:, n:, :n] = d/scale
    return z, scale


def _operator_inverse(coeffs, normal, tangent, step, chi, scale):
    """Inverse of the balanced, unrotated operator by its diagonal Schur complement."""
    (_, _, _, slope), p = coeffs
    n = len(p)
    x, beta2 = _diagonal(p, normal, tangent, step, chi)
    # C + B C^-1 B = I, hence the Schur complement is epsilon I - X^2.
    # Form it directly, avoiding cancellation between the slope terms.
    r = 1./beta2
    inverse = np.zeros((len(normal), 2*n, 2*n), complex)
    inverse[:, :n, :n] = -(r*x)[:, :, None]*slope
    inverse[:, n:, n:] = inverse[:, :n, :n].transpose(0, 2, 1)
    diagonal = np.arange(n)
    inverse[:, diagonal, n+diagonal] = scale[:, 0]*r
    frf = (slope*r[:, None, :]) @ slope
    inverse[:, n:, :n] = (np.eye(n)+(1+np.asarray(chi))[..., None, None]*frf)/scale
    return inverse


def _matrix_sign(z, inverse):
    """Scaled Newton steps on the unconverged rays, then check the mode count."""
    active = np.arange(len(z))
    current = z
    for iteration in range(1, _MAX_SIGN_STEPS+1):
        if iteration > 1:
            inverse = np.linalg.inv(current)
        norm = _norm(current)
        gain = np.sqrt(_norm(inverse)/norm)
        scaled = gain*current
        current = 0.5*(scaled + inverse/gain)
        if iteration < 5:
            continue
        # X_new^2 - I = (scaled - X_new)^2. The trace alone can vanish
        # while both halves of the spectrum are still far from +/-1.
        done = (_norm(scaled-current) <= _SIGN_TOLERANCE*gain*norm).ravel()
        z[active[done]] = current[done]
        active = active[~done]
        if not active.size:
            break
        current = current[~done]
    failed = ~(abs(np.trace(z, axis1=1, axis2=2)) <= _TRACE_TOLERANCE)
    failed[active] = True
    return z, failed


def _admittance(coeffs, normal, tangent, step, chi, sign):
    """Select the outgoing subspace with (I +/- sign(Z))/2."""
    z, scale = _operator(coeffs, normal, tangent, step, chi)
    n = z.shape[-1]//2
    # An exact cutoff has no inverse. Keep such rays out of the batched
    # solves so that only they take the differential fallback.
    with np.errstate(divide='ignore', invalid='ignore'):
        inverse = _operator_inverse(coeffs, normal, tangent, step, chi, scale)
    failed = ~np.isfinite(inverse).all(axis=(1, 2))
    valid = ~failed
    if valid.any():
        z[valid], failed[valid] = _matrix_sign(
            z[valid]*_ROTATION, inverse[valid]*_ROTATION.conjugate())

    # Solve for W/U using the right block column of the outgoing projector.
    valid = ~failed
    y = np.broadcast_to(sign*np.eye(n, dtype=complex), (len(z), n, n)).copy()
    if valid.any():
        match = np.linalg.solve(z[valid, :n, n:].transpose(0, 2, 1),
                                z[valid, n:, n:].transpose(0, 2, 1) + sign*np.eye(n))
        y[valid] = scale[valid]*match.transpose(0, 2, 1)
    return y, failed


def _film(coeffs, normal, tangent, step, chi, length):
    """Compute C = coth(i k t Z/2) once for both polarizations.

    In the translated coordinate the two interfaces are parallel. Use
    the continued fraction of coth on a thin film, then double thickness
    with coth(2x) = (coth(x) + coth(x)^-1)/2 to avoid growing exponentials.
    """
    z, scale = _operator(coeffs, normal, tangent, step, chi)
    arg = 0.5j*length[:, None, None]*z
    steps = int(np.ceil(np.log2(max(1., np.max(_norm(arg))/0.045))))
    x = arg/(2**steps)
    inverse = np.linalg.inv(x)
    c = inverse + np.linalg.inv(3*inverse + x/5)
    for _ in range(steps):
        c = 0.5*(c + np.linalg.inv(c))
    return c, scale


def _film_match(film, top, bottom, rhs, epsilon):
    """Match (C-I) field_top = (C+I) field_bottom across the film."""
    c, scale = film
    n = top.shape[-1]
    upper = c - np.eye(2*n)
    lower = c + np.eye(2*n)
    # The derivative inside the film is scaled by epsilon for TM.
    derivative = upper[:, :, n:]*(epsilon/scale)
    matrix = np.empty_like(c)
    matrix[:, :, :n] = upper[:, :, :n] + derivative @ top
    matrix[:, :, n:] = -lower[:, :, :n] - lower[:, :, n:] @ (bottom*(epsilon/scale))
    field = np.linalg.solve(matrix, derivative @ rhs)[:, :n]
    return field, top @ field - rhs


def _facets(q, t, a, height):
    """Integrals of a plane wave and its slope-weighted counterpart.

    q is the Fourier order difference and t is the normal phase across
    the groove in turns. The phase common to both facets is restored later.
    """
    back = np.sinc(t - a*q)
    front = np.sinc(t + (1-a)*q)*np.where(q % 2, -1., 1.)
    return a*back + (1-a)*front, height*(front-back)


def _numpy(rays, contrast, selected, geometry, polarizations, coating, length):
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
            if coating is not None:
                film = _film(coeffs, normal, tangent, step, coating[block], length[block])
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
                if coating is None:
                    field = np.linalg.solve(top-y, rhs[:, :, None])
                    companion = y @ field
                else:
                    epsilon = 1 + coating[block, None, None] if pol else 1.
                    field, companion = _film_match(film, top, y, rhs[:, :, None], epsilon)
            except np.linalg.LinAlgError:
                failed[block] = True
                result[block] = 0.
                break
            u = field[:, :, 0] @ basis.T
            w = companion[:, :, 0] @ basis.T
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


def _wgpu_inputs(rays, selected, geometry):
    """Evaluate grazing diagonals and project both facets before FP32 rounding."""
    a, height, basis, (_, p) = geometry
    normal, tangent, step = rays.T
    x, beta2 = _diagonal(p, normal, tangent, step, 0.)
    diagonal = np.stack((x, beta2), axis=-1).astype(np.float32)
    # Project the incident wave and Green's identity onto the same real
    # basis. Only two real weights per wave and order cross the device bus.
    modes = np.arange(len(basis)) - len(basis)//2
    direction = np.sign(step)[:, None]
    weights = np.empty((len(rays), selected.shape[1]+1, len(p), 2), np.float32)
    f, s = _facets(direction*modes, (height*normal/abs(step))[:, None], a, height)
    weights[:, 0, :, 0] = f @ basis
    weights[:, 0, :, 1] = (-normal[:, None]*f - tangent[:, None]*s) @ basis
    for j, order in enumerate(selected.T, 1):
        shift = -order*step
        beta = np.sqrt(normal**2 - shift*(2*tangent+shift))
        q = -direction*(order[:, None]+modes)
        f, s = _facets(q, (height*beta/abs(step))[:, None], a, height)
        weight = beta[:, None]*f - (tangent+shift)[:, None]*s
        weights[:, j, :, 0] = (weight @ basis)/(2*beta[:, None])
        weights[:, j, :, 1] = (f @ basis)/(2*beta[:, None])
    return diagonal, weights


def _opencl(rays, contrast, selected, geometry, polarizations, coating, length,
            ucl, groupSize):
    real, cmplx = ucl.cl_precisionF, ucl.cl_precisionC
    a, height, basis, coeffs = geometry
    modes, n = basis.shape
    orders = selected.shape[1]
    size = np.dtype(cmplx).itemsize
    packed = n*(2*n+1)
    sweep = packed + 16*n + 16
    match = n*(n+1) + 2 + 2*n + 3*modes
    surfaces = 2*n*n
    kernel = 'get_amplitude_grating_blazed_reduced'
    compactMatch, saved = match, packed
    if coating is not None:
        kernel = 'get_amplitude_grating_blazed_coated'
        rays = np.column_stack((rays, length))
        contrast = np.column_stack((contrast, coating))
        # The film couples two sets of n boundary fields. In compact mode
        # the augmented system reuses the sign iteration's device scratch.
        system = 2*n*(2*n+1)
        match = packed + system + 2 + 2*n + 3*modes
        compactMatch = packed + (2*n+3) + 2*n + 3*modes
        saved = system
    dims = [np.int32(i) for i in (n, modes, orders, polarizations[0], len(polarizations))]
    blocks, projectedOrders = coeffs
    tolerance = _SIGN_TOLERANCE_FP32 if real == np.float32 else _SIGN_TOLERANCE
    constants = [real(v) for v in (a, height, np.linalg.norm(blocks[0]),
                                   _ROTATION.real, _ROTATION.imag, _TRACE_TOLERANCE,
                                   tolerance)]
    output = np.zeros((len(rays), len(polarizations), orders), dtype=cmplx)
    status = np.zeros(len(rays), np.int32)
    reply = ucl.run_parallel(
        kernel, dims + [np.int32(0)] + constants,
        [np.ascontiguousarray(rays, dtype=real),
         np.ascontiguousarray(contrast, dtype=cmplx),
         np.ascontiguousarray(selected, dtype=np.int32)],
        [np.ascontiguousarray(blocks, dtype=real),
         np.ascontiguousarray(projectedOrders, dtype=real),
         np.ascontiguousarray(basis, dtype=real)], [output, status], dimension=len(rays),
        workGroupSize=groupSize, workGroupSizeHint=n*n,
        scratchBytesPerPoint=surfaces*size,
        localMemoryBytes=max(sweep+packed, match)*size,
        localMemoryFallback=(dims + [np.int32(1)] + constants,
                             (surfaces+saved)*size, max(sweep, compactMatch)*size))
    if isinstance(reply[0], str) and reply[0] == 'ERROR':
        raise RuntimeError(reply[1])
    return reply[0].reshape(output.shape), reply[1] != 0


def solve_blazed(solver, truncation, angles, normal, tangent, step, contrast,
                 selected, polarizations, ucl, groupSize, coating, length):
    geometry = _geometry(solver, truncation, *angles)
    a, height = geometry[:2]
    rays = np.column_stack((normal, tangent, step))
    args = rays, contrast, selected, geometry, polarizations, coating, length
    if ucl is None:
        values, failed = _numpy(*args)
    elif hasattr(ucl, 'run_grating_blazed'):
        values, failed, _ = ucl.run_grating_blazed(
            *args, _ROTATION, _TRACE_TOLERANCE, _SIGN_TOLERANCE_FP32)
    else:
        values, failed = _opencl(*args, ucl, groupSize)
    shift = -selected*step[:, None]
    beta = np.sqrt(normal[:, None]**2 - shift*(2*tangent[:, None]+shift))
    phase = (height*(normal[:, None]+beta) - a*shift) / abs(step[:, None])
    return values*np.exp(1j*np.pi*phase)[:, None, :], failed

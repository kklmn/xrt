# -*- coding: utf-8 -*-
"""Reduced surface admittance for laminar and blazed gratings.

Center the land or the antiblaze facet to make the Fourier mask real and
symmetric. The explicit orders couple to one or two blocks of four auxiliary
fields. The semi-infinite laminar substrate shares its last two Newton
inverses between TE and TM. See grating_layers for finite layers and
grating_blazed for the C-method surface match.
"""

from functools import lru_cache
from itertools import combinations
from typing import NamedTuple

import numpy as np

from .grating_basis import groups, reduced_widths


# Minimum interval ratio for the initial Newton scale.
_MIN_RATIO = 20.

# Number of explicit orders and number of auxiliary fields.
_SIZES = {'4+4': (4, 4), '4+4+4': (4, 8), '8+4+4': (8, 8), '16+4+4': (16, 8)}
REDUCED_SOLVERS = (*_SIZES, 'auto')


class _Basis(NamedTuple):
    """Explicit and auxiliary dimensions of a single reduced projection."""

    count: int
    auxiliary: int = 8
    opposite: int = 0
    facet: bool = False
    predicted: bool = False

    @property
    def direct(self):
        return self.count-self.opposite

    @property
    def orders(self):
        return np.r_[-np.arange(self.direct), np.arange(1, self.opposite+1)]


def select_reduced_solver(solver, orders, truncation):
    """Validate coverage. Automatic widths are selected with the ray data."""
    highest = np.max(np.abs(orders), initial=0)
    minimum_basis = solver
    if solver == 'auto':
        minimum_basis = '8+4+4' if highest < 8 else '16+4+4'
    count, aux = _SIZES[minimum_basis]
    if highest >= count:
        raise ValueError(f'{minimum_basis} supports orders of magnitude 0 to {count-1}')
    minimum = max(count-1, (count+aux)//2)
    if truncation < minimum:
        raise ValueError(f'{solver} requires truncation >= {minimum}')
    return solver


@lru_cache(maxsize=16)
def _projection(solver, truncation, aspect, pivot=False):
    """Project the omitted harmonics once per groove shape and truncation."""
    spec = _Basis(*_SIZES[solver]) if isinstance(solver, str) else solver
    count, aux = spec.count, spec.auxiliary
    modes = np.arange(-truncation, truncation+1)
    physical = spec.orders
    omitted = modes[(modes > spec.opposite) | (modes <= -spec.direct)]
    # Expanded facet spectra use two sources at each edge of the window.
    # The laminar projection always starts at the incident quartet.
    sources = physical[:4]
    if spec.facet and spec.opposite:
        sources = np.array([1-spec.direct, 2-spec.direct, spec.opposite, spec.opposite-1])
    difference = omitted[:, None] - sources
    # The mixing denominator b_p^2 - b_j^2 is proportional to j-p
    # to first order in wavelength/period. Keep the full Fourier mask.
    land = aspect*np.sinc(aspect*(modes[:, None] - modes))
    first = aspect*np.sinc(aspect*difference)/difference
    rows = omitted + truncation
    if aux == 8:
        second = (land[np.ix_(rows, rows)] @ first)/difference
        first = np.column_stack((first, second))
    basis = np.zeros((len(modes), count+aux))
    basis[physical+truncation, np.arange(count)] = 1.
    basis[rows, count:] = np.linalg.qr(first)[0]
    if pivot and aux == 8:
        # At the mean-medium critical angle the term linear in the order
        # can dominate the auxiliary block. Put its best four-column pivot
        # last, where the inverse sweep starts. This is geometry-only.
        t = basis[:, count:]
        moment = t.T @ (modes[:, None]*t)
        groups = np.array(list(combinations(range(aux), 4)))
        blocks = moment[groups[:, :, None], groups[:, None, :]]
        last = groups[np.argmax(abs(np.linalg.det(blocks)))]
        order = np.r_[np.setdiff1d(np.arange(aux), last), last]
        basis[:, count:] = t[:, order]
    mask = basis.T @ land @ basis
    # For any diagonal matrix diag(b), its auxiliary block is a weighted
    # sum of these outer products. The physical rows contribute zero.
    auxiliary = basis[:, count:]
    weights = auxiliary[:, :, None]*auxiliary[:, None, :]
    return mask, weights.reshape(len(modes), -1), basis


@lru_cache(maxsize=16)
def _land_modes(truncation, aspect):
    """Share the land eigensystem across all reduced sizes."""
    modes = np.arange(-truncation, truncation+1)
    land = aspect*np.sinc(aspect*(modes[:, None] - modes))
    return np.linalg.eigh(land)


@lru_cache(maxsize=16)
def _tm_projection(solver, truncation, aspect, pivot=False):
    """Project the full permittivity inverse into the selected basis."""
    _, _, basis = _projection(solver, truncation, aspect, pivot)
    modes = np.arange(-truncation, truncation+1)
    eigenvalues, vectors = _land_modes(truncation, aspect)
    # X is diagonal with entries tangent + mode*step. Store the two
    # coefficients of vectors.T @ X @ basis alongside each eigenvalue.
    return np.column_stack((eigenvalues, vectors.T @ basis,
                            vectors.T @ (modes[:, None]*basis)))


def _transpose(a):
    # The matrices are complex symmetric. Use the unconjugated transpose.
    return a.swapaxes(-1, -2)


def _inverse(a):
    """Invert a symmetric matrix by eliminating trailing four-wave blocks."""
    if a.shape[-1] == 4:
        return np.linalg.inv(a)
    off = a[:, :4, 4:]
    lower = _inverse(a[:, 4:, 4:])
    w = off @ lower
    upper = np.linalg.inv(a[:, :4, :4] - w @ _transpose(off))
    cross = -upper @ w
    result = np.empty_like(a)
    result[:, :4, :4] = upper
    result[:, :4, 4:] = cross
    result[:, 4:, :4] = _transpose(cross)
    result[:, 4:, 4:] = lower - _transpose(w) @ cross
    return result


def _newton_scale(a, b2, mean):
    """Estimate the slowest wave without a ray-dependent eigensolve."""
    norm = np.linalg.norm(a, axis=(1, 2))
    low = np.min(abs(b2 + mean), axis=1)
    # An omitted slow order need not survive projection. Use the distance
    # from zero to the projected Gershgorin disks as a lower bound.
    distance = 2*abs(a.diagonal(axis1=1, axis2=2)) - abs(a).sum(axis=2)
    low = np.maximum(low, np.min(distance, axis=1))
    spread = np.divide(norm, low, out=np.zeros_like(norm), where=low > 0)
    ratio = np.maximum(_MIN_RATIO, np.cbrt(0.5*spread**2))
    v = (1+1j)*np.sqrt(norm/(2*ratio))
    gain = np.sqrt(2*np.sqrt(2*ratio)/(ratio+1))
    return v[:, None, None], gain[:, None, None]


def _sym(a):
    return 0.5*(a + _transpose(a))


def _initial_steps(h, metric, v, gain):
    """Two incremental Newton steps towards Z metric^-1 Z = H."""
    # Z0 metric^-1 commutes with H metric^-1 even for TM.
    w = np.eye(h.shape[-1]) if metric is None else metric
    z = 0.5*(v*w + h/v)
    inv = _inverse(z)
    c = _sym(h @ (inv if metric is None else inv @ w))/(2*gain)
    half = 0.5*gain*z
    z, delta = half+c, c-half
    delta = -0.5*_sym(delta @ (_inverse(z) @ delta))
    return z+delta, delta


def _tm_basis(rays, spectrum, n):
    """Tangential wave numbers in the land eigenbasis, shared by all layers."""
    if spectrum is None:
        return None
    return (rays[:, 3, None, None]*spectrum[:, 1:n+1] +
            rays[:, 4, None, None]*spectrum[:, n+1:])


def _admittance(d, b2, chi, mask, spectrum, g):
    """Outgoing TE and optional TM roots with four plus two inverse sweeps."""
    a = d + chi*mask
    v, gain = _newton_scale(a, b2, chi[:, 0]*mask[0, 0])
    y, dy = _initial_steps(a, None, v, gain)
    z = None
    if spectrum is not None:
        n = len(mask)
        w = np.eye(n) - (chi/(1+chi))*mask
        factors = chi*spectrum[:, :1]
        h = d + _transpose(g) @ ((factors/(1+factors))*g)
        z, dz = _initial_steps(h, w, v, gain)

    for _ in range(2):
        m = _inverse(y)
        dy = -0.5*_sym(dy @ (m @ dy))
        y += dy
        if z is not None:
            # Reuse the TE inverse and refine it by multiplication only.
            # The quadratic form differs from dz.T Z^-1 dz by
            # E.T Z^-1 E, with E = dz - Z P. All transposes are plain.
            p = (2*m - m @ (z @ m)) @ dz
            dz = -0.5*_sym(_transpose(p) @ (2*dz - z @ p))
            z += dz
    return y, z


def _match(y, normal, physical, vacuum, selected):
    """Match the physical waves after eliminating the auxiliary fields."""
    p = physical.shape[1]
    surface = y[:, :p, :p] + physical[:, :, None]*np.eye(p)
    surface -= y[:, :p, p:] @ _inverse(y[:, p:, p:] + vacuum) @ y[:, p:, :p]
    incident = np.zeros_like(physical)
    incident[:, 0] = 2*normal
    field = np.linalg.solve(surface, incident[:, :, None])[:, :, 0]
    field[:, 0] -= 1
    return np.take_along_axis(field, selected, axis=1)


def _numpy(rays, contrast, selected, spec, mask, weights, polarizations, spectrum):
    n = len(mask)
    count, aux = spec.count, spec.auxiliary
    center = len(weights)//2
    modes = np.arange(-center, center+1)
    physical = center + spec.orders
    result = np.empty((len(rays), len(polarizations), selected.shape[1]), complex)
    # Tile CPU temporaries only. Each live matrix costs n*n complex numbers
    # per ray, which becomes substantial for a full Monte Carlo beam.
    tile = max(1, (4*1024**2)//(n*n*np.dtype(complex).itemsize))
    for start in range(0, len(rays), tile):
        block = slice(start, start+tile)
        normal, linear, quadratic = rays[block, :3].T
        b2 = normal[:, None]**2 + modes*(linear[:, None] + modes*quadratic[:, None])
        b = np.sqrt(b2 + 0j)
        chi = contrast[block, None, None]
        d = np.zeros((len(normal), n, n))
        d[:, :count, :count] = b2[:, physical, None]*np.eye(count)
        d[:, count:, count:] = (b2 @ weights).reshape(-1, aux, aux)
        g = _tm_basis(rays[block], spectrum, n)
        y, z = _admittance(d, b2, chi, mask, spectrum, g)
        vacuum = (b @ weights).reshape(-1, aux, aux)
        match = normal, b[:, physical], vacuum, selected[block]
        if 0 in polarizations:
            result[block, 0] = _match(y, *match)
        if 1 in polarizations:
            result[block, -1] = _match(z, *match)
    return result


def _opencl(rays, contrast, selected, spec, mask, weights, polarizations, spectrum,
            ucl, groupSize):
    real, cmplx = ucl.cl_precisionF, ucl.cl_precisionC
    n = len(mask)
    # Keep the active increment and both sweep matrices local. On smaller
    # devices run_parallel can move the roots and spare increment to scratch.
    count, aux = spec.count, spec.auxiliary
    size = np.dtype(cmplx).itemsize
    fixed = 3*n*n + count + aux*aux + 16 + max(8*n, len(weights))
    extra = (3 if spectrum is not None else 1)*n*n
    # Form the incident diagonal before rounding the inputs to FP32.
    rays = np.column_stack((rays, rays[:, 0]**2 + contrast.real*mask[0, 0]))
    kernel = 'get_amplitude_grating_reduced_te'
    # ZMQ workers infer precision from the floating-point scalar.
    sizes = [np.int32(n), np.int32(count), np.int32(spec.direct), np.int32(len(weights)),
             np.int32(selected.shape[1])]
    scalars = [real(_MIN_RATIO)]
    shared = [np.ascontiguousarray(mask, dtype=real),
              np.ascontiguousarray(weights, dtype=real)]
    if spectrum is not None:
        kernel = 'get_amplitude_grating_reduced_sp'
        scalars.append(np.int32(len(polarizations)))
        shared.append(np.ascontiguousarray(spectrum, dtype=real))
    output = np.empty((len(rays), len(polarizations)*selected.shape[1]), dtype=cmplx)
    reply = ucl.run_parallel(
        kernel, sizes + [np.int32(0)] + scalars,
        [np.ascontiguousarray(rays, dtype=real),
         np.ascontiguousarray(contrast, dtype=cmplx),
         np.ascontiguousarray(selected, dtype=np.int32)],
        shared, [output], dimension=len(rays),
        workGroupSize=groupSize, workGroupSizeHint=n*n,
        scratchBytesPerPoint=size, localMemoryBytes=(fixed+extra)*size,
        localMemoryFallback=(sizes + [np.int32(1)] + scalars, extra*size, fixed*size))
    if isinstance(reply[0], str) and reply[0] == 'ERROR':
        raise RuntimeError(reply[1])
    return reply[0].reshape(len(rays), len(polarizations), -1)


def solve_reduced(solver, truncation, aspect, contrast, normal, tangent,
                  norm, signedStep, orders, polarizations, ucl, groupSize,
                  *, k, depth, thickness, coating, blazeAngles=None, autoTruncation=False):
    """Return flux-normalized amplitudes and the rays requiring RK45."""
    def evaluate(rows, device):
        # Individual numerical failures are checked after flux normalization.
        # Leave transport errors, bad inputs and kernel errors visible.
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            return _solve_reduced(
                solver, truncation, aspect, contrast[rows], normal[rows], tangent[rows],
                norm[rows], signedStep[rows], orders[rows], polarizations, device,
                groupSize, k[rows], depth, thickness,
                coating[rows] if coating is not None else None, blazeAngles, autoTruncation)

    def host(rows):
        try:
            return evaluate(rows, None)
        except np.linalg.LinAlgError:
            # A singular matrix aborts an entire NumPy batch. Subdivide only
            # on that exceptional path to identify the offending rays.
            if isinstance(rows, slice):
                rows = np.arange(len(orders))
            if len(rows) == 1:
                shape = (1, len(polarizations), orders.shape[1])
                return np.zeros(shape, complex), np.ones(1, bool)
            mid = len(rows)//2
            left, right = host(rows[:mid]), host(rows[mid:])
            return np.concatenate((left[0], right[0])), np.r_[left[1], right[1]]

    if ucl is None:
        return host(slice(None))
    result, retry = evaluate(slice(None), ucl)
    if blazeAngles is None and retry.any():
        # Recompute just the affected rays in double precision with the
        # same projection, including the flat and infinite-depth limits.
        failed = np.flatnonzero(retry)
        result[failed], retry[failed] = host(failed)
    return result, retry


def _basis_groups(solver, truncation, autoTruncation, aspect, blazeAngles,
                  normal, tangent, signedStep, harmonic, contrast, coating, active):
    """Yield one common projection for each set of active ray/order pairs."""
    if solver != 'auto':
        spec = _Basis(*_SIZES[solver])
        for _, rows, keep in groups(active, None):
            yield spec, truncation, rows, keep
        return

    # Orders outside the predictor's first eight beams need the original
    # one-sided 16-wave window. Do not impose it on unrelated rays.
    high = abs(harmonic) >= 8
    if high.any():
        for _, rows, keep in groups(active & high, None):
            yield _Basis(16), truncation, rows, keep
        active = active & ~high
    if not active.any():
        return

    strength = abs(contrast)
    if coating is not None:
        strength = np.maximum(strength, abs(coating))
    widths = reduced_widths(normal, tangent, abs(signedStep), harmonic,
                            strength, aspect, blazeAngles)
    # A user-specified parent range must leave room for both quartets.
    available = 2*truncation+1-8
    widths = np.minimum(widths, 4*(available//4))
    for count, rows, keep in groups(active, widths):
        opposite = count-max(8, count//2)
        facet = blazeAngles is not None
        spec = _Basis(int(count), opposite=int(opposite), facet=facet, predicted=True)
        # Limit mixing of open and evanescent modes near the sign split.
        parent = 19 if autoTruncation and facet and count == 28 else truncation
        yield spec, parent, rows, keep


def _orientations(batches, mirror):
    """Split a ray only if its requested orders need both orientations."""
    for spec, parent, rows, keep in batches:
        reflected = mirror[rows]
        if keep.shape[1] > 1:
            both = (keep & reflected).any(axis=1) & (keep & ~reflected).any(axis=1)
            if both.any():
                yield spec, parent, rows[both], keep[both] & reflected[both], -1.
                keep[both] &= ~reflected[both]
        yield spec, parent, rows, keep, np.where((keep & reflected).any(axis=1), -1., 1.)


def _solve_reduced(solver, truncation, aspect, contrast, normal, tangent,
                   norm, signedStep, orders, polarizations, ucl, groupSize,
                   k, depth, thickness, coating, blazeAngles, autoTruncation=False):
    # A film of the same material simply translates the whole grating.
    # Keep its phase shift, but skip propagation through an artificial interface.
    if thickness and not np.any(coating):
        thickness = 0.
    film = thickness if thickness and not np.array_equal(contrast, coating) else 0.
    if blazeAngles is not None:
        from .grating_blazed import solve_blazed
    harmonic = orders*np.sign(signedStep[:, None]).astype(int)
    shift = orders*signedStep[:, None]
    exitSquared = normal[:, None]**2 - shift*(2*tangent[:, None] + shift)
    # Conical incidence also requires a propagating ray before projection.
    raw = (norm*normal)[:, None]**2 - shift*(2*(norm*tangent)[:, None] + shift)
    reflecting = contrast != 0
    if film:
        reflecting |= coating != 0
    active = (exitSquared > 0) & (raw > 0) & reflecting[:, None]
    result = np.zeros((len(orders), len(polarizations), orders.shape[1]), complex)
    retry = np.zeros(len(orders), dtype=bool)

    # Reverse the Fourier indices for positive harmonics. Pair the specular
    # wave with the orders on the side of decreasing tangential wave number.
    mirror = (harmonic > 0) | ((harmonic == 0) & (tangent[:, None] < 0))
    batches = _basis_groups(solver, truncation, autoTruncation, aspect, blazeAngles,
                            normal, tangent, signedStep, harmonic, contrast,
                            coating if film else None, active)
    for spec, parent, rows, keep, direction in _orientations(batches, mirror):
        selected = np.where(keep, abs(harmonic[rows]), 0)
        step = direction*abs(signedStep[rows])
        coat = coating[rows] if film else None
        if blazeAngles is not None:
            values, failed = solve_blazed(
                spec, parent, blazeAngles, normal[rows], tangent[rows],
                step, contrast[rows], selected, polarizations, ucl, groupSize,
                coat, k[rows]*film if film else None)
            retry[rows] |= failed
        else:
            pivot = bool(np.isinf(depth))
            mask, weights, _ = _projection(spec, parent, aspect, pivot)
            spectrum = (_tm_projection(spec, parent, aspect, pivot)
                        if 1 in polarizations else None)
            # Form beta squared in grazing coordinates to preserve float32 precision.
            geometry = normal[rows], -2*tangent[rows]*step, -step**2
            layers = np.isfinite(depth) or film > 0
            if spectrum is not None or layers:
                geometry += (tangent[rows], step)
            rays = np.column_stack(geometry)
            args = rays, contrast[rows], selected, spec, mask, weights, polarizations, spectrum
            if layers:
                from .grating_layers import solve_layers
                values = solve_layers(*args, k[rows], depth, film, coat, ucl, groupSize)
            else:
                values = _numpy(*args) if ucl is None else _opencl(*args, ucl, groupSize)
        result[rows] += np.where(keep[:, None, :], values, 0.)

    # Restore xrt's groove origin and outgoing phase convention.
    if blazeAngles is None:
        result *= np.exp(1j*np.pi*aspect*harmonic)[:, None, :]
    if thickness:
        distance = k[:, None]*thickness
        phase = distance*(normal[:, None] + np.sqrt(np.maximum(exitSquared, 0.)))
        result *= np.exp(-1j*phase)[:, None, :]
    flux = np.sqrt(np.sqrt(np.maximum(exitSquared, 0.))/normal[:, None])
    result = np.conj(result)*flux[:, None, :]
    # Count each propagating order once. A bad matrix can give finite
    # amplitudes but reflect more power than was incident on the grating.
    if orders.shape[1] == 1:
        power = abs(result[:, :, 0])**2
    else:
        unique = np.unique(orders[0], return_index=True)[1]
        power = (abs(result[:, :, unique])**2).sum(axis=2)
    retry |= ~np.all(np.isfinite(power) & (power <= 1.00001), axis=1)
    result[retry] = 0.
    return result, retry

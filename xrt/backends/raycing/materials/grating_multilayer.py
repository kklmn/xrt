"""Symmetric Fourier solver for vertically stacked laminar gratings.

Heights increase from the substrate towards vacuum. The layer plan is shared
by NumPy and OpenCL. A group of slices ending in a nonzero repeat count is
one cell. Only its two surface reflections and transmission are needed.
"""
from bisect import bisect_right
from fractions import Fraction

import numpy as np

from .grating_basis import groups, stack_widths
from .grating_reduced import _land_modes, _transpose

# Keep a typed Taylor limit for ZMQ precision selection, older workers
# and the FP64 reference. The FP32 Padé kernel sets its own limit,
# which is unsafe for the Taylor expansion.
_SLICE_LIMIT = {np.float32: 1., np.float64: 0.3}


def material(value):
    if isinstance(value, str):
        from . import elemental
        cls = getattr(elemental, value, None)
        if not isinstance(cls, type) or not hasattr(cls, 'get_refractive_index'):
            raise ValueError(f'Unknown element {value!r}')
        value = cls()
    if value is not None and not hasattr(value, 'get_refractive_index'):
        raise TypeError('Expected an element symbol or a material')
    return value


def stack(layers):
    result = []
    for medium, width in layers:
        width = float(width)
        if not 0 < width < np.inf:
            raise ValueError('Layer thickness must be finite and positive')
        result.append((material(medium), width))
    return tuple(result)


def _height(value):
    # Remove roundoff from mm -> Å and keep coincident interfaces together
    # even after many repeats. No rounding to a fixed physical grid.
    return Fraction(format(value, '.14g'))


def _plan(grating, depth):
    """Merge the two sets of interfaces without expanding repeated cells."""
    materials = [None, grating.substrate]

    def column(layers, start, count):
        ends, ids = [], []
        period = 0
        for medium, width in layers:
            if medium not in materials:
                materials.append(medium)
            ids.append(materials.index(medium))
            period += _height(width)
            ends.append(period)
        return start, start + count*period, period, ends, ids

    crest = _height(depth)
    layers = grating.ridge
    groove_layers = layers if grating.preset in ('coated', 'checkerboard') else grating.groove
    ridge = column(layers, crest, grating.repeats[0])
    groove = column(groove_layers or (), 0, grating.repeats[1])
    boundaries = sorted(set((0, crest, ridge[1], groove[1])))

    def at(col, z, end):
        start, stop, period, ends, ids = col
        if z < start:
            return 1, end  # substrate beneath the ridge
        if z >= stop:
            return 0, end  # vacuum above the stack
        offset = (z-start) % period
        i = bisect_right(ends, offset)
        return ids[i], z + ends[i] - offset

    layers = []

    def cell(z, end, count):
        while z < end:
            a, top_a = at(ridge, z, end)
            b, top_b = at(groove, z, end)
            top = min(end, top_a, top_b)
            layers.append((float(top-z), a, b, int(count) if top == end else 0))
            z = top

    for start, end in zip(boundaries, boundaries[1:]):
        # In this region each column is either periodic or homogeneous.
        # For unequal periods use the smallest common supercell if it fits.
        period = None
        for lo, hi, p, _, _ in (ridge, groove):
            if lo <= start < hi:
                if period is None:
                    period = p
                else:
                    period *= (p/period).numerator
        count = (end-start)//period if period else 0
        if count > 1:
            cell(start, start+period, count)
            start += period*count
        cell(start, end, 1)
    return materials, layers, float(boundaries[-1]-crest)


def _join(top, bottom, eye):
    """Redheffer product of reciprocal scattering matrices (A, B, D).

    A and D reflect at the top and bottom. B transmits upwards, B.T downwards.
    Eliminate the two waves at the common interface.
    """
    a, b, c = top
    d, e, f = bottom
    inv = np.linalg.inv(eye - d @ c)
    t = b @ inv
    return (a + t @ d @ _transpose(b), t @ e,
            f + _transpose(e) @ c @ inv @ e)


def _load(cell, y, eye, transmission):
    """Eliminate the common face once for both outgoing fields."""
    a, b, c = cell
    down = np.linalg.solve(eye - c @ y, _transpose(b))
    if transmission is not None:
        transmission = transmission @ down
    return a + b @ (y @ down), transmission


def _slice(length, h, u, ref, eye):
    """Scattering of a homogeneous slice with Q² = U H and U = M^-1.

    In a common reference admittance r, the even and odd boundary fields
    decouple. Expand K = tan(x Q/2)/(x Q/2) for a thin slice, then double.
    Unlike a transfer matrix this never carries growing evanescent waves.
    """
    q2 = u @ h if u is not None else h
    norm = np.linalg.norm(q2, ord=np.inf, axis=(1, 2))
    limit = _SLICE_LIMIT[np.float64]
    steps = int(np.ceil(np.log2(max(1., np.max(length*np.sqrt(norm))/limit))))
    x = np.ldexp(length, -steps)[:, None, None]
    z = x*x*q2
    # Same seventh degree polynomial as mg_tangent in OpenCL. A thicker
    # starting slice reduces the number of matrix inversions and doublings.
    k = z*8.885707928780018e-8
    for c in (8.769843839288283e-7, 8.655503447170113e-6,
              8.542768959435626e-5, 17/20160, 1/120, 1/12):
        k = z @ k + c*z
    k += eye
    even = np.linalg.inv(eye - (0.5j*x/ref)*(h @ k))
    odd = np.linalg.inv(eye - (0.5j*x*ref)*(k @ u if u is not None else k))
    a, b = even - odd, even + odd - eye
    for _ in range(steps):
        t = b @ np.linalg.inv(eye - a @ a)
        a, b = a + t @ a @ b, t @ b
    return a, b, a


def _numpy(rays, chi, layers, selected, pols, mask, spectrum, support, transmit):
    n = len(mask)
    eye = np.eye(n)
    modes = np.arange(n) - n//2
    result = np.empty((len(rays), len(pols), selected.shape[1]), complex)
    tile = max(1, (4*1024**2)//(n*n*np.dtype(complex).itemsize))
    for start in range(0, len(rays), tile):
        block = slice(start, start+tile)
        normal, tangent, step, k = rays[block].T
        shift = step[:, None]*modes
        b2 = normal[:, None]**2 - shift*(2*tangent[:, None] + shift)
        beta = np.sqrt(b2+0j)[:, :, None]
        if support is None:
            substrate = chi[block, 1, None]
            sub = np.sqrt(b2+substrate)
            sub = np.where(sub.imag < 0, -sub, sub)
        ref = np.sqrt(np.max(abs(b2), axis=1) + np.max(abs(chi[block]), axis=1))
        ref = ref[:, None, None]
        d = eye*b2[:, :, None]
        for ipol, tm in enumerate(pols):
            if tm:
                eigen, vectors = spectrum
                g = vectors.T*(tangent[:, None] + shift)[:, None, :]
            if support is None:
                load = (sub/(1+substrate) if tm else sub)[:, :, None]
            else:
                load = support[block, ipol, 0, :, None]
            y = eye*((ref-load)/(ref+load))
            transmission = ((eye+y)*support[block, ipol, 1, :, None]
                            if transmit else None)
            cell = None
            for width, land, groove, repeat in layers:
                a = chi[block, land, None, None]
                b = chi[block, groove, None, None]
                if tm:
                    # Invert the two permittivity operators in the eigenbasis
                    # of the land mask before applying the tangential factors.
                    f = b + (a-b)*eigen[:, None]
                    h = d + _transpose(g) @ (f/(1+f)*g)
                    m = 1/(1+b) + (1/(1+a)-1/(1+b))*eigen[:, None]
                    u = vectors @ (vectors.T/m)
                else:
                    h = d + b*eye + (a-b)*mask
                    u = None
                slab = _slice(width*k, h, u, ref, eye)
                cell = slab if cell is None else _join(slab, cell, eye)
                while repeat:
                    if repeat & 1:
                        y, transmission = _load(cell, y, eye, transmission)
                    repeat >>= 1
                    cell = _join(cell, cell, eye) if repeat else None

            # Match the loaded stack to vacuum for illumination in order 0.
            lhs = (ref+beta)*eye + (beta-ref)*y
            field = np.linalg.solve(lhs, (2*normal[:, None]*eye[n//2])[:, :, None])
            if transmit:
                outgoing = (transmission @ field)[:, :, 0]
            else:
                outgoing = ((eye+y) @ field)[:, :, 0] - eye[n//2]
            result[block, ipol] = np.take_along_axis(outgoing, selected[block], axis=1)
    return result


def _opencl(rays, chi, layers, selected, pols, mask, spectrum, support, transmit,
            ucl, group_size):
    real, comp = ucl.cl_precisionF, ucl.cl_precisionC
    n = len(mask)
    normal, tangent, step, _ = rays.T
    chi = np.ascontiguousarray(chi, dtype=comp)
    contrast = np.max(abs(chi), axis=1)
    if real == np.float32:
        # Match the incident channel. Scaling to the outer evanescent
        # orders can drive the artificial interface reflections near unity.
        # The empirical floor keeps the match regular at grazing incidence.
        ref = np.maximum(normal, 0.5*np.sqrt(contrast))
    else:
        limit = (n//2)*step
        b2 = normal**2 - limit**2
        ref = np.sqrt(np.maximum(normal**2, abs(b2)+2*limit*abs(tangent)) + contrast)
    widths, *plan = zip(*layers)
    table = np.concatenate((spectrum[0], spectrum[1].ravel())) if spectrum else [0.]
    shape = (len(rays), len(pols), selected.shape[1])
    dims = [np.int32(v) for v in (n, len(layers), chi.shape[1], shape[2],
                                  pols[0], len(pols))]
    dims.extend([real(_SLICE_LIMIT[real]), np.int32(support is not None), np.int32(transmit)])
    if support is None:
        support = np.zeros(len(rays), dtype=comp)
    size = np.dtype(comp).itemsize
    workspace = ((10+transmit)*n*n + 3*n)*size
    reply = ucl.run_parallel(
        'get_amplitude_grating_multilayer', dims + [np.int32(0)],
        [np.ascontiguousarray(np.column_stack((rays, ref)), dtype=real),
         chi,
         np.ascontiguousarray(selected, dtype=np.int32),
         np.ascontiguousarray(support, dtype=comp)],
        [np.asarray(widths, dtype=real), np.ascontiguousarray(np.transpose(plan), dtype=np.int32),
         np.ascontiguousarray(mask, dtype=real), np.asarray(table, dtype=real)],
        [np.empty(shape, dtype=comp)], dimension=len(rays),
        workGroupSize=group_size, workGroupSizeHint=n*n,
        scratchBytesPerPoint=size, localMemoryBytes=workspace,
        localMemoryFallback=(dims + [np.int32(1)], workspace, size))
    if isinstance(reply[0], str) and reply[0] == 'ERROR':
        raise RuntimeError(reply[1])
    return reply[0].reshape(shape)


def solve(grating, energy, k, normal, tangent, density, orders, aspect, depth, pols, ucl):
    from .grating import MultilayerGrating
    if isinstance(grating, MultilayerGrating):
        materials, layers, height = _plan(grating, depth)
    else:
        # One conformal coating on a finite laminar relief.
        from .grating_layers import _layers
        height = grating.cThickness
        materials = [None, grating.substrate, grating.coating]
        layers = [(width, int(land), int(groove), 1)
                  for width, land, groove in _layers(depth, height, 1, 2)]
    chi = np.zeros((len(k), len(materials)), complex)
    for j, medium in enumerate(materials[1:], 1):
        chi[:, j] = np.conj(medium.get_refractive_index(energy))**2 - 1
    norm = np.hypot(normal, tangent)
    step = 2*np.pi*1e-7*abs(density)/k
    harmonic = orders*np.sign(density[:, None]).astype(int)
    shift = harmonic*step[:, None]
    raw = normal[:, None]**2 - shift*(2*tangent[:, None] + shift)
    z, x = abs(normal)/norm, tangent/norm
    exit2 = z[:, None]**2 - shift*(2*x[:, None] + shift)
    active = (exit2 > 0) & (raw > 0)
    out = np.zeros((len(k), len(pols), orders.shape[1]), complex)
    if not active.any():
        return out

    rays = np.column_stack((z, x, step, k))
    transmit = grating.geom == 'transmitted'
    widths = None
    if (isinstance(grating, MultilayerGrating)
            and grating._truncation is None and grating.preset != 'custom'
            and len(grating.ridge) == 2):
        # _plan merges repeated materials, including vacuum and substrate.
        (bottom, b), (top, t) = grating.ridge
        lossless = (chi.imag == 0).all(axis=1)
        widths = stack_widths(z, x, step, harmonic, k, aspect,
                              chi[:, materials.index(bottom)], chi[:, materials.index(top)],
                              b, t, grating.nPairs, grating.preset == 'etched', transmit,
                              lossless[:, None])
        if lossless.any():
            widths[lossless] = widths[lossless].max(axis=1, keepdims=True)

    for width, rows, keep in groups(active, widths):
        n = grating.truncation if width is None else int(width)
        modes = np.arange(-n, n+1)
        mask = aspect*np.sinc(aspect*(modes[:, None]-modes))
        spectrum = _land_modes(n, aspect) if 1 in pols else None
        support = None
        if np.isfinite(grating.substThickness):
            from .zone_plate import _support
            offset = step[rows, None]*modes
            beta = np.sqrt(z[rows, None]**2-offset*(2*x[rows, None]+offset)+0j)
            support = _support(beta, chi[rows, 1], k[rows]*grating.substThickness, pols)
        selected = n+np.where(keep, harmonic[rows], 0)
        args = rays[rows], chi[rows], layers, selected, pols, mask, spectrum, support, transmit
        if ucl is None:
            fields = _numpy(*args)
        else:
            fields = _opencl(*args, ucl, grating.openCLWorkGroupSize)
        out[rows] += np.where(keep[:, None, :], fields, 0.)
    if not np.isfinite(out).all():
        raise FloatingPointError('Nonfinite multilayer grating amplitude')
    # Restore the same groove origin, reference plane and flux as Grating.
    beta = np.sqrt(np.maximum(exit2, 0.))
    phase = np.pi*aspect*harmonic
    if transmit:
        phase -= (k*z*(height+depth+grating.substThickness))[:, None]
    else:
        phase -= (k*height)[:, None]*(z[:, None]+beta)
    factor = np.exp(1j*phase)*np.sqrt(beta/z[:, None])
    out *= np.where(active, factor, 0.)[:, None, :]
    return out if transmit else np.conj(out)

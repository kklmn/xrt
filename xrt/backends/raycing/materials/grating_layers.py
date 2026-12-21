"""Finite laminar layers, ordered from the substrate towards vacuum.

Depth and coating thickness are vertical distances in angstroms. Each
layer uses the same projected land mask. The two material contrasts change
at the groove bottom, the land crest and their translated copies.
"""

import numpy as np

from .grating_reduced import _MIN_RATIO, _admittance, _match, _tm_basis, _transpose


def _propagate(length, m, h, y):
    """Transform the admittance y below one uniform layer to its top.

    With Q² = M^-1 H and x = k times layer thickness, the two symmetric
    matrices are A = i M Q cot(x Q) and E = -i M Q tan(x Q / 2).
    Start with their series at small x, then eliminate the interface
    between two identical layers at each doubling. This avoids growing
    exponentials even for optically thick layers.
    """
    q2 = np.linalg.solve(m, h) if m is not None else h
    norm = np.linalg.norm(q2, ord=np.inf, axis=(1, 2))
    steps = int(np.ceil(np.log2(max(1., np.max(length*np.sqrt(norm)) / 0.025))))
    x = np.ldexp(length, -steps)[:, None, None]
    x2 = x*x
    h2 = h @ q2
    h3 = h2 @ q2
    if m is None:
        m = np.eye(h.shape[-1])
    a = 1j/x*(m - x2*(h/3 + x2*(h2/45 + x2*(2/945)*h3)))
    e = -0.5j*x*(h + x2*(h2/12 + x2*h3/120))
    for _ in range(steps):
        e = 2*e - e @ np.linalg.solve(a, e)
        e = 0.5*(e + _transpose(e))
        a = 0.5*(a + e)
    return y + 2*e - (y+e) @ np.linalg.solve(a+y, y+e)


def _layers(depth, thickness, substrate, coating):
    """Yield (thickness, land contrast, groove contrast) from bottom to top."""
    if np.isfinite(depth):
        if thickness and depth:
            yield min(depth, thickness), substrate, coating
        if depth > thickness:
            yield depth-thickness, substrate, 0.
        elif thickness > depth:
            yield thickness-depth, coating, coating
    if thickness and depth:
        yield min(depth, thickness), coating, 0.


def _numpy(rays, contrast, selected, spec, mask, weights, polarizations, spectrum,
           k, depth, thickness, coating):
    n = len(mask)
    count, aux = spec.count, spec.auxiliary
    eye = np.eye(n)
    center = len(weights)//2
    modes = np.arange(-center, center+1)
    physical = center + spec.orders
    result = np.empty((len(rays), len(polarizations), selected.shape[1]), complex)
    tile = max(1, (4*1024**2)//(n*n*np.dtype(complex).itemsize))
    for start in range(0, len(rays), tile):
        block = slice(start, start+tile)
        normal, linear, quadratic = rays[block, :3].T
        b2 = normal[:, None]**2 + modes*(linear[:, None] + modes*quadratic[:, None])
        b = np.sqrt(b2+0j)
        chi = contrast[block, None, None]
        coat = coating[block, None, None] if thickness else None
        d = np.zeros((len(normal), n, n))
        d[:, :count, :count] = b2[:, physical, None]*np.eye(count)
        d[:, count:, count:] = (b2 @ weights).reshape(-1, aux, aux)
        g = _tm_basis(rays[block], spectrum, n)
        if np.isinf(depth):
            base, base_tm = _admittance(d, b2, chi, mask, spectrum, g)
        else:
            sub = np.sqrt(b2 + chi[:, 0])
            sub = np.where(sub.imag < 0, -sub, sub)
            base = np.zeros_like(d, dtype=complex)
            base[:, :count, :count] = sub[:, physical, None]*np.eye(count)
            base[:, count:, count:] = (sub @ weights).reshape(-1, aux, aux)
        vacuum = (b @ weights).reshape(-1, aux, aux)
        for ipol, tm in enumerate(polarizations):
            y = base
            if tm:
                y = base_tm if np.isinf(depth) else base/(1+chi)
            for width, land, groove in _layers(depth, thickness, chi, coat):
                delta = land-groove
                if tm:
                    # Invert the full permittivity before projecting it.
                    factors = groove + delta*spectrum[:, :1]
                    h = d + _transpose(g) @ ((factors/(1+factors))*g)
                    m = eye/(1+groove) + (1/(1+land)-1/(1+groove))*mask
                else:
                    h = d + groove*eye + delta*mask
                    m = None
                y = _propagate(k[block]*width, m, h, y)
            result[block, ipol] = _match(y, normal, b[:, physical], vacuum, selected[block])
    return result


def solve_layers(rays, contrast, selected, spec, mask, weights, polarizations, spectrum,
                 k, depth, thickness, coating, ucl, groupSize):
    if ucl is None:
        return _numpy(rays, contrast, selected, spec, mask, weights, polarizations,
                      spectrum, k, depth, thickness, coating)

    real, cmplx = ucl.cl_precisionF, ucl.cl_precisionC
    n, modes, count = len(mask), len(weights), spec.count
    size = np.dtype(cmplx).itemsize
    # The compact layout moves A and the incident load to device scratch.
    # Three matrices remain local for the symmetric block sweeps.
    fixed = 3*n*n + count + (n-count)**2 + 16 + max(8*n, modes)
    dims = [np.int32(v) for v in (n, count, spec.direct, modes, selected.shape[1],
                                  polarizations[0], len(polarizations),
                                  8 if spec.predicted else 6)]
    params = [real(depth), real(thickness), real(_MIN_RATIO)]
    # A coated half-space initializes both loads before film propagation.
    coupled = int(np.isinf(depth) and spectrum is not None)
    geometry = (rays, k)
    if np.isinf(depth):
        geometry += (rays[:, 0]**2 + contrast.real*mask[0, 0],)
    materials = contrast if coating is None else np.column_stack((contrast, coating))
    output = np.empty((len(rays), len(polarizations), selected.shape[1]), dtype=cmplx)
    reply = ucl.run_parallel(
        'get_amplitude_grating_layers', dims + [np.int32(0)] + params,
        [np.ascontiguousarray(np.column_stack(geometry), dtype=real),
         np.ascontiguousarray(materials, dtype=cmplx),
         np.ascontiguousarray(selected, dtype=np.int32)],
        [np.ascontiguousarray(a, dtype=real) for a in
         (mask, weights, spectrum if spectrum is not None else [0.])],
        [output], dimension=len(rays), workGroupSize=groupSize, workGroupSizeHint=n*n,
        # Both layouts have a scratch argument. Only the compact one uses it.
        scratchBytesPerPoint=size, localMemoryBytes=(fixed+(2+coupled)*n*n)*size,
        localMemoryFallback=(dims + [np.int32(1)] + params,
                             (2+coupled)*n*n*size, fixed*size))
    if isinstance(reply[0], str) and reply[0] == 'ERROR':
        raise RuntimeError(reply[1])
    return reply[0].reshape(output.shape)

"""Diffraction from a single binary layer on an optional uniform support.

Use the full symmetric Fourier slab as the reference. At normal incidence
the reduced solver pairs opposite orders. For a diverging beam it keeps
the two signs separate and projects each tail onto four auxiliary fields.
Both solvers match the two faces of the slab.
All internal lengths are in angstroms.
"""
from functools import lru_cache

import numpy as np

from .grating_multilayer import _SLICE_LIMIT, _slice, _wgpu_waves
from .grating_reduced import _SIZES, _land_modes, _transpose


@lru_cache(maxsize=16)
def _paired_basis(n, aspect, count):
    """Return the normal-incidence modes and the even and odd land masks.

    Unit cosine waves are (|j> + |-j>)/sqrt(2), except for the incident
    wave |0>. A transverse derivative maps a cosine to a sine. Consequently
    TM needs the odd mask between its two derivatives, even though the
    incident and outgoing fields are both even.
    """
    j = np.arange(n+1)
    difference = aspect*np.sinc(aspect*(j[:, None]-j))
    total = aspect*np.sinc(aspect*(j[:, None]+j))
    even, odd = difference + total, difference - total
    even[0, :] *= np.sqrt(0.5)
    even[:, 0] *= np.sqrt(0.5)
    if not count:
        return j, even, odd

    # As in grating_reduced._projection, use the first four source waves.
    # At normal incidence the detuning is proportional to j²-p². Keep
    # both the direct coupling (thin slab) and the detuned response.
    tail = j[count:, None]
    coupling = even[count:, :4]
    response = coupling/(tail**2 - j[:4]**2)
    basis = np.linalg.qr(np.column_stack((coupling, response)))[0]
    # Rotate only the auxiliary block so that the projected vacuum
    # operator is diagonal. The explicit orders stay pure Fourier waves.
    square, rotation = np.linalg.eigh(basis.T @ (tail**2*basis))
    modes = np.r_[j[:count], np.sqrt(square)]
    cosine = np.eye(n+1, len(modes))
    cosine[count:, count:] = basis @ rotation
    # The normalized derivatives form an orthonormal odd basis. Column
    # zero is a dummy since the derivative of a constant vanishes.
    sine = j[:, None]*cosine/np.maximum(modes, 1.)
    return modes, cosine.T @ even @ cosine, sine.T @ odd @ sine


@lru_cache(maxsize=16)
def _paired_spectrum(n, aspect, count):
    _, even, odd = _paired_basis(n, aspect, count)
    return np.linalg.eigh(even), np.linalg.eigh(odd)


@lru_cache(maxsize=16)
def _signed_basis(n, aspect, count):
    """Keep orders -(count-1)..(count-1) and four fields on each side.

    For a tilted ray the vacuum diagonal contains both j² and j. The
    linear term splits opposite orders. Construct the positive tail from
    the coupling to orders 0 and 1 and its first transverse derivatives.
    Reflect this subspace to obtain an independent negative tail.
    """
    j = np.arange(count, n+1, dtype=float)[:, None]
    coupling = aspect*np.sinc(aspect*(j - np.arange(2)))
    basis = np.linalg.qr(np.column_stack((coupling, j*coupling)))[0]
    # Diagonalize j² within the tail. Use the signed square roots as
    # effective frequencies in the tilt term, TM operators and support.
    square, rotation = np.linalg.eigh(basis.T @ (j*j*basis))
    tail = basis @ rotation
    freq = np.sqrt(square)
    modes = np.r_[-freq[::-1], np.arange(1-count, count), freq]
    projection = np.zeros((2*n+1, len(modes)))
    projection[:len(j), :4] = tail[::-1, ::-1]
    projection[-len(j):, -4:] = tail
    projection[len(j):-len(j), 4:-4] = np.eye(2*count-1)
    orders = np.arange(-n, n+1)
    land = aspect*np.sinc(aspect*(orders[:, None]-orders))
    mask = projection.T @ land @ projection
    return modes, mask, np.linalg.eigh(mask)


def _basis_sizes(solver, n, highest, rays, chi, depth):
    """Select the basis from the geometry of each ray.

    -1 denotes the full slab, 0 exact pairs. A positive count denotes
    compressed pairs and a count below -1 keeps both signs independently.
    """
    count = np.full(len(rays), -1, dtype=int)
    if solver is None:
        return count
    normal, tangent, step, k = rays.T
    paired = abs(tangent) <= np.finfo(float).eps
    count[paired] = 0
    phase = 0.5*k*depth*abs(chi)
    if solver == 'auto':
        # The perturbative tail loses accuracy as the material phase
        # increases. Use a larger basis, then exact pairs for thick zones
        # or when the retained Fourier range reaches a Rayleigh cutoff.
        propagating = paired & (n*step < 1)
        for size, limit in ((16, 2*np.pi), (8, np.pi)):
            if highest < size and n+1 > size+8:
                count[propagating & (phase <= limit)] = size
    else:
        size, aux = _SIZES[solver]
        if highest >= size:
            raise ValueError(f'{solver} supports orders of magnitude 0 to {size-1}')
        if n+1 > size+aux:
            count[paired] = size

    # Retain at least 0 and ±1. Increase the explicit band with truncation
    # up to eight magnitudes, always including every requested order.
    if solver == 'auto':
        size = max(2, highest+1, min(8, (n+1)//4))
    if size+4 <= n and np.any(~paired):
        # Bound the spread of vacuum phases across both omitted tails.
        # Four fields per side are an approximation. Restrict them to weak
        # material phases, a narrow phase spread and propagating orders
        # well away from cutoff. Outside that range keep the full slab.
        outer = abs(tangent)+n*step
        inner = np.maximum(0., size*step-abs(tangent))
        low = np.sqrt(np.maximum(0., 1.-outer**2))
        high = np.sqrt(1.-np.minimum(1., inner)**2)
        span = k*depth*(high-low)
        eligible = (~paired & (outer < 0.5) & (span <= 8.) &
                    (phase <= normal*np.pi/2))
        count[eligible] = -size
    return count


def _support(beta, chi, length, pols):
    """Admittance seen by the zones and exit/entrance field of the support.

    A forward and a reflected wave in a uniform membrane give this scalar
    Fresnel match. The rear half-space is vacuum. Only decaying exponentials
    occur, including for evanescent harmonics.
    """
    q = np.sqrt(beta**2 + chi[:, None])
    q = np.where(q.imag < 0, -q, q)
    if length is None:  # outgoing waves in a semi-infinite support
        return np.stack([np.stack((q/(1+chi[:, None]) if tm else q,
                                   np.zeros_like(q)), axis=1) for tm in pols], axis=1)
    phase = 1j*length[:, None]*q
    p = np.exp(phase)
    odd = -0.5*np.expm1(2*phase)
    even = 1-odd
    result = []
    for tm in pols:
        eps = (1+chi[:, None]) if tm else 1.
        y = q/eps
        ratio = np.divide(odd, y, out=-1j*length[:, None]*eps*np.ones_like(q),
                          where=y != 0)
        den = even + beta*ratio
        result.append(np.stack(((beta*even + y*odd)/den, p/den), axis=1))
    return np.stack(result, axis=1)


def _carrier(rays, chi, depth, truncation, real, signed=False):
    """Separate the vacuum phase before converting any ray data to FP32.

    The spectrum of the land mask lies in [0, 1]. Bound the spectral
    norm of L = U H / normal² - I for both polarizations, then choose
    the degree of sqrt(I + L) and the scaling of the exponential.
    A zero degree requests the general scattering solver instead.
    """
    normal, tangent, step, k = rays.T
    shift = truncation*step
    delta = abs(chi)
    # In TM both ||U-I|| and ||I-epsilon^-1|| are <= delta/(1-delta).
    contrast = delta/np.maximum(1-delta, 0.5)
    h = shift*(2*abs(tangent)+shift) + contrast*np.maximum(
        1., (abs(tangent)+shift)**2)
    bound = (1+contrast)*h/normal**2 + contrast
    phase = k*depth*normal
    if real == np.float32:
        # For b = bound <= 1/4, ||sqrt(I+L)-I|| <= b/(1+sqrt(1-b)).
        # Scaling by 2*phase*b keeps the degree-six argument below 0.268.
        small = bound <= 0.25
        scaling = 2
    else:
        small = bound <= (0.125 if signed else 0.0625)
        scaling = 8
    scale = np.maximum(bound[small], np.finfo(float).tiny)
    degree = np.zeros_like(phase)
    degree[small] = np.ceil(np.log(np.finfo(real).eps)/np.log(scale))
    steps = np.ceil(np.log2(np.maximum(1., scaling*phase*bound)))
    return np.column_stack((np.cos(phase), np.sin(phase), degree, steps))


def _forward(h, du, z, m, phase, length, degree, steps):
    """Return the admittance Y and forward propagator P near normal incidence.

    h = H - z² I and du = U - I. Form the small difference Q/z - I
    directly, without subtracting nearly equal propagation constants.
    """
    eye = np.eye(h.shape[-1])
    residual = h/(z*z) if du is None else du + (h+du @ h)/(z*z)
    term = root = 0.5*residual
    for j in range(2, degree+1):
        term = ((1.5-j)/j)*(term @ residual)
        root = root + term
    y = z*(eye+root)
    if m is not None:
        y = m @ y

    # Propagate exp(i k h (Q - z I)) - I by repeated doubling.
    arg = 1j*np.ldexp(length, -steps)[:, None, None]*root
    term = diff = arg
    for j in range(2, 11):
        term = (term @ arg)/j
        diff = diff + term
    for _ in range(steps):
        diff = 2*diff + diff @ diff
    return y, phase[:, None, None]*(eye+diff)


def _match(a, b, beta, load, source, ref, reflect, center):
    """Eliminate the upward wave at the bottom, then illuminate order 0.

    With forward modes (a, b) = (Y, P). For the general scattering
    representation they are reflection and transmission in reference
    admittance ref. Both include all internal reflections.
    """
    eye = np.eye(a.shape[-1])
    if ref is None:
        up = np.linalg.solve(load*eye + a, (a-load*eye) @ b)
        back = b @ up
        lhs = beta*eye + a + (beta*eye-a) @ back
        field = eye+back if reflect else b+up
    else:
        up = np.linalg.solve((load+ref)*eye + (load-ref)*a, (ref-load)*b)
        back = a+b @ up
        lhs = (beta+ref)*eye + (beta-ref)*back
        field = eye+back if reflect else b+up+a @ up
    result = (field @ np.linalg.solve(lhs, source))[:, :, 0]
    if reflect:
        result[:, center] -= 1
    return result


def _numpy(rays, chi, depth, selected, pols, modes, center, mask, spectrum,
           carrier, support, reflect):
    n = len(mask)
    eye = np.eye(n)
    result = np.empty((len(rays), len(pols), selected.shape[1]), complex)
    # Several powers and interface matrices are live simultaneously.
    tile = max(1, (128*1024)//(n*n*np.dtype(complex).itemsize))
    for forward in (True, False):
        rows = np.flatnonzero((carrier[:, 2] > 0) == forward)
        for start in range(0, len(rows), tile):
            ix = rows[start:start+tile]
            normal, tangent, step, k = rays[ix].T
            shift = step[:, None]*modes
            delta = -shift*(2*tangent[:, None]+shift)
            z = normal[:, None, None]
            beta = np.sqrt(z*z+delta[:, :, None]+0j)
            value = chi[ix, None, None]
            source = 2*z*eye[:, center:center+1]
            for ipol, tm in enumerate(pols):
                h = delta[:, :, None]*eye
                if tm:
                    (eigen, vectors), (deriv_eigen, deriv_vectors) = spectrum
                    g = deriv_vectors.T*(tangent[:, None]+shift)[:, None, :]
                    f = value*deriv_eigen[:, None]
                    h = h + _transpose(g) @ ((f/(1+f))*g)
                    f = value*eigen[:, None]
                    du = vectors @ ((f/(1+value-f))*vectors.T)
                    m = eye - (value/(1+value))*mask
                else:
                    h = h + value*mask
                    du = m = None
                if forward:
                    ref = None
                    c, s, degree, steps = carrier[ix].T
                    a, b = _forward(h, du, z, m, c+1j*s, k*depth*normal,
                                    int(degree.max()), int(steps.max()))
                else:
                    # Near cutoffs retain the evanescent modes by scattering
                    # matrix doubling, using the same finite-slice primitive.
                    ref = np.sqrt(abs(beta).max(axis=1, keepdims=True)**2 + abs(value))
                    u = eye+du if tm else None
                    a, b, _ = _slice(k*depth, h+z*z*eye, u, ref, eye)
                load = beta if support is None else support[ix, ipol, 0, :, None]
                out = _match(a, b, beta, load, source, ref, reflect, center)
                if support is not None and not reflect:
                    out *= support[ix, ipol, 1]
                result[ix, ipol] = np.take_along_axis(out, selected[ix], axis=1)
    return result


def _wgpu_inputs(rays, chi, depth, modes, carrier, support, pols, reflect):
    """Pack the propagation phase and cutoff-sensitive differences in FP64."""
    normal, tangent, step, k = rays.T
    ref = np.maximum(normal, 0.5*np.sqrt(abs(chi)))
    c, s, degree, steps = carrier.T
    scaled = np.ldexp(k*depth*normal, -steps.astype(int))
    params = np.column_stack((chi.real, chi.imag, c, s, normal, k*depth,
                              ref, scaled, degree, steps,
                              np.full(len(k), pols[0]), np.full(len(k), reflect)))

    beta2, waves = _wgpu_waves(normal, tangent, step, modes)
    beta = np.sqrt(beta2+0j)
    # Load, exit factor and forward reflection of the support. Compute
    # beta-load before conversion even for nearly transparent membranes.
    boundary = np.empty((len(rays), len(pols), 3, len(modes)), np.complex64)
    if support is None:
        boundary[:, :, 0] = beta[:, None, :]
        boundary[:, :, 1] = 1.
        boundary[:, :, 2] = 0.
    else:
        boundary[:, :, :2] = support
        load = support[:, :, 0]
        d = beta[:, None, :]
        boundary[:, :, 2] = 0.
        np.divide(d-load, d+load, where=degree[:, None, None] > 0,
                  out=boundary[:, :, 2])
    return params.astype(np.float32), waves, boundary


def _opencl(rays, chi, depth, selected, pols, modes, center, mask, spectrum,
            carrier, support, reflect, ucl, group_size):
    real, comp = ucl.cl_precisionF, ucl.cl_precisionC
    n = len(mask)
    normal, tangent, step, _ = rays.T
    if real == np.float32:
        # Match the incident mode, with the same grazing-incidence floor
        # as the multilayer Padé slab. The forward path ignores this value.
        ref = np.maximum(normal, 0.5*np.sqrt(abs(chi)))
    else:
        limit = modes[-1]*step
        ref = np.sqrt(np.maximum(normal**2, abs(normal**2-limit**2) +
                                 2*limit*abs(tangent)) + abs(chi))
    rays = np.column_stack((rays, ref, carrier))
    table = [0.]
    if spectrum:
        # In the full Fourier basis both operators share one eigensystem.
        blocks = spectrum[:1] if center else spectrum
        table = np.concatenate([a.ravel() for block in blocks for a in block])
    shape = (len(rays), len(pols), selected.shape[1])
    kernel = 'get_amplitude_zone_plate'
    dims = [np.int32(n), real(depth), np.int32(shape[2]), np.int32(pols[0]),
            np.int32(len(pols)), real(_SLICE_LIMIT[real]), np.int32(support is not None),
            np.int32(reflect), np.int32(center)]
    if support is None:
        support = np.zeros(len(rays), dtype=comp)
    size = np.dtype(comp).itemsize
    workspace = (6*n*n + 3*n)*size
    reply = ucl.run_parallel(
        kernel, dims + [np.int32(0)],
        [np.ascontiguousarray(rays, dtype=real),
         np.ascontiguousarray(chi, dtype=comp),
         np.ascontiguousarray(selected, dtype=np.int32),
         np.ascontiguousarray(support, dtype=comp)],
        [np.ascontiguousarray(mask, dtype=real), np.asarray(table, dtype=real),
         np.ascontiguousarray(modes, dtype=real)],
        [np.empty(shape, dtype=comp)], dimension=len(rays),
        workGroupSize=group_size, workGroupSizeHint=n*n,
        scratchBytesPerPoint=size, localMemoryBytes=workspace,
        localMemoryFallback=(dims + [np.int32(1)], workspace, size))
    if isinstance(reply[0], str) and reply[0] == 'ERROR':
        raise RuntimeError(reply[1])
    return reply[0].reshape(shape)


def solve(plate, energy, k, normal, tangent, density, orders, aspect, depth, pols, ucl):
    """Solve one local period per ray and return only the requested orders."""
    n = plate.truncation
    norm = np.hypot(normal, tangent)
    z, x = abs(normal)/norm, tangent/norm
    step = 2*np.pi*1e-7*abs(density)/k
    harmonic = np.where(density[:, None] < 0, -orders, orders)
    shift = harmonic*step[:, None]
    raw = normal[:, None]**2 - shift*(2*tangent[:, None] + shift)
    exit2 = z[:, None]**2 - shift*(2*x[:, None] + shift)
    active = (exit2 > 0) & (raw > 0)
    out = np.zeros((len(k), len(pols), orders.shape[1]), complex)
    rows = np.flatnonzero(active.any(axis=1))
    if not rows.size:
        return out

    def contrast(medium):
        chi = np.conj(medium.get_refractive_index(energy))**2 - 1
        return np.broadcast_to(chi, k.shape)[rows]

    reflect = plate.geom == 'reflected'
    # A freestanding laminar relief has solid lands made of the substrate.
    # A zone plate instead patterns the coating and centers each stripe.
    centered = plate.kind == 'FZP'
    chi = contrast(plate.coating if centered else plate.substrate)
    rays = np.column_stack((z, x, step, k))[rows]
    thickness = plate.substThickness
    substrate = contrast(plate.substrate) if thickness else None

    def support_at(ix, modes):
        if substrate is None:
            return None
        normal, tangent, spacing, wave = rays[ix].T
        offset = spacing[:, None]*modes
        beta = np.sqrt(normal[:, None]**2-offset*(2*tangent[:, None]+offset)+0j)
        length = None if np.isinf(thickness) else wave*thickness
        return _support(beta, substrate[ix], length, pols)

    # Exact specular limit for zero relief or vacuum stripes.
    empty = (depth == 0) | (chi == 0)
    if empty.any():
        zero = (harmonic[rows[empty], None, :] == 0)
        support = support_at(empty, np.array([0]))
        if support is None:
            if not reflect:
                out[rows[empty]] = zero
        else:
            load, factor = support[:, :, :, 0].transpose(2, 0, 1)
            incident = z[rows[empty], None]
            flat = ((incident-load) if reflect else 2*incident*factor)/(incident+load)
            out[rows[empty]] = flat[:, :, None]*zero

    solver = plate.reducedSolver if centered else None
    sizes = _basis_sizes(solver, n, np.max(abs(orders)), rays, chi, depth)
    for count in np.unique(sizes[~empty]):
        ix = np.flatnonzero((sizes == count) & ~empty)
        spectrum = None
        if count == -1:
            modes = np.arange(-n, n+1)
            mask = aspect*np.sinc(aspect*(modes[:, None]-modes))
            center = n
            selected = center+harmonic[rows[ix]]
            if 1 in pols:
                spectrum = (_land_modes(n, aspect),)*2
        elif count < -1:
            modes, mask, eigen = _signed_basis(n, aspect, -count)
            center = len(modes)//2
            selected = center+harmonic[rows[ix]]
            if 1 in pols:
                spectrum = (eigen,)*2
        else:
            modes, mask, _ = _paired_basis(n, aspect, count)
            center = 0
            selected = abs(harmonic[rows[ix]])
            rays[ix, 1] = 0.
            if 1 in pols:
                spectrum = _paired_spectrum(n, aspect, count)
        real = np.float64 if ucl is None else ucl.cl_precisionF
        carrier = _carrier(rays[ix], chi[ix], depth, modes[-1], real, signed=count < -1)
        args = (rays[ix], chi[ix], depth, selected, pols, modes, center, mask,
                spectrum, carrier, support_at(ix, modes), reflect)
        if ucl is None:
            field = _numpy(*args)
        elif getattr(ucl, 'useZMQ', False) or getattr(ucl, 'cl_program', ()):
            field = _opencl(*args, ucl, plate.openCLWorkGroupSize)
        else:
            field, retry = ucl.run_zone_plate(*args)
            if retry.any():
                # Recompute the carrier at FP64 precision for just the
                # affected rays. Preserve their selected projection.
                sub = ix[retry]
                phase = _carrier(rays[sub], chi[sub], depth, modes[-1],
                                 np.float64, signed=count < -1)
                field[retry] = _numpy(
                    rays[sub], chi[sub], depth, selected[retry], pols, modes,
                    center, mask, spectrum, phase, support_at(sub, modes), reflect)
        if count >= 0:
            field *= np.where(selected[:, None, :] == 0, 1., np.sqrt(0.5))
        out[rows[ix]] = field

    if not np.isfinite(out).all():
        raise FloatingPointError('Nonfinite zone plate amplitude')
    phase = 1. if centered else np.exp(1j*np.pi*aspect*harmonic[rows])
    if not reflect:
        # Reference transmission to the incident plane wave in vacuum.
        length = thickness + np.where(empty, 0., depth)
        phase = phase*np.exp(-1j*k[rows]*z[rows]*length)[:, None]
    flux = np.sqrt(np.sqrt(np.maximum(exit2[rows], 0.))/z[rows, None])
    out[rows] *= np.where(active[rows], phase*flux, 0.)[:, None, :]
    return np.conj(out) if reflect else out

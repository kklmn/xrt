# -*- coding: utf-8 -*-
"""Diffraction amplitudes of a locally periodic reflection grating."""

from operator import index

import numpy as np

from ..physconsts import CHBAR, PI2
from .multilayer import Coated


def _pack_tangent_projections(tangents, laminar, cotBlaze, cotAntiblaze):
    """Represent both tangent matrices by the identity and one shared matrix."""
    if laminar:
        return np.zeros(1), np.zeros(5)
    cot = np.array([cotBlaze, cotAntiblaze])
    sine = 1 / np.hypot(1, cot)
    cosine = cot * sine
    front = np.array([cosine[0]**2, sine[0]*cosine[0]])
    back = np.array([cosine[1]**2, -sine[1]*cosine[1]])
    if cotAntiblaze == 0:
        return np.zeros(1), np.r_[front, 0., 0., sine[0]**2]
    # Each projection is front*I + (back-front)*mask. Use the supplied
    # projection with the larger contrast as the basis to keep both ratios <= 1.
    contrast = back-front
    index = np.argmax(np.abs(contrast))
    ratios = contrast/contrast[index]
    return tangents[index], np.r_[front-ratios*front[index], ratios, sine[0]**2]


class Grating(Coated):
    """Material of a laminar or blazed reflection grating.

    An OE supplies the groove shape and local line density. For a standalone
    calculation pass those inputs explicitly to :meth:`get_amplitude`.
    """

    def __init__(self, coating=None, cThickness=0., substrate=None,
                 surfaceRoughness=0., substRoughness=0., name='',
                 truncation=15, integrationTolerance=1e-5, **kwargs):
        """
        *coating*, *substrate*: instance of :class:`Material`
            Groove coating (optional) and substrate.

        *cThickness*, *surfaceRoughness*, *substRoughness*: float
            Coating thickness and RMS roughnesses in Å. The diffraction
            solver applies roughness at the exposed surface. The flat-surface
            calculation also uses the substrate roughness beneath a coating.

        *truncation*: int
            Retain Fourier orders from -truncation to +truncation.

        *integrationTolerance*: float
            Relative and absolute tolerance of the differential solver.
        """
        super().__init__(
            coating=coating, cThickness=cThickness, substrate=substrate,
            surfaceRoughness=surfaceRoughness, substRoughness=substRoughness,
            name=name, **kwargs)
        self.truncation = index(truncation)
        self.integrationTolerance = float(integrationTolerance)
        if self.truncation < 1:
            raise ValueError('truncation must be positive')
        if not np.isfinite(self.integrationTolerance) or \
                self.integrationTolerance <= 0:
            raise ValueError('integrationTolerance must be positive and finite')

    def get_amplitude(self, E, beamInDotNormal, fromVacuum=True, *, rho=None,
                      order=1, ucl=None, **geometry):
        """Return complex s and p amplitudes.

        Supply *rho* in lines/mm and a laminar geometry (*depth* in mm and
        *aspect*) or a blazed geometry (*blaze* and *antiblaze* in radians).
        *E*, *beamInDotNormal* and *rho* broadcast over scan points. A sequence
        of diffraction *order*s adds a leading axis to each amplitude array.
        The squared magnitude is the power fraction in that reflected order.

        With no *rho*, use the flat-surface amplitude of the material.
        An xrt OpenCL context (*ucl*) selects device propagation.
        Rayleigh cutoffs use the NumPy boundary match.
        """
        if rho is None:
            if self.coating is None or not fromVacuum:
                if self.substrate is None:
                    ones = np.ones_like(E, dtype=complex)
                    zeros = np.zeros_like(E, dtype=float)
                    return ones, ones, zeros, np.asarray(E) / CHBAR * 1e8
                return self.substrate.get_amplitude(E, beamInDotNormal, fromVacuum)
            return super().get_amplitude(E, beamInDotNormal, ucl=ucl)
        if not fromVacuum:
            raise ValueError('Grating diffraction requires incidence from vacuum')
        return self.get_amplitude_grating(
            E, beamInDotNormal, rho, order, ucl=ucl, **geometry)

    def get_amplitude_grating(
            self, E, beamInDotNormal, rho, order=1, *, ucl=None, depth=None,
            aspect=None, blaze=None, antiblaze=None, beamInDotG=None,
            perRay=False):
        """Prepare the local diffraction problem, solve it, and select orders.

        With *perRay*, select one diffraction order per ray. *beamInDotG* is
        the signed incident direction cosine across the grooves. If supplied,
        project the incoming direction onto that plane for the efficiency.
        """
        """Validate geometry and arrange the inputs and output order axes."""
        laminar = depth is not None and aspect is not None
        blazed = blaze is not None and antiblaze is not None
        cotBlaze = cotAntiblaze = 0.
        if laminar and blaze is None and antiblaze is None:
            if not (np.isfinite(depth) and depth > 0 and 0 < aspect < 1):
                raise ValueError('Laminar gratings require depth > 0 and 0 < aspect < 1')
        elif blazed and depth is None and aspect is None:
            if not (0 < blaze <= np.pi/2 and 0 < antiblaze <= np.pi/2
                    and min(blaze, antiblaze) < np.pi/2):
                raise ValueError('Invalid blaze or antiblaze angle')
            cotBlaze, cotAntiblaze = 1 / np.tan([blaze, antiblaze])
            if antiblaze == np.pi/2:
                cotAntiblaze = 0.
            if blaze == np.pi/2:
                cotBlaze = 0.
        else:
            raise ValueError('Specify depth and aspect, or blaze and antiblaze')

        if self.substrate is None:
            raise ValueError('Grating diffraction requires a substrate')
        if not np.isfinite(self.cThickness) or self.cThickness < 0 or \
                (self.coating is None and self.cThickness > 0):
            raise ValueError('A positive coating thickness requires a coating')

        order = np.asarray(order)
        if (not np.issubdtype(order.dtype, np.number) or np.iscomplexobj(order)
                or not np.all(np.isfinite(order))
                or np.any(order != np.trunc(order))
                or np.any(np.abs(order) > self.truncation)):
            raise ValueError('Diffraction orders must be integers within truncation')
        order = order.astype(int)
        if not perRay and order.ndim > 1:
            raise ValueError('order must be a scalar or one-dimensional sequence')

        if beamInDotG is None:
            beamInDotG = np.sqrt(np.maximum(0, 1 - np.asarray(beamInDotNormal)**2))
        E, beamInDotNormal, rho, beamInDotG = np.broadcast_arrays(
            np.asarray(E, dtype=float), np.asarray(beamInDotNormal, dtype=float),
            np.asarray(rho, dtype=float), np.asarray(beamInDotG, dtype=float))
        if not all(np.all(np.isfinite(a)) for a in (E, beamInDotNormal, rho, beamInDotG)) \
                or np.any(E <= 0) or np.any(rho == 0):
            raise ValueError('Expected positive energies, nonzero densities and finite directions')
        rayShape = E.shape
        if perRay:
            requested = np.broadcast_to(order, rayShape).reshape(1, -1)
        else:
            requested = np.broadcast_to(order.reshape(-1, 1), (order.size, E.size))
        amplitudes = np.zeros((2,) + requested.shape, dtype=complex)
        shape = rayShape if perRay or order.ndim == 0 else (order.size,) + rayShape
        if not amplitudes.size:
            return amplitudes[0].reshape(shape), amplitudes[1].reshape(shape)

        # The differential equations use exp(i*k*r - i*omega*t).
        ns = np.broadcast_to(
            np.conj(self.substrate.get_refractive_index(E)), rayShape).ravel()
        cThickness = self.cThickness if self.coating is not None else 0.
        nc = np.broadcast_to(
            np.conj(self.coating.get_refractive_index(E)) if cThickness else 1.,
            rayShape).ravel()
        permittivities = np.column_stack((ns**2, nc**2, ns**-2, nc**-2))
        roughness = self.surfaceRoughness if cThickness else (
            self.surfaceRoughness or self.substRoughness)

        N = self.truncation
        modes = np.arange(-N, N + 1)
        tangents = np.zeros((2, 4*N+1), dtype=complex)
        if not laminar:
            harmonics = np.arange(-2*N, 2*N+1)
            width = cotAntiblaze / (cotBlaze + cotAntiblaze)
            back = width*np.sinc(harmonics*width)*np.exp(-1j*np.pi*harmonics*width)
            front = (harmonics == 0)-back
            tangents[0] = np.cos(antiblaze)**2*back + np.cos(blaze)**2*front
            tangents[1] = (-np.sin(antiblaze)*np.cos(antiblaze)*back +
                           np.sin(blaze)*np.cos(blaze)*front)

        useOpenCL = bool(getattr(ucl, 'cl_program', ()))
        geometry = laminar, cThickness, cotBlaze, cotAntiblaze, tangents

        """Set local wave vectors and groove dimensions in Å."""
        active = np.flatnonzero(beamInDotNormal.ravel())
        for start in range(0, len(active), 256):
            rays = active[start:start+256]
            k = E.ravel()[rays] / CHBAR
            density = rho.ravel()[rays]
            period = 1e7 / abs(density)
            gamma0 = beamInDotNormal.ravel()[rays]
            gammaG = beamInDotG.ravel()[rays]
            norm = np.hypot(gamma0, gammaG)
            cosAlpha, sinAlpha = abs(gamma0)/norm, gammaG/norm
            alpha = k[:, None]*sinAlpha[:, None] + (PI2/period[:, None])*modes
            kx = alpha / k[:, None]
            beta2 = k[:, None]**2 - alpha**2
            beta2[:, N] = (k*cosAlpha)**2
            beta = np.sqrt(beta2.astype(complex))
            betaSub = np.sqrt((k*ns[rays])[:, None]**2 - alpha**2 + 0j)
            betaSub = np.where(betaSub.imag < 0, -betaSub, betaSub)
            cutoff = np.abs(beta) <= k[:, None]*np.sqrt(np.finfo(float).eps)

            selected = N + requested[:, rays].T*np.sign(density[:, None]).astype(int)
            orderLambda = requested[:, rays].T * (density/k * PI2 * 1e-7)[:, None]
            betaOut = np.take_along_axis(beta.real, selected, axis=1)
            propagating = (
                gamma0[:, None]**2 - 2*gammaG[:, None]*orderLambda -
                orderLambda**2 > 0) & (betaOut > 0)
            if not np.any(propagating):
                continue

            if laminar:
                grooveDepth = np.full_like(period, depth * 1e7)
                valley = period * (1 - aspect)
            else:
                grooveDepth = period / (cotBlaze + cotAntiblaze)
                valley = grooveDepth * cotAntiblaze
            dimensions = np.column_stack((k, period, grooveDepth, valley))

            """Propagate both polarizations and match to vacuum waves."""
            reflected = np.zeros((2, len(rays), len(modes)), dtype=complex)
            relevant = np.any(propagating, axis=1)
            # At a Rayleigh cutoff use the NumPy least-squares boundary match.
            onDevice = relevant & ~np.any(cutoff, axis=1) & useOpenCL
            onHost = relevant & ~onDevice
            if np.any(onDevice):
                reflected[:, onDevice] = self.get_amplitude_grating_opencl(
                    dimensions[onDevice], permittivities[rays[onDevice]],
                    kx[onDevice], beta[onDevice], betaSub[onDevice],
                    *geometry, ucl=ucl)
            if np.any(onHost):
                reflected[:, onHost] = self.get_amplitude_grating_numpy(
                    dimensions[onHost], permittivities[rays[onHost]], kx[onHost],
                    beta[onHost], betaSub[onHost], cutoff[onHost], *geometry)

            """Normalize and select orders in xrt's phase convention."""
            normal = beta.real[:, N]
            phase = np.exp(-1j*(betaOut + normal[:, None])*cThickness)
            flux = np.sqrt(betaOut / normal[:, None])
            if roughness:
                nSurface = nc[rays] if cThickness else ns[rays]
                normalIndex = np.sqrt(nSurface**2 - sinAlpha**2).real
                flux *= np.exp(
                    -2*(k*roughness)**2 * abs(sinAlpha)*normalIndex)[:, None]
            chosen = np.take_along_axis(reflected, selected[None, :, :], axis=2)
            values = np.conj(chosen * phase * flux)
            amplitudes[:, :, rays] = np.where(propagating, values, 0).transpose(0, 2, 1)

        return amplitudes[0].reshape(shape), amplitudes[1].reshape(shape)

    def get_amplitude_grating_opencl(
            self, dimensions, permittivities, kx, beta, betaSub, laminar, cThickness,
            cotBlaze, cotAntiblaze, tangents, *, ucl):
        """Pack the grating inputs for xrt's shared OpenCL runner."""
        clFloat, clComplex = ucl.cl_precisionF, ucl.cl_precisionC
        nr, nm = kx.shape
        projection, weights = _pack_tangent_projections(
            tangents, laminar, cotBlaze, cotAntiblaze)
        complexBytes = np.dtype(clComplex).itemsize
        pivotBytes = nm*np.dtype(np.int32).itemsize
        matrixBytes = nm*nm*complexBytes
        devices = [ctx.devices[0] for ctx in ucl.cl_ctx]
        # Both 64-lane reductions live in static local memory in the kernel.
        staticLocal = 64*5*np.dtype(clFloat).itemsize
        localLU = bool(devices) and all(
            matrixBytes + pivotBytes + staticLocal <= dev.local_mem_size
            for dev in devices)
        scalarArgs = [
            np.int32(nm), np.int32(laminar), clFloat(cThickness),
            clFloat(cotBlaze), clFloat(cotAntiblaze),
            clFloat(self.integrationTolerance), np.int32(localLU)]
        slicedROArgs = [np.ascontiguousarray(arg, dtype=dtype) for arg, dtype in (
            (dimensions, clFloat), (permittivities, clComplex), (kx, clFloat),
            (beta, clComplex), (betaSub, clComplex))]
        nonSlicedROArgs = [np.ascontiguousarray(projection, dtype=clComplex),
                           np.ascontiguousarray(weights, dtype=clFloat)]
        result = np.zeros((nr, 2, nm), dtype=clComplex)
        status = np.zeros((nr, 2), dtype=np.int32)

        # The two polarizations use separate work-groups. Match the scratch
        # layout in materials.cl and keep each device allocation bounded.
        # TE reuses idle RK stages for boundary matching. TM also needs the
        # operator assembly matrices. Both cache three admittances per mode.
        teElements = 19*nm*nm + nm + 3*nm
        tmElements = (30-int(localLU))*nm*nm + 2*(2*nm-1) + 3*nm
        scratchBytes = (teElements+tmElements)*complexBytes
        limit = min([64*1024**2] + [
            int(ctx.devices[0].max_mem_alloc_size) for ctx in ucl.cl_ctx])
        chunkSize = limit // scratchBytes
        if not chunkSize:
            raise ValueError('Grating truncation exceeds OpenCL workspace')
        for start in range(0, nr, chunkSize):
            stop = min(start + chunkSize, nr)
            rays = slice(start, stop)
            result[rays], status[rays] = ucl.run_parallel(
                'get_amplitude_grating', scalarArgs,
                [arg[rays] for arg in slicedROArgs], nonSlicedROArgs,
                [result[rays], status[rays]], None, dimension=stop-start,
                workGroupSize=64, workGroupsPerPoint=2,
                scratchBytesPerPoint=scratchBytes,
                localMemoryBytes=pivotBytes + (matrixBytes if localLU else 0))
            failed = np.argwhere(status[rays] != 0)
            if failed.size:
                ray, polarization = failed[0]
                message = {1: 'singular matrix', 2: 'RK45 did not converge'}
                reason = message.get(status[start+ray, polarization],
                                     'nonfinite amplitude')
                raise RuntimeError(
                    f'OpenCL grating ray {start+ray}, '
                    f'polarization {"sp"[polarization]}: {reason}')

        return result.transpose(1, 0, 2)

    def get_amplitude_grating_numpy(
            self, dimensions, permittivities, kx, beta, betaSub, cutoff, laminar,
            cThickness, cotBlaze, cotAntiblaze, tangents):
        """Integrate the TE and TM equations with SciPy's RK45."""
        from scipy.integrate import solve_ivp

        N = self.truncation
        modes = np.arange(-N, N + 1)
        harmonics = np.arange(-2*N, 2*N + 1)
        differences = modes[:, None] - modes[None, :]
        coeffIndex = differences + 2*N
        teMask = np.abs(differences) <= N
        nm = len(modes)
        identity = np.eye(nm, dtype=complex)
        delta0 = (harmonics == 0).astype(float)
        initialOperator = np.eye(2*nm, dtype=complex)
        tolerance = self.integrationTolerance

        amplitudes = np.empty((2, len(dimensions), nm), dtype=complex)
        cosSquared, cosSin = tangents[:, coeffIndex]
        for i, ((k, period, grooveDepth, valley), (epsSub, epsCoat, invSub, invCoat)) in enumerate(
                zip(dimensions, permittivities)):
            kxi, betai, betaSubi = kx[i], beta[i], betaSub[i]
            betaBasis = np.where(cutoff[i], k, betai)
            interfaces = np.unique([0., grooveDepth, cThickness,
                                    grooveDepth + cThickness])

            """Build the Fourier coefficients of the material and TM tangent."""
            def interval_spectrum(left, right):
                width = (right - left) / period
                center = (right + left) / (2*period)
                return width * np.sinc(harmonics*width) * \
                    np.exp(-1j*PI2*harmonics*center)

            def vacuum_spectrum(height):
                if height < 0:
                    return np.zeros_like(delta0)
                if height > grooveDepth:
                    return delta0
                if laminar:
                    return interval_spectrum(0., valley)
                return interval_spectrum(
                    valley - height*cotAntiblaze, valley + height*cotBlaze)

            permSub = np.array([epsSub, invSub])[:, None]
            permCoat = np.array([epsCoat, invCoat])[:, None]

            def permittivity(height):
                # The coating occupies the space up to a vertically shifted
                # copy of the substrate surface.
                coeffs = permSub*delta0 + (permCoat-permSub)*vacuum_spectrum(height)
                if cThickness:
                    coeffs += (1.-permCoat)*vacuum_spectrum(height-cThickness)
                return coeffs[:, coeffIndex]

            """Propagate the wave basis and compose the reflection over height."""
            for polarization in range(2):
                xs = (1j*kxi)[:, None]
                alphaSquared = np.diag(kxi**2)
                # In vacuum the scaled companion has admittance beta/k for
                # both polarizations. In the substrate TM divides by eps.
                admittance = betaSubi / k / (epsSub if polarization else 1)
                waveAdmittance = betaBasis / k

                def field_derivative(height, fields):
                    field, companion = fields[:nm], fields[nm:]
                    eps, invEps = permittivity(height)
                    if not polarization:  # U = E_z, V = (dU/dy)/k
                        return k * np.vstack((
                            companion, (alphaSquared - np.where(teMask, eps, 0)) @ field))
                    # H = H_z, Q is the scaled tangential electric field.
                    # Eqs. (17)–(20) of Popov & Nevière.
                    inverseReciprocal = np.linalg.solve(invEps, identity)
                    if laminar:
                        # With vertical walls A = B = 0.
                        return k * np.vstack((
                            inverseReciprocal @ companion,
                            xs*np.linalg.solve(eps, -xs*field) - field))
                    delta = eps - inverseReciprocal
                    A, B = delta @ cosSquared, delta @ cosSin
                    ey = np.linalg.solve(eps - A, -xs*field - B @ companion)
                    return k * np.vstack((
                        (inverseReciprocal + A) @ companion + B @ ey,
                        xs*ey - field))

                # Bound growth in each transfer before applying the S matrix.
                # Constant laminar layers also reuse their differential matrix.
                reflection = np.zeros_like(identity)
                for lower, upper in zip(interfaces[:-1], interfaces[1:]):
                    middle = lower + (upper-lower)/2
                    matrix = field_derivative(middle, initialOperator)
                    if polarization:
                        growth = max(np.abs(betai).max(), np.abs(betaSubi).max())
                        samples = (matrix,) if laminar else (
                            field_derivative(lower + (upper-lower)/4, initialOperator),
                            matrix,
                            field_derivative(upper - (upper-lower)/4, initialOperator))
                        for sample in samples:
                            hh = np.linalg.norm(sample[:nm, :nm], np.inf)
                            hq = np.linalg.norm(sample[:nm, nm:], np.inf)
                            qh = np.linalg.norm(sample[nm:, :nm], np.inf)
                            qq = np.linalg.norm(sample[nm:, nm:], np.inf)
                            growth = max(growth, max(hh, qq) + np.sqrt(hq*qh))
                    else:
                        growth = np.abs(betai).max()
                    count = max(1, int(np.ceil((upper-lower)*growth/3)))
                    layers = np.linspace(lower, upper, count + 1)
                    for bottom, end in zip(layers[:-1], layers[1:]):
                        initial = np.block([
                            [identity, identity],
                            [-1j*np.diag(admittance), 1j*np.diag(admittance)]])
                        lowerLimit = np.nextafter(bottom, end)
                        upperLimit = np.nextafter(end, bottom)
                        if lowerLimit > upperLimit:
                            lowerLimit = upperLimit = bottom

                        def rhs(height, state):
                            fields = state.reshape(2*nm, 2*nm)
                            if laminar:
                                field, companion = fields[:nm], fields[nm:]
                                return np.vstack((
                                    matrix[:nm, nm:] @ companion,
                                    matrix[nm:, :nm] @ field)).ravel()
                            height = min(max(height, lowerLimit), upperLimit)
                            return field_derivative(height, fields).ravel()

                        step = solve_ivp(
                            rhs, (bottom, end), initial.ravel(), method='RK45',
                            t_eval=[end], rtol=tolerance, atol=tolerance)
                        if not step.success:
                            raise RuntimeError(
                                'Grating integration failed: ' + step.message)
                        field, normal = step.y[:, -1].reshape(2, nm, 2*nm)
                        scaledNormal = normal / (1j*waveAdmittance[:, None])
                        down = (field - scaledNormal)/2
                        up = (field + scaledNormal)/2
                        down = down[:, :nm] + down[:, nm:] @ reflection
                        up = up[:, :nm] + up[:, nm:] @ reflection
                        reflection = np.linalg.solve(down.T, up.T).T
                        admittance = waveAdmittance

                """Match the vacuum waves and normalize the selected orders."""
                if np.any(cutoff[i]):
                    # At a Rayleigh cutoff, impose the outgoing condition
                    # directly in the auxiliary basis used for propagation.
                    field = identity + reflection
                    normal = betaBasis[:, None]*(reflection-identity)
                    incoming = -2*betai*identity[:, N]
                    down = np.linalg.lstsq(
                        normal - betai[:, None]*field, incoming, rcond=None)[0]
                    reflected = field @ down - identity[:, N]
                else:
                    reflected = reflection[:, N]
                amplitudes[polarization, i] = reflected

        return amplitudes

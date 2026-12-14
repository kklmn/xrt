# -*- coding: utf-8 -*-
"""Diffraction amplitudes of a locally periodic reflection grating."""

from operator import index

import numpy as np

from ..physconsts import CHBAR, PI2
from .multilayer import Coated


_POLARIZATION_INDICES = {('s',): (0,), ('p',): (1,), ('s', 'p'): (0, 1)}


def _polarization_indices(polarization):
    try:
        return _POLARIZATION_INDICES[polarization]
    except (KeyError, TypeError):
        raise ValueError("polarization must be ('s',), ('p',), or ('s', 'p')") from None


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
                 truncation=15, integrationTolerance=1e-5,
                 openCLWorkGroupSize='auto', numpySolver='solve_ivp', **kwargs):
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

        *numpySolver*: 'solve_ivp' or 'expm'
            SciPy RK45 works with both profiles. The matrix exponential is
            available for laminar profiles, whose operators are constant
            within each material region.

        *openCLWorkGroupSize*: 'auto' or a positive int
            Round the number of trial columns up to the executing kernels'
            preferred multiple within the device limits, or request a size.
        """
        super().__init__(
            coating=coating, cThickness=cThickness, substrate=substrate,
            surfaceRoughness=surfaceRoughness, substRoughness=substRoughness,
            name=name, **kwargs)
        self.truncation = index(truncation)
        self.integrationTolerance = float(integrationTolerance)
        if numpySolver not in ('solve_ivp', 'expm'):
            raise ValueError("numpySolver must be 'solve_ivp' or 'expm'")
        self.numpySolver = numpySolver
        if openCLWorkGroupSize not in (None, 'auto'):
            openCLWorkGroupSize = index(openCLWorkGroupSize)
            if openCLWorkGroupSize <= 0:
                raise ValueError('openCLWorkGroupSize must be positive')
        self.openCLWorkGroupSize = openCLWorkGroupSize or 'auto'
        if self.truncation < 1:
            raise ValueError('truncation must be positive')
        if not np.isfinite(self.integrationTolerance) or \
                self.integrationTolerance <= 0:
            raise ValueError('integrationTolerance must be positive and finite')

    def get_amplitude(self, E, beamInDotNormal, fromVacuum=True, *, rho=None,
                      order=1, ucl=None, polarization=('s', 'p'), **geometry):
        """Return complex s and p amplitudes.

        Supply *rho* in lines/mm and a laminar geometry (*depth* in mm and
        *aspect*) or a blazed geometry (*blaze* and *antiblaze* in radians).
        *E*, *beamInDotNormal* and *rho* broadcast over scan points. A sequence
        of diffraction *order*s adds a leading axis to each amplitude array.
        The squared magnitude is the power fraction in that reflected order.

        *polarization* selects ``('s',)``, ``('p',)`` or the default ``('s', 'p')``.
        With a single polarization, both amplitude outputs contain its result.

        With no *rho*, use the flat-surface amplitude of the material.
        An xrt OpenCL context (*ucl*) selects device propagation.
        Rayleigh cutoffs use the NumPy boundary match. Set *calculator*
        to True for identical incident directions and energies. This mode
        shares the optical constants and solves repeated densities once.
        """
        if rho is None:
            polarizations = _polarization_indices(polarization)
            if self.coating is None or not fromVacuum:
                if self.substrate is None:
                    ones = np.ones_like(E, dtype=complex)
                    zeros = np.zeros_like(E, dtype=float)
                    return ones, ones, zeros, np.asarray(E) / CHBAR * 1e8
                result = self.substrate.get_amplitude(E, beamInDotNormal, fromVacuum)
            else:
                result = super().get_amplitude(E, beamInDotNormal, ucl=ucl)
            if len(polarizations) == 1:
                amplitude = result[polarizations[0]]
                second = amplitude.copy() if isinstance(amplitude, np.ndarray) else amplitude
                return (amplitude, second) + tuple(result[2:])
            return result
        if not fromVacuum:
            raise ValueError('Grating diffraction requires incidence from vacuum')
        return self.get_amplitude_grating(
            E, beamInDotNormal, rho, order, ucl=ucl, polarization=polarization, **geometry)


    def get_amplitude_grating(
            self, E, beamInDotNormal, rho, order=1, *, ucl=None, depth=None,
            aspect=None, blaze=None, antiblaze=None, beamInDotG=None,
            perRay=False, calculator=False, polarization=('s', 'p')):
        """Prepare the local diffraction problem, solve it, and select orders.

        With *perRay*, select one diffraction order per ray. *beamInDotG* is
        the signed incident direction cosine across the grooves. If supplied,
        project the incoming direction onto that plane for the efficiency.
        A single *polarization* returns its amplitude in both outputs.
        """
        polarizations = _polarization_indices(polarization)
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

        # Calculator scans may repeat a density across many identical rays.
        # Keep order in the key only when the caller selects it per ray.
        if calculator:
            if any(np.any(a != a.flat[0]) for a in (E, beamInDotNormal, beamInDotG)):
                raise ValueError('Calculator mode requires equal energies and incident directions')
            keys = rho.ravel()
            if perRay:
                keys = np.column_stack((keys, requested[0]))
            _, unique, restore = np.unique(keys, axis=0, return_index=True, return_inverse=True)
            requested = requested[:, unique]
            rho = rho.ravel()[unique]
            E = E.ravel()[unique]
            beamInDotNormal = beamInDotNormal.ravel()[unique]
            beamInDotG = beamInDotG.ravel()[unique]

        # The differential equations use exp(i*k*r - i*omega*t).
        materialEnergy = E[:1] if calculator else E
        ns = np.broadcast_to(
            np.conj(self.substrate.get_refractive_index(materialEnergy)), E.shape).ravel()
        cThickness = self.cThickness if self.coating is not None else 0.
        nc = np.broadcast_to(
            np.conj(self.coating.get_refractive_index(materialEnergy)) if cThickness else 1.,
            E.shape).ravel()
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

        useOpenCL = bool(getattr(ucl, 'cl_program', ())) or getattr(ucl, 'useZMQ', False)
        geometry = laminar, cThickness, cotBlaze, cotAntiblaze, tangents

        # Set local wave vectors and groove dimensions in Å.
        rays = np.flatnonzero(beamInDotNormal.ravel())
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
            return amplitudes[0].reshape(shape), amplitudes[1].reshape(shape)

        if laminar:
            grooveDepth = np.full_like(period, depth * 1e7)
            valley = period * (1 - aspect)
        else:
            grooveDepth = period / (cotBlaze + cotAntiblaze)
            valley = grooveDepth * cotAntiblaze
        dimensions = np.column_stack((k, period, grooveDepth, valley))

        # OpenCL returns only the requested orders. The cutoff solver
        # matches the complete basis before selecting the same rows.
        chosen = np.zeros((2,) + selected.shape, dtype=complex)
        relevant = np.any(propagating, axis=1)
        # At a Rayleigh cutoff use the NumPy least-squares boundary match.
        onDevice = relevant & ~np.any(cutoff, axis=1) & useOpenCL
        onHost = relevant & ~onDevice
        if np.any(onDevice):
            material = permittivities[:1] if calculator else permittivities[rays[onDevice]]
            chosen[:, onDevice] = self.get_amplitude_grating_opencl(
                dimensions[onDevice], material, kx[onDevice], beta[onDevice],
                betaSub[onDevice], *geometry, ucl=ucl, selected=selected[onDevice],
                sharedMaterial=calculator, polarizations=polarizations)
        if np.any(onHost):
            reflected = self.get_amplitude_grating_numpy(
                dimensions[onHost], permittivities[rays[onHost]], kx[onHost],
                beta[onHost], betaSub[onHost], cutoff[onHost], *geometry,
                polarizations=polarizations)

            chosen[:, onHost] = np.take_along_axis(reflected, selected[None, onHost], axis=2)

        # Normalize in xrt's phase convention.
        normal = beta.real[:, N]
        phase = np.exp(-1j*(betaOut + normal[:, None])*cThickness)
        flux = np.sqrt(betaOut / normal[:, None])
        if roughness:
            nSurface = nc[rays] if cThickness else ns[rays]
            normalIndex = np.sqrt(nSurface**2 - sinAlpha**2).real
            flux *= np.exp(
                -2*(k*roughness)**2 * abs(sinAlpha)*normalIndex)[:, None]
        values = np.conj(chosen * phase * flux)
        values = np.where(propagating, values, 0).transpose(0, 2, 1)
        if calculator:
            # Incidence is constant, so all rays here have nonzero gamma0.
            amplitudes = values[:, :, restore.ravel()]
        else:
            amplitudes[:, :, rays] = values

        return amplitudes[0].reshape(shape), amplitudes[1].reshape(shape)

    def get_amplitude_grating_opencl(
            self, dimensions, permittivities, kx, beta, betaSub, laminar, cThickness,
            cotBlaze, cotAntiblaze, tangents, *, ucl, selected=None, sharedMaterial=False,
            polarizations=(0, 1)):
        """Pack the grating inputs for xrt's shared OpenCL runner."""
        clFloat, clComplex = ucl.cl_precisionF, ucl.cl_precisionC
        nr, nm = kx.shape
        projection, weights = _pack_tangent_projections(
            tangents, laminar, cotBlaze, cotAntiblaze)
        complexBytes = np.dtype(clComplex).itemsize
        pivotBytes = nm*np.dtype(np.int32).itemsize
        matrixBytes = nm*nm*complexBytes
        if selected is None:
            selected = np.broadcast_to(np.arange(nm), (nr, nm))
        orderCount = selected.shape[1]
        result = np.zeros((nr, 2, orderCount), dtype=clComplex)
        if not nr or not orderCount:
            return result.transpose(1, 0, 2)

        scalarArgs = [
            np.int32(nm), np.int32(orderCount), clFloat(cThickness),
            clFloat(cotBlaze), clFloat(cotAntiblaze),
            clFloat(self.integrationTolerance), np.int32(sharedMaterial)]
        slicedROArgs = [np.ascontiguousarray(arg, dtype=dtype) for arg, dtype in (
            (dimensions, clFloat), (kx, clFloat), (beta, clComplex),
            (betaSub, clComplex), (selected, np.int32))]
        nonSlicedROArgs = []
        materialArgs = nonSlicedROArgs if sharedMaterial else slicedROArgs
        materialArgs.append(np.ascontiguousarray(permittivities, dtype=clComplex))
        nonSlicedROArgs.extend([np.ascontiguousarray(projection, dtype=clComplex),
                               np.ascontiguousarray(weights, dtype=clFloat)])
        status = np.zeros((nr, 2), dtype=np.int32)

        # The pair runs on the same in-order queue and reuses the larger
        # TM workspace. The runner chooses local or global LU on the device.
        if laminar:
            kernels = ('get_amplitude_grating_laminar_te', 'get_amplitude_grating_laminar_tm')
        elif cotAntiblaze == 0:
            kernels = ('get_amplitude_grating_blazed_te', 'get_amplitude_grating_vertical_tm')
        else:
            kernels = ('get_amplitude_grating_blazed_te', 'get_amplitude_grating_blazed_tm')
        requestedKernels = tuple(kernels[pol] for pol in polarizations)
        scratchBytes = (29*nm*nm + 2*(2*nm-1) + 3*nm)*complexBytes
        result, status = ucl.run_parallel(
            requestedKernels, scalarArgs + [np.int32(1)],
            slicedROArgs, nonSlicedROArgs, [result, status], dimension=nr,
            workGroupSize=getattr(self, 'openCLWorkGroupSize', 'auto') or 'auto',
            workGroupSizeHint=nm,
            localMemoryBytesPerWorkItem=5*np.dtype(clFloat).itemsize,
            scratchBytesPerPoint=scratchBytes,
            localMemoryBytes=pivotBytes + matrixBytes,
            localMemoryFallback=(scalarArgs + [np.int32(0)],
                                 scratchBytes + matrixBytes, pivotBytes))
        if isinstance(result, str) and result == 'ERROR':
            raise RuntimeError(status)
        failed = np.argwhere(status != 0)
        if failed.size:
            ray, polarization = failed[0]
            message = {1: 'singular matrix', 2: 'RK45 did not converge'}
            reason = message.get(status[ray, polarization], 'nonfinite amplitude')
            raise RuntimeError(
                f'OpenCL grating ray {ray}, '
                f'polarization {"sp"[polarization]}: {reason}')

        if len(polarizations) == 1:
            pol = polarizations[0]
            result[:, 1-pol] = result[:, pol]
        return result.transpose(1, 0, 2)

    def get_amplitude_grating_numpy(
            self, dimensions, permittivities, kx, beta, betaSub, cutoff, laminar,
            cThickness, cotBlaze, cotAntiblaze, tangents, *, polarizations=(0, 1)):
        """Propagate the selected polarizations on the CPU with SciPy."""
        useExpm = getattr(self, 'numpySolver', 'solve_ivp') == 'expm'
        if useExpm:
            if not laminar:
                raise ValueError("numpySolver='expm' requires a laminar profile")
            from scipy.linalg import expm
        else:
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
            for polarization in polarizations:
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
                    intervalThickness = (upper-lower)/count
                    if useExpm:
                        propagator = expm(intervalThickness*matrix)
                    vacuumTransfer = None
                    layers = np.linspace(lower, upper, count + 1)
                    for bottom, end in zip(layers[:-1], layers[1:]):
                        if vacuumTransfer is None:
                            initial = np.block([
                                [identity, identity],
                                [-1j*np.diag(admittance), 1j*np.diag(admittance)]])
                            if useExpm:
                                fields = propagator @ initial
                            else:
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

                                interval = (0., intervalThickness) if laminar else (bottom, end)
                                step = solve_ivp(
                                    rhs, interval, initial.ravel(), method='RK45',
                                    t_eval=[interval[1]], rtol=tolerance, atol=tolerance)
                                if not step.success:
                                    raise RuntimeError(
                                        'Grating integration failed: ' + step.message)
                                fields = step.y[:, -1]
                            field, normal = fields.reshape(2, nm, 2*nm)
                            scaledNormal = normal / (1j*waveAdmittance[:, None])
                            down, up = (field - scaledNormal)/2, (field + scaledNormal)/2
                            # The first interval starts in the substrate basis.
                            # Once in the vacuum basis, all equal laminar intervals
                            # in this region have the same transfer.
                            if laminar and admittance is waveAdmittance:
                                vacuumTransfer = down, up
                        else:
                            down, up = vacuumTransfer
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

        if len(polarizations) == 1:
            pol = polarizations[0]
            amplitudes[1-pol] = amplitudes[pol]
        return amplitudes

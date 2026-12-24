# -*- coding: utf-8 -*-
"""Locally periodic diffraction amplitudes of gratings and zone plates."""

from operator import index
import warnings

import numpy as np

from ..physconsts import CHBAR, PI2
from .grating_reduced import REDUCED_SOLVERS, select_reduced_solver, solve_reduced
from .multilayer import Coated, Multilayer


_POLARIZATION_INDICES = {('s',): (0,), ('p',): (1,), ('s', 'p'): (0, 1)}
_FP32_FACET_LIMIT = np.deg2rad(6.)


class _IntegrationError(RuntimeError):
    """Numerical failure of an individual RK45 solve."""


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


class GratingDiffraction:
    """Shared geometry and order selection for profiled grating materials."""

    def _set_grating_parameters(self, truncation, openCLWorkGroupSize, default):
        self._defaultTruncation = default
        self.truncation = truncation
        if openCLWorkGroupSize not in (None, 'auto'):
            openCLWorkGroupSize = index(openCLWorkGroupSize)
            if openCLWorkGroupSize <= 0:
                raise ValueError('openCLWorkGroupSize must be positive')
        self.openCLWorkGroupSize = openCLWorkGroupSize or 'auto'

    @property
    def truncation(self):
        return self._defaultTruncation if self._truncation is None else self._truncation

    @truncation.setter
    def truncation(self, value):
        if value is not None:
            value = index(value)
            if value < 1:
                raise ValueError('truncation must be positive')
        self._truncation = value

    @property
    def geom(self):
        return self._geom

    @geom.setter
    def geom(self, value):
        if value not in ('reflected', 'transmitted'):
            raise ValueError("geom must be 'reflected' or 'transmitted'")
        self._geom = value

    @property
    def substThickness(self):
        if self._baseThickness is None:
            return np.inf if self.geom == 'reflected' and self.substrate is not None else 0.
        return self._baseThickness

    @substThickness.setter
    def substThickness(self, value):
        thickness = None if value is None else float(value)
        if thickness is not None and not thickness >= 0:
            raise ValueError('substThickness must be nonnegative')
        if self.geom == 'transmitted' and thickness == np.inf:
            raise ValueError('Transmission requires a finite substThickness')
        self._baseThickness = thickness

    def get_amplitude_grating(
            self, E, beamInDotNormal, rho, order=1, *, ucl=None, depth=None,
            aspect=None, blaze=None, antiblaze=None, beamInDotG=None,
            perRay=False, calculator=False, polarization=('s', 'p'), allowPartial=False):
        """Prepare the local diffraction problem, solve it, and select orders.

        With *perRay*, select one diffraction order per ray. *beamInDotG* is
        the signed incident direction cosine across the grooves. If supplied,
        project the incoming direction onto that plane for the efficiency.
        A single *polarization* returns its amplitude in both outputs.
        Optical elements set *allowPartial* to warn and zero only rays
        that fail numerical recovery. Standalone calculations raise instead.
        """
        polarizations = _polarization_indices(polarization)
        stacked = isinstance(self, MultilayerGrating)
        plate = isinstance(self, ZonePlate)
        finite = np.isfinite(self.substThickness)
        if self.geom == 'transmitted' and not finite:
            raise ValueError('Transmission requires a finite substThickness')
        if plate:
            depth = self.cThickness*1e-7 if depth is None else depth
            aspect = self.aspect if aspect is None else aspect
            if not np.isfinite(depth) or self.coating is None:
                raise ValueError('Specify a zone coating and a finite height')
            self._check_support()
        elif stacked:
            if blaze is not None or antiblaze is not None:
                raise ValueError('Multilayer gratings require a laminar profile')
            depth = self.substrate_depth(depth)
            if not np.isfinite(depth):
                raise ValueError('Multilayer gratings require finite substrate relief')
            if aspect is None:
                aspect = 0.5
        laminar = depth is not None and aspect is not None
        blazed = blaze is not None and antiblaze is not None
        useOpenCL = bool(getattr(ucl, 'cl_program', ())) or getattr(ucl, 'useZMQ', False)
        cotBlaze = cotAntiblaze = 0.
        if laminar and blaze is None and antiblaze is None:
            if not (depth >= 0 and 0 < aspect < 1):
                raise ValueError('Laminar gratings require depth >= 0 and 0 < aspect < 1')
            if not (stacked or plate or finite) and self.reducedSolver is None and depth == 0:
                raise ValueError('RK45 requires positive groove depth')
            if finite and np.isinf(depth):
                raise ValueError('A finite substrate requires finite groove depth')
            if np.isinf(depth) and self.reducedSolver is None:
                raise ValueError('Infinite depth requires a reducedSolver')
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

        if not plate and self.substrate is None:
            raise ValueError('Grating diffraction requires a substrate')
        if not stacked and (not np.isfinite(self.cThickness) or self.cThickness < 0 or
                            (self.coating is None and self.cThickness > 0)):
            raise ValueError('A positive coating thickness requires a coating')

        order = np.asarray(order)
        if (not np.issubdtype(order.dtype, np.number) or np.iscomplexobj(order)
                or not np.all(np.isfinite(order))
                or np.any(order != np.trunc(order))
                or np.any(np.abs(order) > self.truncation)):
            raise ValueError('Diffraction orders must be integers within truncation')
        order = order.astype(int)
        if not (stacked or plate or finite) and self.reducedSolver is not None:
            if blazed and (not cotBlaze or not cotAntiblaze):
                raise ValueError('Vertical facets require RK45 (reducedSolver=None)')
            if (blazed and max(blaze, antiblaze) > _FP32_FACET_LIMIT
                    and useOpenCL and ucl.cl_precisionF == np.float32):
                warnings.warn(
                    'RFB FP32 diffraction may lose accuracy for blaze or antiblaze '
                    'angles above 6 degrees. Check against FP64 or RK45.',
                    RuntimeWarning, stacklevel=2)
            if self.reducedSolver == '4+4' and polarizations != (0,):
                raise ValueError("4+4 requires polarization=('s',). Use 4+4+4 for TM.")
            solver = select_reduced_solver(self.reducedSolver, order, self.truncation)
        if not perRay and order.ndim > 1:
            raise ValueError('order must be a scalar or one-dimensional sequence')

        if beamInDotG is None:
            beamInDotG = np.sqrt(np.maximum(0, 1 - np.asarray(beamInDotNormal)**2))
        E, beamInDotNormal, rho, beamInDotG = np.broadcast_arrays(
            np.asarray(E, dtype=float), np.asarray(beamInDotNormal, dtype=float),
            np.asarray(rho, dtype=float), np.asarray(beamInDotG, dtype=float))
        if not all(np.all(np.isfinite(a)) for a in (E, beamInDotNormal, rho, beamInDotG)) \
                or np.any(E <= 0) or (not plate and np.any(rho == 0)):
            raise ValueError('Expected positive energies, nonzero densities and finite directions')
        rayShape = E.shape
        if perRay:
            requested = np.broadcast_to(order, rayShape).reshape(1, -1)
        else:
            requested = np.broadcast_to(order.reshape(-1, 1), (order.size, E.size))
        shape = rayShape if perRay or order.ndim == 0 else (order.size,) + rayShape
        if not requested.size:
            return np.empty(shape, complex), np.empty(shape, complex)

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

        amplitudes = np.zeros((2,) + requested.shape, dtype=complex)

        def result():
            values = amplitudes[:, :, restore.ravel()] if calculator else amplitudes
            return values[0].reshape(shape), values[1].reshape(shape)

        def unresolved(indices, reason):
            first = indices[0]
            message = (f'{self.name or "Grating"}: {reason} for {len(indices)} of '
                       f'{E.size} rays. First failure at ray {first}, '
                       f'E={E.flat[first]:.9g} eV, rho={rho.flat[first]:.9g} lines/mm, '
                       f'orders={requested[:, first].tolist()}')
            if not allowPartial:
                raise FloatingPointError(message)
            warnings.warn(message + '. Setting failed rays to zero amplitude.',
                          RuntimeWarning, stacklevel=3)

        rays = np.flatnonzero(beamInDotNormal.ravel())
        if not rays.size:
            return result()

        # The differential equations use exp(i*k*r - i*omega*t).
        rayEnergy = E.ravel()[rays]
        materialEnergy = rayEnergy[:1] if calculator else rayEnergy
        if stacked or plate or (finite and laminar):
            if plate or (not stacked and not self.cThickness):
                from .zone_plate import solve
            else:
                from .grating_multilayer import solve
            values = solve(
                self, materialEnergy, rayEnergy / CHBAR, beamInDotNormal.ravel()[rays],
                beamInDotG.ravel()[rays], rho.ravel()[rays], requested[:, rays].T,
                aspect, depth*1e7, polarizations, ucl if useOpenCL else None)
            amplitudes[:, :, rays] = values.transpose(1, 2, 0)
            return result()
        ns = np.broadcast_to(
            np.conj(self.substrate.get_refractive_index(materialEnergy)), rayEnergy.shape)
        cThickness = self.cThickness if self.coating is not None else 0.
        nc = np.broadcast_to(
            np.conj(self.coating.get_refractive_index(materialEnergy)) if cThickness else 1.,
            rayEnergy.shape)
        roughness = self.surfaceRoughness if cThickness else (
            self.surfaceRoughness or self.substRoughness)
        k = rayEnergy / CHBAR
        density = rho.ravel()[rays]
        gamma0 = beamInDotNormal.ravel()[rays]
        gammaG = beamInDotG.ravel()[rays]
        norm = np.hypot(gamma0, gammaG)
        cosAlpha, sinAlpha = abs(gamma0)/norm, gammaG/norm
        if self.reducedSolver is not None and not finite:
            values, retry = solve_reduced(
                solver, self.truncation, aspect, ns**2 - 1,
                cosAlpha, sinAlpha, norm, PI2*1e-7*density/k, requested[:, rays].T,
                polarizations, ucl if useOpenCL else None, self.openCLWorkGroupSize,
                blazeAngles=(blaze, antiblaze) if blazed else None,
                k=k, depth=depth*1e7 if laminar else None, thickness=cThickness,
                coating=nc**2-1 if cThickness else None,
                autoTruncation=self._truncation is None)
            if roughness:
                nSurface = nc if cThickness else ns
                normalIndex = np.sqrt(nSurface**2 - sinAlpha**2).real
                values *= np.exp(
                    -2*(k*roughness)**2 * abs(sinAlpha)*normalIndex)[:, None, None]
            if not retry.any() or (laminar and (depth == 0 or np.isinf(depth))):
                # RK45 requires a nonzero finite relief.
                if retry.any():
                    unresolved(rays[retry], f'RFB {solver} failed at depth {depth}')
                amplitudes[:, :, rays] = values.transpose(1, 2, 0)
                return result()

            # Retain successful RFB results. The usual RK45 dispatch,
            # including device selection and cutoff handling, does the rest.
            amplitudes[:, :, rays[~retry]] = values[~retry].transpose(1, 2, 0)
            rays = rays[retry]
            ns, nc, k, density = (v[retry] for v in (ns, nc, k, density))
            gamma0, gammaG = gamma0[retry], gammaG[retry]
            cosAlpha, sinAlpha = cosAlpha[retry], sinAlpha[retry]
        permittivities = np.column_stack((ns**2, nc**2, ns**-2, nc**-2))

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

        geometry = laminar, cThickness, cotBlaze, cotAntiblaze, tangents

        # Set local wave vectors and groove dimensions in Å.
        period = 1e7 / abs(density)
        alpha = k[:, None]*sinAlpha[:, None] + (PI2/period[:, None])*modes
        kx = alpha / k[:, None]
        beta2 = k[:, None]**2 - alpha**2
        beta2[:, N] = (k*cosAlpha)**2
        beta = np.sqrt(beta2.astype(complex))
        betaSub = np.sqrt((k*ns)[:, None]**2 - alpha**2 + 0j)
        betaSub = np.where(betaSub.imag < 0, -betaSub, betaSub)
        cutoff = np.abs(beta) <= k[:, None]*np.sqrt(np.finfo(float).eps)

        selected = N + requested[:, rays].T*np.sign(density[:, None]).astype(int)
        orderLambda = requested[:, rays].T * (density/k * PI2 * 1e-7)[:, None]
        betaOut = np.take_along_axis(beta.real, selected, axis=1)
        propagating = (
            gamma0[:, None]**2 - 2*gammaG[:, None]*orderLambda -
            orderLambda**2 > 0) & (betaOut > 0)
        if not np.any(propagating):
            return result()

        if laminar:
            grooveDepth = np.full_like(period, depth * 1e7)
            valley = period * (1 - aspect)
        else:
            grooveDepth = period / (cotBlaze + cotAntiblaze)
            valley = grooveDepth * cotAntiblaze
        dimensions = np.column_stack((k, period, grooveDepth, valley))
        support = None
        if finite:
            from .zone_plate import _support
            support = _support(beta/k[:, None], ns**2-1,
                               k*self.substThickness, (0, 1))

        # OpenCL returns only the requested orders. The cutoff solver
        # matches the complete basis before selecting the same rows.
        chosen = np.zeros((2,) + selected.shape, dtype=complex)
        relevant = np.any(propagating, axis=1)
        # At a Rayleigh cutoff use the NumPy least-squares boundary match.
        onDevice = relevant & ~np.any(cutoff, axis=1) & useOpenCL
        onHost = relevant & ~onDevice
        if np.any(onDevice):
            material = permittivities[:1] if calculator else permittivities[onDevice]
            chosen[:, onDevice] = self.get_amplitude_grating_opencl(
                dimensions[onDevice], material, kx[onDevice], beta[onDevice],
                betaSub[onDevice], *geometry, ucl=ucl, selected=selected[onDevice],
                sharedMaterial=calculator, polarizations=polarizations,
                allowPartial=allowPartial,
                load=None if support is None else support[onDevice, :, 0])
            if allowPartial:
                onHost |= ~np.isfinite(chosen).all(axis=(0, 2))
        if np.any(onHost):
            def host(rows):
                fields = self.get_amplitude_grating_numpy(
                    dimensions[rows], permittivities[rows], kx[rows],
                    beta[rows], betaSub[rows], cutoff[rows], *geometry,
                    polarizations=polarizations,
                    load=None if support is None else support[rows, :, 0])
                chosen[:, rows] = np.take_along_axis(fields, selected[None, rows], axis=2)

            numerical = (_IntegrationError, np.linalg.LinAlgError, FloatingPointError)
            try:
                host(onHost)
            except numerical:
                if not allowPartial:
                    raise
                # Isolate numerical failures without discarding the batch.
                for i in np.flatnonzero(onHost):
                    try:
                        host(slice(i, i+1))
                    except numerical:
                        chosen[:, i] = np.nan

        # Normalize in xrt's phase convention.
        normal = beta.real[:, N]
        flux = np.sqrt(betaOut / normal[:, None])
        if self.geom == 'transmitted':
            length = grooveDepth+cThickness+self.substThickness
            phase = np.exp(-1j*normal*length)[:, None]
            factors = support[:, polarizations, 1, :].transpose(1, 0, 2)
            exitField = np.take_along_axis(factors, selected[None, :, :], axis=2)
            values = chosen * exitField * phase * flux
        else:
            phase = np.exp(-1j*(betaOut + normal[:, None])*cThickness)
            if roughness:
                nSurface = nc if cThickness else ns
                normalIndex = np.sqrt(nSurface**2 - sinAlpha**2).real
                flux *= np.exp(
                    -2*(k*roughness)**2 * abs(sinAlpha)*normalIndex)[:, None]
            values = np.conj(chosen * phase * flux)
        values = np.where(propagating, values, 0).transpose(0, 2, 1)
        failed = ~np.isfinite(values).all(axis=(0, 1))
        if failed.any():
            unresolved(rays[failed], 'RK45 failed')
            values[:, :, failed] = 0.
        amplitudes[:, :, rays] = values
        return result()


class Grating(GratingDiffraction, Coated):
    """Material of a laminar or blazed reflection or transmission grating.

    An OE supplies the groove shape and local line density. For a standalone
    calculation pass those inputs explicitly to :meth:`get_amplitude`.
    """

    def __init__(self, coating=None, cThickness=0., substrate=None,
                 surfaceRoughness=0., substRoughness=0., name='',
                 truncation=None, integrationTolerance=1e-5,
                 openCLWorkGroupSize='auto', reducedSolver=None,
                 geom='reflected', substThickness=None, **kwargs):
        """
        *coating*, *substrate*: instance of :class:`Material`
            Groove coating (optional) and substrate. Element symbols also work.

        *geom*: 'reflected' or 'transmitted'
            Select the outgoing beam in vacuum. The substrate below the
            groove bottoms has thickness *substThickness* in Å, in addition
            to the relief. Omission means a semi-infinite substrate for
            reflection and zero residual thickness for transmission.
            Specify a finite thickness to compare both beams of the same
            grating. Finite bases use the symmetric Fourier slab solver for
            laminar profiles and RK45 for blazed profiles.

        *cThickness*, *surfaceRoughness*, *substRoughness*: float
            Vertical coating thickness and RMS roughnesses in Å. The coating
            follows a vertically translated copy of the substrate profile.
            On a laminar grating the land width stays fixed. The diffraction
            solver applies roughness at the exposed surface. The flat-surface
            calculation also uses the substrate roughness beneath a coating.

        *truncation*: int or None
            Retain Fourier orders from -truncation to +truncation.
            None selects 15 for the full solver and 25 for RFB
            (19 for the widest automatic blazed projection).

        *integrationTolerance*: float
            Relative and absolute tolerance of the RK45 solver for finite
            laminar and blazed gratings.

        *reducedSolver*: None, '4+4', '4+4+4', '8+4+4', '16+4+4' or 'auto'
            The experimental Reduced Fourier Basis (RFB) method supports finite
            or semi-infinite laminar gratings and blazed gratings with finite
            facet slopes. Both profiles support a coating. Choose None for the
            full RK45 solver.
            The first number counts the explicit orders
            including order zero. The remaining blocks are auxiliary fields.

            'auto' uses a Bethe coupling estimate per ray and requested
            order. For magnitudes 0–7 the first eight
            explicit waves are retained and the window can grow on both
            sides of incidence to 16 waves for laminar or 28 for blazed
            profiles, plus eight auxiliary fields. Orders 8–15 use the
            one-sided '16+4+4'. Explicit truncation limits the available
            space. Choose a fixed basis to check convergence. The smaller
            '4+4+4' is available explicitly for orders up to magnitude 3.
            '4+4+4', '8+4+4' and '16+4+4' require Fourier truncations of
            at least 6, 8 and 15 respectively. Semi-infinite laminar gratings
            share the last two TE inverse sweeps with the TM iteration.
            The first two steps are independent for s and p. Finite layers use
            matrix doubling from the substrate towards vacuum. Blazed
            gratings share the C-method propagation between polarizations.
            The matrix sign iteration uses an analytical first inverse and
            checks the relative Newton correction before counting modes.
            Laminar OpenCL rays with nonfinite amplitudes or excess power
            are retried in double precision with NumPy. Remaining failures
            use RK45 where the groove depth is finite and positive, as do
            blazed rays failing convergence, mode count or power checks.
            For RFB in OpenCL FP32 the recommended maximum angle of either
            facet is 6 degrees. Steeper profiles issue a warning and still
            run. Check against RK45 for steep facets and near Rayleigh cutoffs.

            '4+4' requires ``polarization=('s',)`` and truncation >= 4.
            It returns s in both channels, including during ray tracing.
            Accuracy depends on profile and incidence, particularly at low
            line densities. Check convergence when using higher orders.

        *openCLWorkGroupSize*: 'auto' or a positive int
            Round the number of trial columns up to the executing kernels'
            preferred multiple within the device limits, or request a size.
        """
        if 'numpySolver' in kwargs:
            raise TypeError("Grating no longer accepts numpySolver. The full solver uses RK45.")
        def resolve(value):
            # Keep beamline names and UUID references for normalize_ref.
            if isinstance(value, str) and len(value) <= 2:
                from . import elemental
                element = getattr(elemental, value, None)
                if isinstance(element, type) and hasattr(element, 'get_refractive_index'):
                    return element()
            return value

        super().__init__(
            coating=resolve(coating), cThickness=cThickness, substrate=resolve(substrate),
            geom=geom, substThickness=substThickness,
            surfaceRoughness=surfaceRoughness, substRoughness=substRoughness,
            name=name, **kwargs)
        self._set_grating_parameters(truncation, openCLWorkGroupSize,
                                     15 if reducedSolver is None else 25)
        self.integrationTolerance = float(integrationTolerance)
        if reducedSolver is not None and reducedSolver not in REDUCED_SOLVERS:
            raise ValueError(f'reducedSolver must be None or one of {REDUCED_SOLVERS}')
        self.reducedSolver = reducedSolver
        if not np.isfinite(self.integrationTolerance) or \
                self.integrationTolerance <= 0:
            raise ValueError('integrationTolerance must be positive and finite')

    def get_amplitude(self, E, beamInDotNormal, fromVacuum=True, *, rho=None,
                      order=1, ucl=None, polarization=('s', 'p'), **geometry):
        """Return complex s and p amplitudes.

        Supply *rho* in lines/mm and a laminar geometry (*depth* in mm and
        *aspect*) or a blazed geometry (*blaze* and *antiblaze* in radians).
        With a *reducedSolver*, use ``depth=np.inf`` for a semi-infinite
        laminar grating or ``depth=0`` for its flat limit. RK45 requires
        a positive finite groove depth.
        *E*, *beamInDotNormal* and *rho* broadcast over scan points. A sequence
        of diffraction *order*s adds a leading axis to each amplitude array.
        The squared magnitude is the power fraction in the selected beam.
        Transmitted phase is relative to vacuum propagation to the exit face.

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
            if self.geom == 'transmitted' and np.isinf(self.substThickness):
                raise ValueError('Transmission requires a finite substThickness')
            if self.substrate is not None and np.isfinite(self.substThickness):
                if not fromVacuum:
                    raise ValueError('Grating diffraction requires incidence from vacuum')
                return self.get_amplitude_grating(
                    E, beamInDotNormal, 1., 0, depth=0., aspect=0.5, ucl=ucl,
                    polarization=polarization)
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

    def get_amplitude_grating_opencl(
            self, dimensions, permittivities, kx, beta, betaSub, laminar, cThickness,
            cotBlaze, cotAntiblaze, tangents, *, ucl, selected=None, sharedMaterial=False,
            polarizations=(0, 1), load=None, allowPartial=False):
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

        transmit = self.geom == 'transmitted'
        if load is not None:
            # The growth bound still uses betaSub. Append the two effective
            # interface admittances of the finite support for initialization.
            betaSub = np.column_stack((betaSub, load.reshape(nr, 2*nm)))
        scalarArgs = [
            np.int32(nm), np.int32(orderCount), clFloat(cThickness),
            clFloat(cotBlaze), clFloat(cotAntiblaze),
            clFloat(self.integrationTolerance), np.int32(sharedMaterial),
            np.int32(load is not None), np.int32(transmit)]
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
        scratchBytes = (29*nm*nm + 2*(2*nm-1) + 3*nm + transmit*nm*orderCount)*complexBytes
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
        if failed.size and allowPartial:
            # Signal only the failing rows to the NumPy retry above.
            result[failed[:, 0]] = np.nan
        elif failed.size:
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
            cThickness, cotBlaze, cotAntiblaze, tangents, *, polarizations=(0, 1),
            load=None):
        """Propagate the selected polarizations with RK45 on the CPU."""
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

        transmit = self.geom == 'transmitted'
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
                admittance = (betaSubi / k / (epsSub if polarization else 1)
                              if load is None else load[i, polarization])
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
                if transmit:
                    through = identity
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
                    vacuumTransfer = None
                    layers = np.linspace(lower, upper, count + 1)
                    for bottom, end in zip(layers[:-1], layers[1:]):
                        if vacuumTransfer is None:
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

                            interval = (0., intervalThickness) if laminar else (bottom, end)
                            step = solve_ivp(
                                rhs, interval, initial.ravel(), method='RK45',
                                t_eval=[interval[1]], rtol=tolerance, atol=tolerance)
                            if not step.success:
                                raise _IntegrationError(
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
                        if transmit:
                            # The same boundary elimination carries both fields.
                            both = np.linalg.solve(down.T, np.vstack((up, through)).T).T
                            reflection, through = both[:nm], both[nm:]
                        else:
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
                    outgoing = through @ down if transmit else field @ down - identity[:, N]
                else:
                    outgoing = (through if transmit else reflection)[:, N]
                amplitudes[polarization, i] = outgoing

        if len(polarizations) == 1:
            pol = polarizations[0]
            amplitudes[1-pol] = amplitudes[pol]
        return amplitudes


class ZonePlate(Grating):
    """Finite binary zones in reflection or transmission, with an optional support.

    Assign to a NormalFZP or GeneralFZP to trace a diffraction order over the
    full aperture. For an ideal open/opaque mask use Material(kind='FZP').
    """

    hiddenParams = Grating.hiddenParams | {
        'surfaceRoughness', 'substRoughness', 'integrationTolerance'}

    def __init__(self, coating='Au', cThickness=1000., substrate=None,
                 substThickness=None, aspect=0.5, truncation=7,
                 openCLWorkGroupSize='auto', name='', geom='transmitted',
                 reducedSolver='auto', **kwargs):
        """
        *coating* and *substrate* accept element symbols or Material instances.
        *cThickness* is the patterned coating height in Å (default 100 nm).
        *substThickness* is the uniform support thickness in Å. Omit the
        support for freestanding zones. For a reflective plate set
        *geom* to 'reflected'. Its substrate is semi-infinite unless
        *substThickness* is supplied. *aspect* is the material fraction
        of one period. Gaps and exterior half-spaces are vacuum.

        *truncation* sets the Fourier range from -N through +N (default N=7).
        At normal incidence the Reduced Fourier Basis (RFB) method pairs
        opposite orders exactly.
        For larger N, '4+4+4', '8+4+4' and '16+4+4' retain the first 4, 8
        or 16 order magnitudes, including zero. Request orders within that
        range. Two blocks of four perturbative fields represent the higher
        orders. If all N+1 pairs fit the chosen basis, no approximation is
        needed.

        The default 'auto' uses the estimated material phase k×height×|χ|/2
        as a heuristic. It uses 8+4+4 up to π and 16+4+4 up to 2π, enlarging
        the basis for higher requested orders. It keeps all pairs for larger
        phases or if any Fourier order reaches cutoff.

        For a diverging beam, RFB keeps both signs of the
        low orders and projects the higher orders onto four auxiliary
        fields per side. For N=7 and first order, 'auto' keeps 0 and ±1
        explicitly. The signed reduction is experimental. It requires
        |tangent| + Nλ/period < 0.5, a material phase along the ray of at
        most π/2 and an estimated phase spread of at most 8 radians across
        the omitted orders. Other rays retain the full Fourier slab.
        Set *reducedSolver* to None to check against the full reference.
        """
        if coating is None or not 0 <= cThickness < np.inf or not 0 < aspect < 1:
            raise ValueError('Specify a coating, finite cThickness >= 0 and 0 < aspect < 1')
        if reducedSolver == '4+4':
            raise ValueError('Zone plates require two correction blocks. Use 4+4+4.')
        unexpected = kwargs.keys() - {'bl', 'uuid'}
        if unexpected:
            raise TypeError('Unexpected zone plate parameters: ' + ', '.join(sorted(unexpected)))
        super().__init__(coating=coating, cThickness=cThickness,
                         substrate=substrate, substThickness=substThickness,
                         geom=geom, name=name, reducedSolver=reducedSolver,
                         truncation=truncation, openCLWorkGroupSize=openCLWorkGroupSize,
                         **kwargs)
        self.kind = 'FZP'
        self.aspect = float(aspect)
        self._check_support()

    def _check_support(self):
        if (self.geom == 'transmitted' and np.isinf(self.substThickness)) or (
                (self.substrate is None) != (self.substThickness == 0)):
            raise ValueError('Specify a substrate with a positive finite substThickness '
                             'or omit both for a freestanding zone plate')

    def get_amplitude(self, E, beamInDotNormal=1., fromVacuum=True, *, rho=None,
                      order=1, beamInDotG=None, polarization=('s', 'p'),
                      perRay=False, calculator=False, ucl=None):
        """Return complex, flux-normalized s and p amplitudes for *geom*.

        *E* is in eV. *rho* counts complete zone pairs per mm.
        At the optical axis, zero density gives the large-period limit.
        The origin is the center
        of a material stripe. Reflection is referenced to the coating top.
        Transmission is relative to vacuum propagation to the exit face.
        At normal incidence s is along a stripe, p across it.
        Oblique incidence uses the same local 2D projection as Grating.
        *order* adds a leading axis for a sequence, unless *perRay* selects
        one order per ray. A single polarization is returned in both outputs.
        Pass a materials.cl runner as *ucl* for OpenCL, otherwise use NumPy.

        Example for 30 nm outer zones and a 200 nm gold structure::

            plate = ZonePlate('Au', cThickness=2000.)
            s, p = plate.get_amplitude(1000., rho=1/60e-6, order=[-1, 0, 1])

        For a supported plate with 100 nm of silicon below the zones::

            plate = ZonePlate('Au', cThickness=2000., substrate='Si',
                              substThickness=1000.)
            s, p = plate.get_amplitude(1000., rho=1/60e-6, order=1)
            efficiency = (abs(s)**2 + abs(p)**2)/2  # local, unpolarized
        """
        if rho is None or not fromVacuum:
            raise ValueError('Zone plate diffraction requires rho and incidence from vacuum')
        return self.get_amplitude_grating(
            E, beamInDotNormal, rho, order, beamInDotG=beamInDotG,
            polarization=polarization, perRay=perRay, calculator=calculator, ucl=ucl)

    get_amplitudes = get_amplitude


class MultilayerGrating(GratingDiffraction, Multilayer):
    """Laminar diffraction from independent stacks on the ridge and groove.

    Use :meth:`get_amplitude` with *rho* in lines/mm, *aspect* the
    land fraction (default 0.5), and *depth* the substrate relief in mm.
    Ray tracing uses the local density and land fraction from a laminar OE
    with ``propagationMode='rays'``. The external grating equation is unchanged.
    """

    hiddenParams = Multilayer.hiddenParams | {'idThickness', 'ridge', 'repeats'}

    def __init__(self, substrate=None, ridge=None, groove=None, repeats=None,
                 preset='coated', truncation=None, openCLWorkGroupSize='auto',
                 name='', geom='reflected', substThickness=None,
                 tLayer=None, tThickness=0., bLayer=None, bThickness=0.,
                 nPairs=1, grooveRepeats=None, **kwargs):
        """
        *tLayer*, *tThickness*, *bLayer*, *bThickness*, *nPairs*, *substrate*
            The same bilayer as in :class:`Multilayer`. The bottom layer
            touches the substrate. Thicknesses are in Å. Materials may be
            Material instances or element symbols. None denotes vacuum in a
            layer. Interfaces are sharp and vertical sidewalls are bare.

        *ridge*, *groove*, *grooveRepeats*
            For arbitrary stacks, supply a bottom-to-top sequence of
            ``(material, vertical thickness in Å)`` for one repeat. An explicit
            *ridge* replaces the bilayer. A custom *groove* repeats *nPairs*
            times unless *grooveRepeats* is set.

        *preset*
            'coated' deposits the ridge sequence on both surfaces, offset by
            *depth*. 'etched' leaves the ridge stack alone on a flat substrate
            (etched through to the substrate). 'checkerboard' offsets identical
            bilayers by one layer and requires equal layer thicknesses. These
            last two presets determine the substrate relief themselves.
            'custom' accepts independent sequences at an arbitrary *depth*,
            including empty grooves. Omitted *depth* means zero for coated
            and custom stacks. Phase is referenced to the substrate ridge.

        *geom*, *substThickness*
            Select reflection or transmission as in Grating. The residual
            substrate thickness below the patterned stack is in Å. The
            repeated layers are additional to this thickness.

        *repeats*
            Legacy repeat count or (ridge, groove) pair for custom stacks.

        *truncation*
            Keep every Fourier order from -truncation to +truncation, including
            evanescent waves. With None, select ±7, ±8, ±9, ±11 or ±15 per
            ray and order for the three bilayer presets using omitted
            coupling and proximity to a Bragg peak. Lossless stacks share
            the widest prediction across both beams and all orders. Custom
            stacks default to ±7. An integer fixes the range for all rays.
            Check convergence for each geometry.

        Example for 50 Cr/C pairs with a 7.5 nm substrate step::

            mg = MultilayerGrating(substrate='Si', tLayer='C', tThickness=57.75,
                                   bLayer='Cr', bThickness=47.25, nPairs=50)
            s, p = mg.get_amplitude(3000., np.sin(np.deg2rad(0.87)),
                                    rho=1200, aspect=0.26, depth=7.5e-6,
                                    order=[-1, 0, 1])
        """
        from .grating_multilayer import material, stack
        from .. import is_valid_uuid
        if preset not in ('coated', 'etched', 'checkerboard', 'custom'):
            raise ValueError('Unknown multilayer grating preset')
        if substrate is None:
            raise ValueError('A multilayer grating requires a substrate')
        unexpected = kwargs.keys() - {'bl', 'uuid'}
        if unexpected:
            raise TypeError('Unexpected multilayer parameters: ' + ', '.join(sorted(unexpected)))
        if repeats is not None:
            if nPairs != 1 or grooveRepeats is not None:
                raise ValueError('Use nPairs and grooveRepeats or the legacy repeats.')
            if isinstance(repeats, (tuple, list)):
                nPairs, grooveRepeats = repeats
            else:
                nPairs = repeats
        if preset != 'custom' and (groove is not None or grooveRepeats is not None):
            raise ValueError('Only custom stacks accept a separate groove')
        if not 0 < index(nPairs) <= 2**31-1 or (
                grooveRepeats is not None and not 0 < index(grooveRepeats) <= 2**31-1):
            raise ValueError('Expected positive 32-bit repeat counts')

        bilayer = (tLayer is not None or bLayer is not None or
                   tThickness != 0 or bThickness != 0)
        if bilayer and ridge is not None:
            raise ValueError('Specify either a bilayer or an explicit ridge stack.')
        self._ridge = None if bilayer else stack(() if ridge is None else ridge)
        self.groove = None if groove is None else stack(groove)
        if self._ridge is not None and len(self._ridge) == 2:
            # Older scripts specify the same bilayer in deposition order.
            (bLayer, bThickness), (tLayer, tThickness) = self._ridge
            self._ridge = None
            bilayer = True
        if bilayer:
            if not (0 < tThickness < np.inf and 0 < bThickness < np.inf):
                raise ValueError('Both layer thicknesses must be positive and finite.')
        elif not (self._ridge or self.groove):
            raise ValueError('At least one stack must contain layers')

        def resolve(value):
            # Multilayer resolves beamline references when the layer is read.
            bl = kwargs.get('bl')
            if isinstance(value, str) and bl is not None and (
                    value in bl.matnamesToUUIDs or is_valid_uuid(value)):
                return value
            return material(value)

        super().__init__(tLayer=resolve(tLayer), tThickness=tThickness,
                         bLayer=resolve(bLayer), bThickness=bThickness,
                         nPairs=nPairs, substrate=resolve(substrate), name=name,
                         geom=geom, substThickness=substThickness, **kwargs)
        self._set_grating_parameters(truncation, openCLWorkGroupSize, 7)
        self.preset = preset
        self.grooveRepeats = grooveRepeats
        if preset == 'checkerboard' and (
                len(self.ridge) != 2 or self.ridge[0][1] != self.ridge[1][1]):
            raise ValueError('Checkerboard requires two equally thick layers')

    # Binary doubling needs only one period. Keep the inherited thickness
    # arrays available as constant views, even for millions of repeats.
    def set_dti(self):
        if hasattr(self, 'tThicknessHigh'):
            self.dti = np.broadcast_to(self.tThickness, (self.nPairs,))

    def set_dbi(self):
        if hasattr(self, 'bThicknessHigh'):
            self.dbi = np.broadcast_to(self.bThickness, (self.nPairs,))

    @property
    def ridge(self):
        if self._ridge is not None:
            return self._ridge
        return ((self.bLayer, self.bThickness), (self.tLayer, self.tThickness))

    @property
    def repeats(self):
        count = self.nPairs if self.grooveRepeats is None else self.grooveRepeats
        return self.nPairs, count

    def get_amplitude(self, E, beamInDotNormal, x=None, y=None, ucl=None,
                      *, rho=None, order=1, polarization=('s', 'p'),
                      fromVacuum=True, **geometry):
        """Diffract at *rho* lines/mm, or evaluate the unpatterned bilayer
        as a regular multilayer when no line density is supplied.
        """
        if not fromVacuum:
            raise ValueError('Grating diffraction requires incidence from vacuum')
        if rho is None:
            if self._ridge is not None:
                raise ValueError('An explicit ridge stack requires a line density')
            pols = _polarization_indices(polarization)
            fields = super().get_amplitude(E, beamInDotNormal, x, y, ucl, **geometry)
            return fields[pols[0]], fields[pols[-1]]
        return self.get_amplitude_grating(
            E, beamInDotNormal, rho, order, ucl=ucl, polarization=polarization, **geometry)

    def substrate_depth(self, depth):
        if self.preset == 'checkerboard':
            return self.ridge[0][1]*1e-7
        if self.preset == 'etched':
            return 0.
        return 0. if depth is None else depth

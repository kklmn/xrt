"""Checks of the projected laminar and blazed grating solvers."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from xrt.backends import raycing
from xrt.backends.raycing import materials as rm, oes as roe
from xrt.backends.raycing.materials import elemental, grating_blazed, grating_reduced
from xrt.backends.raycing.physconsts import CHBAR
from xrt.backends.raycing.sources import Beam


# Full eigenmode amplitudes for semi-infinite Ni at truncation 45.
# The archive includes the script that regenerates these two scans.
REFERENCE = Path(__file__).parent / 'misc' / 'laminar_Ni_N45.npz'


def projected_reference(substrate, energies, angles, density, aspect, size, truncation,
                        tm=False):
    """Independently form the projected matrices and match their eigenmodes."""
    orders = np.arange(-truncation, truncation+1)
    count = 4 if size == 8 else size-8
    p = -np.arange(count)
    omitted = np.flatnonzero(~np.isin(orders, p))
    delta = orders[omitted, None] - p[:4]
    land = aspect*np.sinc(aspect*(orders[:, None]-orders))
    first = land[np.ix_(omitted, p[:4]+truncation)]/delta
    if size != 8:
        second = (land[np.ix_(omitted, omitted)] @ first)/delta
        first = np.column_stack([first, second])
    # An SVD spans the same space with a different orthonormal basis.
    basis = np.zeros((len(orders), size))
    basis[p+truncation, :count] = np.eye(count)
    basis[omitted, count:] = np.linalg.svd(first, full_matrices=False)[0]
    result = []
    chi = substrate.get_refractive_index(energies).conj()**2-1
    for e, angle, rho, contrast in zip(energies, angles, density, chi):
        x = np.cos(angle) + orders*2*np.pi*CHBAR*1e-7*rho/e
        b = np.sqrt(1-x*x+0j)
        a = basis.T @ (np.diag(1-x*x) + contrast*land) @ basis
        vacuum = basis.T @ np.diag(b) @ basis
        eigenvalues, modes = np.linalg.eig(a)
        q = np.sqrt(eigenvalues)
        q = np.where(q.imag < 0, -q, q)
        if tm:
            # Invert the full permittivity matrix before projecting it.
            # Start at the TE eigenmode solution and solve dense systems
            # independently of the block sweeps and cached spectrum.
            eye = np.eye(len(orders))
            m = basis.T @ (eye - contrast/(1+contrast)*land) @ basis
            h = basis.T @ (eye - np.diag(x) @ np.linalg.solve(
                eye + contrast*land, np.diag(x))) @ basis
            y = (modes*q) @ np.linalg.inv(modes)
            for _ in range(2):
                product = h @ np.linalg.solve(y, m)
                y = 0.5*y + 0.25*(product + product.T)
            field = np.linalg.solve(vacuum + y, 2*vacuum[:, 0])
        else:
            field = modes @ np.linalg.solve(vacuum @ modes + modes*q, 2*vacuum[:, 0])
        field[0] -= 1
        flux = np.sqrt(b[p+truncation].real/b[truncation].real)
        result.append(np.conj(field[:count]*np.exp(1j*np.pi*aspect*p))*flux)
    return np.array(result).T


class ReducedGratingTests(unittest.TestCase):
    def setUp(self):
        self.substrate = elemental.Ni()
        self.args = dict(depth=np.inf, aspect=0.6, rho=800., polarization=('s',),
                         order=(0, -1, -2, -3))
        self.normal = np.sin(np.deg2rad(2.))

    def test_truncation_defaults_and_overrides(self):
        self.assertEqual(rm.Grating().truncation, 15)
        for solver in ('auto', '4+4', '4+4+4', '8+4+4', '16+4+4'):
            with self.subTest(solver=solver):
                self.assertEqual(rm.Grating(reducedSolver=solver).truncation, 25)
                explicit = rm.Grating(reducedSolver=solver, truncation=15)
                self.assertEqual(explicit.truncation, 15)

    def test_complex_amplitude_matches_projected_eigenmodes(self):
        energies = np.array([100., 200., 500., 850., 1000.])
        angles = np.deg2rad([2.1, 1.9, 2., 2.2, 1.8])
        density = np.array([800., 740., 810., 820., 800.])
        for solver, size in [('4+4', 8), ('4+4+4', 12)]:
            with self.subTest(solver=solver):
                expected = projected_reference(
                    self.substrate, energies, angles, density, 0.6, size, 25)
                material = rm.Grating(substrate=self.substrate, reducedSolver=solver)
                with patch.object(material, 'get_amplitude_grating_numpy',
                                  side_effect=AssertionError('unexpected full solve')):
                    s, p = material.get_amplitude(
                        energies, np.sin(angles), **dict(self.args, rho=density))
                np.testing.assert_allclose(s, expected, atol=2e-7, rtol=0)
                np.testing.assert_array_equal(s, p)

    def test_two_tm_updates_from_shared_te(self):
        material = rm.Grating(substrate=self.substrate, reducedSolver='4+4+4')
        energies = np.array([100., 200., 500., 850., 1000.])
        angles = np.deg2rad([2.1, 1.9, 2., 2.2, 1.8])
        density = np.array([800., 740., 810., 820., 800.])
        args = dict(self.args, E=energies, beamInDotNormal=np.sin(angles), rho=density)
        grating_reduced._tm_projection.cache_clear()
        te = material.get_amplitude(**args)
        self.assertEqual(grating_reduced._tm_projection.cache_info().misses, 0)
        del args['polarization']
        with patch.object(grating_reduced, '_admittance',
                          wraps=grating_reduced._admittance) as root:
            s, p = material.get_amplitude(**args)
        root.assert_called_once()
        expected = projected_reference(
            self.substrate, energies, angles, density, 0.6, 12, 25, tm=True)
        np.testing.assert_array_equal(s, te[0])
        np.testing.assert_allclose(p, expected, atol=2e-7, rtol=0)
        self.assertGreater(np.max(abs(p-s)), 1e-3)
        tm = material.get_amplitude(**args, polarization=('p',))
        np.testing.assert_array_equal(tm, (p, p))
        self.assertEqual(grating_reduced._tm_projection.cache_info().misses, 1)

    def test_higher_orders_against_projected_and_full_eigenmodes(self):
        energies = np.array([200., 320., 500., 850., 1000.])
        angles = np.deg2rad([1.8, 1.9, 2., 2.1, 2.])
        density = np.full_like(energies, 800.)
        with np.load(REFERENCE) as scan:
            reference = scan['sp']
        kwargs = dict(self.args, polarization=('s', 'p'))
        for solver, count in [('8+4+4', 8), ('16+4+4', 16)]:
            with self.subTest(solver=solver):
                g = rm.Grating(substrate=self.substrate, reducedSolver=solver)
                actual = np.array(g.get_amplitude(
                    energies, np.sin(angles), **dict(kwargs, order=-np.arange(count))))
                for pol in (0, 1):
                    expected = projected_reference(
                        self.substrate, energies, angles, density, 0.6, count+8, 25, tm=pol)
                    np.testing.assert_allclose(actual[pol], expected, atol=2e-6, rtol=0)
                np.testing.assert_allclose(actual[:, 4:], reference[:, 4:count],
                                           atol=5e-4, rtol=0)

    def test_auto_selects_one_basis_for_the_requested_orders(self):
        auto = rm.Grating(substrate=self.substrate, reducedSolver='auto')
        for order, solver in [(0, '8+4+4'), (3, '8+4+4'), (4, '8+4+4'),
                              (7, '8+4+4'), (8, '16+4+4'), (15, '16+4+4')]:
            fixed = rm.Grating(substrate=self.substrate, reducedSolver=solver)
            with self.subTest(order=order):
                args = dict(self.args, rho=[800., -800., 800., -800.],
                            order=[-order, order, 0, order], polarization=('s', 'p'))
                scan = np.array(fixed.get_amplitude(500., self.normal, **args))
                np.testing.assert_array_equal(auto.get_amplitude(500., self.normal, **args),
                                              scan)
                actual = auto.get_amplitude(500., self.normal, calculator=True,
                                            perRay=True, **args)
                np.testing.assert_allclose(actual, scan.diagonal(axis1=1, axis2=2),
                                           rtol=0, atol=1e-12)
                self.assertEqual(auto.reducedSolver, 'auto')

    def test_larger_solver_limits(self):
        for solver, minimum, highest in [('8+4+4', 8, 7), ('16+4+4', 15, 15)]:
            with self.subTest(solver=solver):
                g = rm.Grating(substrate=self.substrate, reducedSolver=solver,
                               truncation=minimum-1)
                with self.assertRaisesRegex(ValueError, 'truncation'):
                    g.get_amplitude(500., self.normal, **self.args)
                g.truncation = minimum
                values = g.get_amplitude(500., self.normal,
                                         **dict(self.args, order=-highest))
                self.assertTrue(np.isfinite(values).all())
                g.truncation = 25
                with self.assertRaisesRegex(ValueError, 'magnitude'):
                    g.get_amplitude(500., self.normal, **dict(self.args, order=highest+1))
        g = rm.Grating(substrate=self.substrate, reducedSolver='auto', truncation=25)
        with self.assertRaisesRegex(ValueError, 'magnitude'):
            g.get_amplitude(500., self.normal, **dict(self.args, order=-16))

    def test_tm_efficiency_against_full_fourier_solver(self):
        material = rm.Grating(substrate=self.substrate, reducedSolver='4+4+4',
                              truncation=15)
        energies = np.array([100., 125., 200., 500., 1000.])
        args = dict(self.args, polarization=('s', 'p'))
        s, p = material.get_amplitude(energies, self.normal, **args)
        with np.load(REFERENCE) as scan:
            reference = scan['tm']
        # For this Ni scan the largest efficiency error is about 0.0021.
        np.testing.assert_allclose(abs(p)**2, abs(reference)**2, atol=0.0025, rtol=0)
        self.assertLess(abs(p-reference).mean(), abs(s-reference).mean())

    def test_order_selection_mirroring_and_calculator(self):
        for solver in ('4+4', '4+4+4'):
            material = rm.Grating(substrate=self.substrate, reducedSolver=solver)
            args = dict(self.args)
            if solver == '4+4+4':
                del args['polarization']
            scan = np.array(material.get_amplitude(500., self.normal, **args))
            selected = dict(args, rho=[-800., 800., 800., -800., 800.],
                            order=[3, -2, -1, 0, -2], perRay=True)
            actual = material.get_amplitude(
                500., -self.normal, calculator=True, **selected)
            np.testing.assert_allclose(actual, scan[:, [3, 2, 1, 0, 2]], atol=1e-13)
            m = np.arange(4)
            mirror = material.get_amplitude(
                500., self.normal, beamInDotG=-np.sqrt(1-self.normal**2),
                **dict(args, order=m))
            np.testing.assert_allclose(
                mirror, scan*np.exp(-2j*np.pi*0.6*m), atol=1e-13)
            closed = material.get_amplitude(
                300., self.normal, **dict(args, order=1))
            np.testing.assert_array_equal(closed, 0.)
            skew = material.get_amplitude(
                300., 0.001*self.normal, beamInDotG=0.001*np.sqrt(1-self.normal**2),
                **dict(args, order=-1))
            np.testing.assert_array_equal(skew, 0.)

    def test_reuses_geometry_and_handles_large_batches(self):
        material = rm.Grating(substrate=self.substrate, reducedSolver='4+4+4',
                              substRoughness=2.)
        grating_reduced._projection.cache_clear()
        args = dict(self.args, order=-1, polarization=('s', 'p'))
        energies = np.linspace(100., 1000., 2079)
        amp = np.array(material.get_amplitude(energies, self.normal, **args))
        self.assertTrue(np.isfinite(amp).all())
        for i in (0, -1):
            scalar = material.get_amplitude(energies[i], self.normal, **args)
            np.testing.assert_allclose(amp[:, i], scalar, atol=1e-12)
        self.assertEqual(grating_reduced._projection.cache_info().misses, 1)

    def test_physical_domain_validation(self):
        with self.assertRaisesRegex(ValueError, 'reducedSolver'):
            rm.Grating(reducedSolver='4+8')
        for solver, small in [('4+4', 3), ('4+4+4', 5)]:
            material = rm.Grating(substrate=self.substrate, reducedSolver=solver)
            if solver == '4+4':
                for pol in [('p',), ('s', 'p')]:
                    with self.assertRaisesRegex(ValueError, 'polarization'):
                        material.get_amplitude(
                            500., self.normal, **dict(self.args, polarization=pol))
            for options in [dict(depth=-1e-6), dict(order=-4),
                            dict(depth=None, aspect=None, blaze=0.02, antiblaze=np.pi/2)]:
                with self.assertRaises(ValueError):
                    material.get_amplitude(500., self.normal, **dict(self.args, **options))
            material.truncation = small
            with self.assertRaisesRegex(ValueError, 'truncation'):
                material.get_amplitude(500., self.normal, **self.args)

    def test_laminar_layers_against_rk45(self):
        # Check the three possible orderings of the two interior interfaces.
        args = dict(self.args, E=[200., 500., 900.], beamInDotNormal=self.normal,
                    polarization=('s', 'p'), order=(0, -1, -3, -7))
        for depth, film in ((85, 0), (85, 20), (20, 20), (10, 20)):
            materials = dict(substrate=elemental.Si(), coating=elemental.Au(),
                             cThickness=10*film, truncation=25)
            full = rm.Grating(**materials, integrationTolerance=1e-7)
            reduced = rm.Grating(**materials, reducedSolver='16+4+4')
            args['depth'] = depth*1e-6
            with self.subTest(depth=depth, film=film), patch.object(
                    reduced, 'get_amplitude_grating_numpy',
                    side_effect=AssertionError('unexpected RK45 fallback')):
                actual = reduced.get_amplitude(**args)
                expected = full.get_amplitude(**args)
                np.testing.assert_allclose(actual, expected, atol=5e-4, rtol=0)

    def test_coated_blaze_against_rk45(self):
        materials = dict(substrate=elemental.Si(), coating=elemental.Au(),
                         cThickness=50.)
        args = dict(E=[200., 500., 1000.], beamInDotNormal=self.normal,
                    blaze=np.deg2rad(1.5), antiblaze=np.deg2rad(6.),
                    rho=800., order=(0, -1, -2, -3))
        # The full RK45 efficiency itself changes by 0.00071 between
        # these truncations. Compare like bases and check convergence.
        errors = []
        for n in (18, 25):
            full = rm.Grating(**materials, truncation=n, integrationTolerance=1e-7)
            reduced = rm.Grating(**materials, truncation=n, reducedSolver='16+4+4')
            with patch.object(reduced, 'get_amplitude_grating_numpy',
                              side_effect=AssertionError('unexpected RK45 fallback')):
                actual = np.array(reduced.get_amplitude(**args))
            expected = np.array(full.get_amplitude(**args))
            np.testing.assert_allclose(actual, expected, atol=0.002, rtol=0)
            errors.append(np.max(abs(abs(actual)**2 - abs(expected)**2)))
        self.assertLess(errors[0], 0.0008)
        self.assertLess(errors[1], 0.0003)
        self.assertLess(errors[1], errors[0])

    def test_flat_limit_matches_fresnel_film(self):
        energy = np.array([200., 500., 900.])
        k = energy/CHBAR
        film = elemental.Au()
        substrate = self.substrate.get_refractive_index(energy).conj()**2
        coating = film.get_refractive_index(energy).conj()**2
        normal = self.normal
        b = np.sqrt(normal**2 + coating - 1)
        c = np.sqrt(normal**2 + substrate - 1)
        for thickness in (0., 200.):
            g = rm.Grating(substrate=self.substrate, coating=film,
                           cThickness=thickness, reducedSolver='auto')
            values = g.get_amplitude(energy, normal, rho=800., order=[0, -1, -2],
                                     aspect=0.6, depth=0.)
            for result, y, z in zip(values, (b, b/coating), (c, c/substrate)):
                top = (normal-y)/(normal+y)
                bottom = (y-z)/(y+z)*np.exp(2j*k*b*thickness)
                amplitude = (top+bottom)/(1+top*bottom)
                reference = np.conj(amplitude*np.exp(-2j*k*normal*thickness))
                np.testing.assert_allclose(result[0], reference, atol=2e-11, rtol=0)
                np.testing.assert_allclose(result[1:], 0., atol=1e-12)

    def test_film_phase_and_zero_contrast(self):
        # Identical materials move the profile by t, with no new interface.
        energy = np.array([200., 500., 900.])
        orders = np.array([0, -1, -2])
        t = 120.
        bare = rm.Grating(substrate=self.substrate, reducedSolver='auto')
        coated = rm.Grating(substrate=self.substrate, coating=self.substrate,
                            cThickness=t, reducedSolver='auto')
        shift = orders[:, None]*2*np.pi*800e-7*CHBAR/energy
        tangent = np.sqrt(1-self.normal**2)
        beta = np.sqrt(self.normal**2 - shift*(2*tangent + shift))
        phase = np.exp(1j*(beta+self.normal)*energy*t/CHBAR)
        for profile in (dict(depth=85e-6, aspect=0.6), dict(depth=np.inf, aspect=0.6),
                        dict(blaze=np.deg2rad(1.5), antiblaze=np.deg2rad(6.))):
            args = dict(E=energy, beamInDotNormal=self.normal, rho=800., order=orders,
                        **profile)
            expected = np.array(bare.get_amplitude(**args))
            actual = coated.get_amplitude(**args)
            np.testing.assert_allclose(actual, expected*phase, atol=1e-12, rtol=0)
        vacuum = rm.Material('Ni', refractiveIndex=1.)
        coated.coating = vacuum
        np.testing.assert_allclose(coated.get_amplitude(**args), expected, atol=1e-12)
        coated.substrate, coated.coating = vacuum, self.substrate
        self.assertGreater(abs(coated.get_amplitude(**args)[0]).max(), 0.1)

    def test_layer_order_selection_and_polarizations(self):
        for profile in (dict(depth=85e-6, aspect=0.6), dict(depth=np.inf, aspect=0.6),
                        dict(blaze=np.deg2rad(1.5), antiblaze=np.deg2rad(6.))):
            m = rm.Grating(substrate=self.substrate, coating=elemental.Au(),
                           cThickness=70., reducedSolver='auto')
            args = dict(E=500., beamInDotNormal=self.normal, **profile)
            scan = np.array(m.get_amplitude(rho=800., order=-np.arange(8), **args))
            selected = dict(order=[0, -2, 3, -7, -2], rho=[800., 800., -800., 800., 800.],
                            perRay=True, calculator=True)
            for pol, expected in zip(('s', 'p'), scan):
                actual = m.get_amplitude(**args, **selected, polarization=(pol,))
                np.testing.assert_allclose(actual, (expected[[0, 2, 3, 7, 2]],)*2,
                                           atol=1e-11, rtol=0)
        # The infinite coated profile has one finite layer above the
        # original half-space and approaches it as thickness tends to zero.
        bare = rm.Grating(substrate=self.substrate, reducedSolver='auto')
        m.cThickness = 1e-7
        np.testing.assert_allclose(m.get_amplitude(500., self.normal, **self.args),
                                   bare.get_amplitude(500., self.normal, **self.args),
                                   atol=1e-8, rtol=0)

    def test_blazed_amplitudes_against_rk45(self):
        energies = np.array([200., 500., 1000.])
        material = rm.Grating(substrate=self.substrate, reducedSolver='auto')
        full = rm.Grating(substrate=self.substrate, truncation=18, integrationTolerance=1e-7)
        for blaze, back in [(1.5, 6.), (6., 1.5)]:
            args = dict(E=energies, beamInDotNormal=self.normal, rho=800.,
                        blaze=np.deg2rad(blaze), antiblaze=np.deg2rad(back),
                        order=(0, -1, -2, -3))
            with self.subTest(blaze=blaze), patch.object(
                    material, 'get_amplitude_grating_numpy',
                    side_effect=AssertionError('unexpected RK45 fallback')):
                actual = np.array(material.get_amplitude(**args))
                expected = np.array(full.get_amplitude(**args))
                np.testing.assert_allclose(actual, expected, atol=0.003, rtol=0)
                np.testing.assert_allclose(abs(actual)**2, abs(expected)**2,
                                           atol=0.0007, rtol=0)

    def test_blazed_per_ray_order_and_incidence_reversal(self):
        angles = dict(blaze=np.deg2rad(1.5), antiblaze=np.deg2rad(6.))
        g = rm.Grating(substrate=self.substrate, reducedSolver='auto')
        args = dict(E=500., beamInDotNormal=self.normal, **angles)
        scan = np.array(g.get_amplitude(rho=800., order=-np.arange(8), **args))
        selected = dict(order=[0, -2, 3, -7, -2], rho=[800., 800., -800., 800., 800.],
                        perRay=True, calculator=True)
        for pol, expected in zip(('s', 'p'), scan):
            actual = g.get_amplitude(**args, **selected, polarization=(pol,))
            np.testing.assert_allclose(actual, (expected[[0, 2, 3, 7, 2]],)*2,
                                       atol=1e-11, rtol=0)
        # Reversing the incident direction and orders is equivalent to
        # exchanging the two facets, including their phases at the crest.
        reversedBeam = g.get_amplitude(
            rho=800., order=np.arange(4), beamInDotG=-np.sqrt(1-self.normal**2), **args)
        reversedProfile = g.get_amplitude(
            500., self.normal, rho=800., order=-np.arange(4),
            blaze=angles['antiblaze'], antiblaze=angles['blaze'])
        np.testing.assert_allclose(reversedBeam, reversedProfile, atol=0.003, rtol=0)
        self.assertGreater(abs(reversedBeam[0][1]-scan[0, 1]), 0.1)

    def test_blazed_slow_sign_convergence_near_cutoff(self):
        # The vacuum operator for this scan needs more than seven iterations.
        # Check its outgoing subspace independently by diagonalization.
        energy = np.array([800., 813.9, 814., 814.5, 850.])
        coeffs = grating_blazed._geometry(
            '8+4+4', 25, np.deg2rad(1.5), np.deg2rad(6.))[-1]
        normal = np.full_like(energy, self.normal)
        step = 2*np.pi*CHBAR*1e-7*400./energy
        args = coeffs, normal, np.sqrt(1-normal**2), step, 0.
        actual, failed = grating_blazed._admittance(*args, sign=1)
        self.assertFalse(failed.any())
        z, scale = grating_blazed._operator(*args)
        n = z.shape[-1]//2
        for i, matrix in enumerate(z):
            roots, vectors = np.linalg.eig(matrix*grating_blazed._ROTATION)
            modes = vectors[:, roots.real > 0]
            expected = scale[i]*(modes[n:] @ np.linalg.inv(modes[:n]))
            np.testing.assert_allclose(actual[i], expected, atol=1e-10, rtol=0)

    def test_blazed_retry_only_failed_rays(self):
        g = rm.Grating(substrate=self.substrate, reducedSolver='auto')
        args = dict(rho=800., order=-1, blaze=np.deg2rad(1.5), antiblaze=np.deg2rad(6.))
        # At 5 degrees and 750 eV the rotated sign picks the wrong mode count.
        # Substitute known amplitudes to check the subset and scatter operation.
        expected = g.get_amplitude(200., self.normal, **args)
        with patch.object(g, 'get_amplitude_grating_numpy',
                          return_value=np.zeros((2, 1, 51), complex)) as solve:
            actual = g.get_amplitude([200., 750.], [self.normal, np.sin(np.deg2rad(5.))],
                                     **args)
        solve.assert_called_once()
        np.testing.assert_allclose(solve.call_args.args[0][:, 0]*CHBAR, [750.])
        np.testing.assert_allclose(np.array(actual)[:, 0], expected, atol=1e-12)
        np.testing.assert_array_equal(np.array(actual)[:, 1], 0.)

    def test_reduced_ray_tracing(self):
        beam = Beam(nrays=3)
        beam.state[:] = 1
        beam.z[:] = 0.001
        beam.E[:] = [200., 320., 500.]
        beam.c[:] = -self.normal
        beam.b[:] = np.sqrt(1-self.normal**2)
        beam.Jss[:] = beam.Jpp[:] = 0.5
        for solver, pol, order in [('4+4', ('s',), -1), ('4+4+4', ('s', 'p'), -1),
                                   ('auto', ('s', 'p'), -7), ('auto', ('s', 'p'), -15)]:
            material = rm.Grating(substrate=self.substrate, reducedSolver=solver)
            for cls, shape in (
                    (roe.LaminarGrating, dict(aspect=0.6, depth=np.inf)),
                    (roe.BlazedGrating, dict(blaze=np.deg2rad(1.5), antiblaze=np.deg2rad(6.)))):
                with self.subTest(solver=solver, order=order, grating=cls.__name__):
                    oe = cls(bl=raycing.BeamLine(), rho=800., order=order,
                             propagationMode='rays', material=material, **shape)
                    reflected, _ = oe.reflect(beam)
                    s, p = material.get_amplitude(
                        beam.E, self.normal, rho=800., order=order, polarization=pol, **shape)
                    self.assertTrue(np.all(abs(p) > 0))
                    np.testing.assert_allclose(reflected.Jss, 0.5*abs(s)**2, atol=1e-12)
                    np.testing.assert_allclose(reflected.Jpp, 0.5*abs(p)**2, atol=1e-12)

    def test_strong_coupling_and_vacuum(self):
        for solver in ('4+4', '4+4+4'):
            material = rm.Grating(substrate=elemental.Au(), reducedSolver=solver)
            s, _ = material.get_amplitude(
                113.622144015, np.sin(np.deg2rad(1.60051136)),
                **dict(self.args, aspect=0.2, rho=148.59548767))
            self.assertTrue(0 < np.sum(abs(s)**2) < 1)
            material.substrate = rm.Material('Ni', refractiveIndex=1.)
            amplitudes = material.get_amplitude(500., self.normal, **self.args)
            np.testing.assert_array_equal(amplitudes, 0.)


if __name__ == '__main__':
    unittest.main()

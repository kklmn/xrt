"""Numerical checks for the local bent Laue fan study."""
import importlib.util
import unittest

import numpy as np
from scipy.special import ndtr, roots_legendre

from tests.raycing.study_bent_laue_branches import branch_populations, ray_branches
from tests.raycing.study_bent_laue_fan import FanSampler, Patch
from xrt.backends.raycing.materials import CrystalSi, crystals
from xrt.backends.raycing.materials.crystal import isPyTTE
from xrt.backends.raycing.materials.laue_volume import endpoint_branches, sample_depth


@unittest.skipUnless(isPyTTE, 'pyTTE is unavailable')
class BentFanTests(unittest.TestCase):
    def test_sagittal_example_packet_moments(self):
        # Local diffraction-plane moments for the geometry of the sagittal
        # bending example. Compare spectral differentiation with an exit FFT.
        crystal = CrystalSi(t=0.5, geom='Laue reflected')
        patch = Patch.from_crystal(crystal, 30000., np.radians(-35.), -25000., 500.)
        sigma = 2.  # rms angular spread in microradians
        spread = abs(patch.t*patch.d_per_urad)*sigma
        variance = spread**2 - 0.5j*patch.lateral*patch.width*patch.t
        half = int(np.ceil(9*abs(variance)/spread))
        dq = np.arange(-half, half+1)
        beam = np.exp(-0.25*dq**2/variance)
        transfer = patch.transfer(patch.frequency(0.)+dq, returnDerivative=True)
        field = beam*transfer[:2]
        derivative = beam*(transfer[2:] - 0.5*dq/variance*transfer[:2])
        power = np.sum(abs(field)**2, axis=1)
        mean = -np.sum(field.conj()*derivative, axis=1).imag/power
        rms = np.linalg.norm(1j*derivative-mean[:, None]*field, axis=1)/np.sqrt(power)

        f, profile = patch.packets([0.], sigma)
        weights = profile[:, 0]/profile[:, 0].sum(axis=1, keepdims=True)
        centroid = weights @ f
        width = np.sqrt(np.sum(weights*(f-centroid[:, None])**2, axis=1))
        np.testing.assert_allclose([mean, rms], [centroid, width], rtol=0, atol=1e-8)

        # The ray approximation loses interference between nearby branches.
        # Integrate its conditional distribution over this same incident packet.
        chirp = patch.lateral*patch.width*patch.t
        effective = abs(variance)/spread
        x = chirp*dq/(4*spread**2*effective**2)
        for i, factor in enumerate((1., patch.pi_factor)):
            paths = endpoint_branches(
                patch.d0+dq/patch.t, patch.gradient, patch.B*factor,
                patch.H*factor, patch.t, transfer[i], transfer[i+2])
            mass = paths.probability*abs(field[i])**2
            pos = paths.position+x
            center = np.average(pos, weights=mass)
            size = np.sqrt(np.average((pos-center)**2, weights=mass)
                           + 1/(4*effective**2))
            self.assertLess(abs(center-centroid[i])*patch.width, 0.1)
            self.assertLess(abs(size/width[i]-1), 0.06)

    def test_transfer_at_bragg(self):
        energy = 50000.
        alpha = np.radians(44.)
        crystal = crystals.Si(hkl=(1, 1, 1), t=5., geom='Laue reflected')
        theta = crystal.get_Bragg_angle(energy)
        patch = Patch.from_crystal(crystal, energy, alpha, 10000.)
        ref = crystal.get_amplitude_pytte_numpy(
            energy, -np.cos(theta+alpha), -np.cos(theta-alpha), -np.sin(theta),
            alphaAsym=alpha, Ry=10000., Rx=np.inf, inPlaneRotation=0.,
            returnDerivative=True)
        spectrum = patch.transfer(patch.frequency(0.), returnDerivative=True)
        np.testing.assert_allclose(spectrum[:, 0], ref, atol=2e-10)
        np.testing.assert_allclose(
            patch.transfer(patch.frequency(0.))[:, 0], ref[:2], atol=2e-10)

    @unittest.skipUnless(importlib.util.find_spec('mpmath'), 'requires mpmath')
    def test_point_and_finite_packet(self):
        # Direct real-space quadrature of the point response for a bent
        # asymmetric wafer. Check absolute flux as well as profile shape.
        crystal = crystals.Si(hkl=(1, 1, 1), t=0.1, geom='Laue reflected')
        patch = Patch.from_crystal(crystal, 30000., np.radians(-12.), -250.)
        f, field = patch.point_field(4096)
        ix = [1, 228, 1024, 2048, 3072, 4095]
        np.testing.assert_allclose(field[:, ix], patch.kummer(f[ix]), rtol=3e-6)

        angle, sigma = 122., 2.
        f, power = patch.packets([angle], sigma)
        x, w = roots_legendre(192)
        x = (x+1)/2
        spread = abs(patch.d_per_urad)*patch.t*sigma
        delta = f[:, None]-x
        packet = np.exp(-(spread*delta)**2 - 1j*patch.frequency(angle)*x
                        + 0.5j*patch.lateral*patch.width*patch.t*delta**2)
        weighted = patch.kummer(x)*(w/2)
        wave = weighted @ packet.T
        ref = abs(wave)**2*np.sqrt(2/np.pi)*spread*(f[1]-f[0])
        np.testing.assert_allclose(power[:, 0], ref, rtol=0, atol=ref.max()*1e-6)

        # Differentiating the Fourier kernel inserts -i*x. This also checks
        # the common phase and the sign of the displacement in the fan.
        q = patch.frequency(np.array([angle-10., angle, angle+10.]))
        transfer = patch.transfer(q, returnDerivative=True)
        expected = (weighted*(-1j*x)) @ np.exp(-1j*x[:, None]*q)
        np.testing.assert_allclose(transfer[2:], expected, atol=1e-7, rtol=0)

    def test_two_resolved_branches(self):
        crystal = crystals.Si(hkl=(1, 1, 1), t=0.5, geom='Laue reflected')
        patch = Patch.from_crystal(crystal, 30000., 0., 10000.)
        f, power = patch.packets([10.], 1.)
        for pol in (0, 1):
            y = power[pol, 0]
            peaks = [f[side][y[side].argmax()] for side in (f < 0.5, f >= 0.5)]
            self.assertLess(y[np.argmin(abs(f-0.5))], 0.01*y.max())
            predicted = np.sort(patch.branch_positions(10., pi=bool(pol)))
            np.testing.assert_allclose(peaks, predicted, atol=0.01)

    def test_branch_masses_against_coherent_packet(self):
        # Integrate the ray model over the same incident Gaussian as the
        # independent spatial FFT. Eliminate Monte Carlo noise, especially
        # for the ppm-level satellites of the thick asymmetric crystal.
        cases = [
            (30000., 0.5, 0., 10000., 10., 1.),
            (50000., 5., 44., 10000., 470., 2.),
            (30000., 0.1, -12., -250., 122., 2.)]
        for energy, t, alpha, radius, angle, sigma in cases:
            crystal = crystals.Si(hkl=(1, 1, 1), t=t, geom='Laue reflected')
            p = Patch.from_crystal(crystal, energy, np.radians(alpha), radius)
            f, power = p.packets([angle], sigma)
            spread = abs(p.t*p.d_per_urad)*sigma
            chirp = p.lateral*p.t*p.width
            effective = np.hypot(spread, chirp/(2*spread))
            u = np.linspace(-8., 8., 2049)
            q = p.frequency(angle) + effective*u
            offsets = angle + effective*u/(p.t*p.d_per_urad)
            # Conditional incident position at each detuning is Gaussian.
            x = chirp*u/(4*spread**2*effective)
            std = 1/(2*effective)
            weights = np.exp(-0.5*u**2)
            fields = p.transfer(q, returnDerivative=True)
            flux = abs(fields[:2])**2 * (weights/weights.sum())
            for pol in (0, 1):
                with self.subTest(thickness=t, polarization=pol):
                    paths = ray_branches(p, offsets, pi=bool(pol))
                    mass = paths.probability*flux[pol]
                    pos = paths.position + x
                    y = power[pol, 0]
                    self.assertAlmostEqual(mass.sum(), y.sum(), delta=1e-8)
                    mean = np.average(pos, weights=mass)
                    rms = np.sqrt(std**2 + np.average((pos-mean)**2, weights=mass))
                    ref = np.average(f, weights=y)
                    width = np.sqrt(np.average((f-ref)**2, weights=y))
                    self.assertLess(abs(mean-ref)*p.width, 0.003)
                    self.assertLess(abs(rms-width)*p.width, 0.005)
                    factor = p.pi_factor if pol else 1.
                    sampled = endpoint_branches(
                        p.d0 + offsets*p.d_per_urad, p.gradient,
                        p.B*factor, p.H*factor, p.t, fields[pol], fields[pol+2])
                    mass_d = sampled.probability*flux[pol]
                    pos_d = sampled.position + x
                    mean_d = np.average(pos_d, weights=mass_d)
                    rms_d = np.sqrt(std**2 + np.average((pos_d-mean_d)**2, weights=mass_d))
                    self.assertLess(abs(mean_d-ref)*p.width, 0.003)
                    self.assertLess(abs(rms_d-width)*p.width, 0.005)
                    if t == 0.5:
                        left = np.average(ndtr((0.5-pos)/std), weights=mass)
                        self.assertAlmostEqual(left, y[f < 0.5].sum()/y.sum(),
                                               delta=2e-5)
                    if t == 5.:
                        # The far edge is hundreds of microns from the peak.
                        self.assertAlmostEqual(mass[2].sum(), y[f > 0.75].sum(),
                                               delta=1e-8)


class BranchPopulationTests(unittest.TestCase):
    def test_turn_depth_and_polarization(self):
        # Perfect slab, d/w = 0.6. The two pure outgoing components exit
        # at f = 0.2 and 0.8. Their effective turning depths are reversed.
        d, b, t = 0.15, 0.1, 80.
        a = np.ones(20000, complex)
        common = -d/(t*(d*d+4*b*b))
        fields = (a, 2*a, (common-0.2j)*a, (common-0.8j)*2*a)
        rng = np.random.default_rng(123)
        for weights, expected in (((1., 0.), 0.8), ((0., 1.), 0.2),
                                  ((1., 1.), 0.32)):
            depth = sample_depth(d, 0., b, -b, 1., t, fields, weights, rng)
            self.assertAlmostEqual(depth.mean(), expected, delta=0.006)
        dark = endpoint_branches(0., 0., 0., 0., t, 0j, 0j)
        self.assertTrue(np.isfinite(dark.position).all())
        self.assertAlmostEqual(dark.probability.sum(), 1.)

    def test_flat_absorbing_modes(self):
        d = np.array([-0.3, 0., 0.3])
        b = 0.03-0.001j
        t = 450.
        paths = branch_populations(d, 0., b, -b, t)
        # In a homogeneous plate the two diffracted amplitudes have equal
        # entrance/exit mixing and opposite phase integrals.
        w = np.sqrt(d*d + 4*b*b)
        ratio = abs(np.exp(1j*t*w))**2
        np.testing.assert_allclose(paths.probability[0], ratio/(1+ratio))
        np.testing.assert_array_equal(paths.probability[2:], 0.)
        tiny = branch_populations(d, 1e-18, b, -b, t)
        np.testing.assert_allclose(paths.probability, tiny.probability, atol=1e-13)

    def test_nonabsorbing_projectors(self):
        d = np.array([-1., 0.2, 0.5])
        e = d-0.6
        paths = branch_populations(d, 0.01, 0.1, -0.1, 60., exchange=False)
        a, b = d/np.hypot(d, 0.2), e/np.hypot(e, 0.2)
        plus, minus = (1+a)*(1-b), (1-a)*(1+b)
        np.testing.assert_allclose(paths.probability[0], plus/(plus+minus))

    def test_mixed_inputs_and_sampling(self):
        d = np.array([0., 0.1, -2., 2.])
        g = np.array([0., 1e-16, -0.05, 0.05])
        b = np.array([[0.], [0.1]])
        paths = branch_populations(d, g, b, -b, 80.)
        self.assertEqual(paths.probability.shape, (4, 2, 4))
        self.assertTrue(np.all(paths.probability >= 0))
        np.testing.assert_allclose(paths.probability.sum(axis=0), 1.)
        np.testing.assert_allclose(paths.probability[:, 1, 2],
                                   paths.probability[[1, 0, 3, 2], 1, 3])
        many = branch_populations(np.full(20000, 0.1), 0., 0.1, -0.1, 80.)
        draws = many.sample(np.random.default_rng(21))
        self.assertAlmostEqual(np.mean(draws < 0.5), 0.5, delta=0.015)


class SamplingTests(unittest.TestCase):
    @unittest.skipUnless(isPyTTE, 'pyTTE is unavailable')
    def test_symmetric_plate_depth(self):
        from xrt.backends import raycing
        from xrt.backends.raycing import oes, sources

        self.addCleanup(np.random.set_state, np.random.get_state())
        crystal = CrystalSi(t=0.5, geom='Laue reflected', volumetricDiffraction='reduced')
        theta = crystal.get_Bragg_angle(30000.)
        beam = sources.Beam(64, forceState=1)
        beam.E[:] = 30000.
        for model in (oes.LauePlate, oes.BentLaueCylinder, oes.BentLaue2D):
            with self.subTest(plate=model.__name__):
                plate = model(bl=raycing.BeamLine(), material=crystal,
                              center=[0, 200, 0], pitch=np.pi/2+theta)
                result, local = plate.reflect(beam)
                self.assertTrue(np.isfinite(result.Jss).all())
                np.testing.assert_allclose(-local.z, local.laueDepth, atol=1e-10)
                if model is oes.LauePlate:
                    np.testing.assert_allclose(local.laueDepth, crystal.t/2, atol=1e-10)
                    np.testing.assert_allclose(
                        result.path, 200 + local.laueDepth/np.cos(theta), atol=1e-10)

    @unittest.skipUnless(isPyTTE, 'pyTTE is unavailable')
    def test_paired_volume_trace(self):
        from xrt.backends import raycing
        from xrt.backends.raycing import oes, sources

        state = np.random.get_state()
        self.addCleanup(np.random.set_state, state)
        crystal = CrystalSi(t=0.5, geom='Laue reflected')
        alpha = np.radians(-35.)
        plate = oes.BentLaue2D(
            bl=raycing.BeamLine(), material=crystal, center=[0, 200, 0],
            pitch=np.pi/2 + crystal.get_Bragg_angle(30000.) + alpha,
            alpha=alpha, Rm=-25000., Rs=500.)
        beam = sources.Beam(2048, forceState=1)
        beam.E[:] = np.linspace(29975., 30025., len(beam.x))
        beam.Jss[:], beam.Jpp[:] = 0.3, 0.7
        beam.x[:] = np.linspace(-0.25, 0.25, len(beam.x))

        def trace(mode):
            crystal.volumetricDiffraction = mode
            np.random.seed(2026)
            return plate.reflect(beam)

        original, uniform = trace(True)
        legacy, _ = trace('uniform')
        np.testing.assert_array_equal(original.Jss, legacy.Jss)
        control, local = trace('uniform-reduced')
        np.testing.assert_array_equal(uniform.laueDepth, local.laueDepth)
        branch, sampled = trace('reduced')
        np.testing.assert_allclose(control.Jss, branch.Jss, atol=1e-12)
        np.testing.assert_allclose(control.Jpp, branch.Jpp, atol=1e-12)
        self.assertTrue(np.all((sampled.laueDepth >= 0) & (sampled.laueDepth <= crystal.t)))
        self.assertGreater(sampled.laueDepth.std(), 1.3*local.laueDepth.std())
        self.assertGreater(np.max(abs(branch.c-control.c)), 1e-8)
        np.testing.assert_allclose(branch.a**2+branch.b**2+branch.c**2, 1., atol=1e-12)
        crystal.geom = 'Laue transmitted'
        with self.assertRaisesRegex(ValueError, 'Laue reflected'):
            trace('reduced')

    def test_interpolate_reflected_power(self):
        # Same incident flux, three times more reflection in the upper row.
        fan = FanSampler([0., 2.], np.array([0., 1.]),
                         np.array([[0.2, 0.], [0., 0.6]]))
        rng = np.random.default_rng(21)
        f, weight = fan.sample(np.ones(20000), rng)
        np.testing.assert_allclose(weight, 0.4)
        self.assertAlmostEqual(np.mean(f > 0.5), 0.75, delta=0.015)
        with self.assertRaises(ValueError):
            fan.sample([-0.1], rng)


if __name__ == '__main__':
    unittest.main()

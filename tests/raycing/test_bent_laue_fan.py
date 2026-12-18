"""Numerical checks for the local bent Laue fan study."""
import importlib.util
import unittest

import numpy as np
from scipy.special import ndtr, roots_legendre

from tests.raycing.study_bent_laue_branches import branch_populations, ray_branches
from tests.raycing.study_bent_laue_fan import FanSampler, Patch
from xrt.backends.raycing.materials import crystals
from xrt.backends.raycing.materials.crystal import isPyTTE


@unittest.skipUnless(isPyTTE, 'pyTTE is unavailable')
class BentFanTests(unittest.TestCase):
    def test_transfer_at_bragg(self):
        energy = 50000.
        alpha = np.radians(44.)
        crystal = crystals.Si(hkl=(1, 1, 1), t=5., geom='Laue reflected')
        theta = crystal.get_Bragg_angle(energy)
        patch = Patch.from_crystal(crystal, energy, alpha, 10000.)
        ref = crystal.get_amplitude_pytte_numpy(
            energy, -np.cos(theta+alpha), -np.cos(theta-alpha), -np.sin(theta),
            alphaAsym=alpha, Ry=10000., Rx=np.inf, inPlaneRotation=0.)
        np.testing.assert_allclose(
            patch.transfer(patch.frequency(0.))[:, 0], ref, atol=2e-10)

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
        wave = (patch.kummer(x)*(w/2)) @ packet.T
        ref = abs(wave)**2*np.sqrt(2/np.pi)*spread*(f[1]-f[0])
        np.testing.assert_allclose(power[:, 0], ref, rtol=0, atol=ref.max()*1e-6)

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
            flux = abs(p.transfer(q))**2 * (weights/weights.sum())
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
                    if t == 0.5:
                        left = np.average(ndtr((0.5-pos)/std), weights=mass)
                        self.assertAlmostEqual(left, y[f < 0.5].sum()/y.sum(),
                                               delta=2e-5)
                    if t == 5.:
                        # The far edge is hundreds of microns from the peak.
                        self.assertAlmostEqual(mass[2].sum(), y[f > 0.75].sum(),
                                               delta=1e-8)


class BranchPopulationTests(unittest.TestCase):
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

"""Shared WebGPU Fresnel interfaces and layer recursion versus NumPy FP64."""
import unittest

import numpy as np

from xrt.backends.raycing import materials as rm, mywgpu
from xrt.backends.raycing.materials import elemental as el
from xrt.backends.raycing.physconsts import CHBAR
from xrt.gui.commons.opticalmaterials import plate_transmission


class TestBatchLimits(unittest.TestCase):
    def test_binding_and_dispatch_limits(self):
        limits = {'max-buffer-size': 4096,
                  'max-storage-buffer-binding-size': 2048,
                  'max-compute-workgroups-per-dimension': 2}
        self.assertEqual(mywgpu._batch_limit(limits, 64, 160, 8), 12)
        self.assertEqual(mywgpu._batch_limit(limits, 8, 64, 8), 16)
        with self.assertRaises(ValueError):
            mywgpu._batch_limit(limits, 64, 64, 2056)


class TestWebGPUMultilayer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import wgpu
        except ImportError:
            raise unittest.SkipTest('Optional wgpu package not installed')
        try:
            adapter = wgpu.gpu.request_adapter_sync()
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc))
        if adapter is None:
            raise unittest.SkipTest('No WebGPU adapter')
        cls.gpu = mywgpu.XRT_WGPU(device=adapter.request_device_sync(),
                                  batch_size=257, workgroup_size=32)

    def compare(self, stack, energy, normal, single=False):
        expected = np.array(stack.get_amplitude(
            np.asarray(energy, dtype=np.float64), np.asarray(normal, dtype=np.float64),
            singlePass=single))
        actual = np.array(stack.get_amplitude(energy, normal, ucl=self.gpu,
                                              singlePass=single))
        self.check_fields(actual, expected)

    def check_fields(self, actual, expected, atol=5e-5):
        self.assertEqual(actual.dtype, np.complex64)
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)
        np.testing.assert_allclose(abs(actual)**2, abs(expected)**2,
                                   atol=min(2*atol, 8e-5), rtol=0)
        # A phase is ill-conditioned at zeros of the complex field.
        strong = abs(expected) > 1e-2
        difference = np.angle(actual[strong] * expected[strong].conj())
        np.testing.assert_allclose(difference, 0, atol=3e-4)

    def test_critical_interfaces(self):
        energy = 8050.
        for element in (el.Si, el.Au):
            m = element()
            n = m.get_refractive_index(energy)
            critical = np.sqrt(1. - n.real**2)
            normal = critical * np.linspace(.8, 1.2, 1025)
            for kind in ('mirror', 'thin mirror', 'plate', 'lens'):
                m.kind, m.t = kind, 1e-5
                for front in (True, False):
                    with self.subTest(element=element, kind=kind, front=front):
                        ref = m.get_amplitude(energy, -normal, front)
                        got = m.get_amplitude(energy, -normal, front, ucl=self.gpu)
                        self.check_fields(np.array(got[:2]), np.array(ref[:2]), 3e-6)
                        np.testing.assert_array_equal(got[2:], ref[2:])

    def test_weak_contrast_and_film_limit(self):
        # The real index would round to unity in FP32.
        m = el.Si(kind='mirror', refractiveIndex=complex(1. - 1e-9))
        ref = m.get_amplitude(8000., 1.)
        got = m.get_amplitude(8000., 1., ucl=self.gpu)
        np.testing.assert_allclose(got[:2], ref[:2], atol=0, rtol=2e-6)

        n = .99999
        m = el.Si(kind='thin mirror', refractiveIndex=complex(n), t=1e-6)
        critical = np.sqrt(1. - n**2)
        normal = critical * (1. + np.array([-1e-6, -1e-10, 1e-10, 1e-6]))
        ref = m.get_amplitude(8000., normal)
        got = m.get_amplitude(8000., normal, ucl=self.gpu)
        self.check_fields(np.array(got[:2]), np.array(ref[:2]), 2e-6)
        # At q=0 the NumPy film formula is 0/0. Compare its analytic limit.
        phase = 2j * 8000. / CHBAR * m.t * 1e7
        limit = -phase / (4. / critical * np.array([1., 1./n**2]) - phase)
        got = m.get_amplitude(8000., critical, ucl=self.gpu)
        np.testing.assert_allclose(got[:2], limit, atol=2e-6)

    def test_fp32_scan_inputs(self):
        # Promote before interpolation and Snell's subtraction, including
        # a broadcast energy-by-angle grid that crosses the Si cutoff.
        energy = np.linspace(7900., 8200., 15, dtype=np.float32)
        normal = np.linspace(.0037, .0041, 41, dtype=np.float32)[:, None]
        m = el.Si(kind='thin mirror', t=1e-5)
        ref = m.get_amplitude(energy.astype(float), normal.astype(float))
        got = m.get_amplitude(energy, normal, ucl=self.gpu)
        self.check_fields(np.array(got[:2]), np.array(ref[:2]), 3e-6)

    def test_plate_cutoff_and_long_path(self):
        m = el.Si(kind='plate')
        critical = np.sqrt(1. - m.get_refractive_index(8050.).real**2)
        for thickness, energy, normal in (
                (1e-6, np.full(515, 8050.), critical*np.linspace(.8, 1.2, 515)),
                (.1, np.linspace(8000., 20000., 515), np.linspace(.8, 1., 515))):
            ref = plate_transmission(m, energy, normal, thickness)
            got = plate_transmission(m, energy, normal, thickness, ucl=self.gpu)
            self.check_fields(got, ref, 3e-6)
            np.testing.assert_array_equal(got[ref == 0], 0.)

    def test_stack_critical_angles(self):
        energy = 8050.
        normal = np.concatenate([
            np.sqrt(2*(1. - m.get_refractive_index(energy).real)) *
            np.linspace(.9, 1.1, 513) for m in (el.C(), el.Si(), el.W(), el.Au())])
        for stack in (rm.Coated(coating=el.Au(), cThickness=200., substrate=el.Si(),
                                surfaceRoughness=1., substRoughness=2.),
                      rm.Multilayer(el.C(), 30., el.W(), 20., 5, el.Si(),
                                    idThickness=2., tThicknessLow=24.)):
            self.compare(stack, energy, normal)
            stack.geom, stack.substThickness = 'transmitted', 130.
            for single in (False, True):
                self.compare(stack, energy, normal, single)

    def test_energy_and_angle_scans(self):
        # Exercise non-multiple workgroups, a one-ray tail, then shrink
        # both the ray count and the number of pairs on the same runner.
        m = rm.Multilayer(el.C(), 30., el.W(), 20., 100, el.Si(), idThickness=2.)
        self.compare(m, np.linspace(200., 2000., 515), np.sin(np.deg2rad(4.5)))
        m.nPairs = 20
        self.compare(m, 8050., np.sin(np.deg2rad(np.linspace(.01, 3., 201))))
        m.tThicknessLow = 22.
        m.bThicknessLow = 14.
        self.compare(m, 8050., np.sin(np.deg2rad(np.linspace(.01, 3., 201))))

    def test_transmission(self):
        m = rm.Multilayer(el.C(), 52.5, el.Cr(), 52.5, 5, el.Si(),
                          geom='transmitted', substThickness=130.)
        for single in (True, False):
            self.compare(m, np.linspace(750., 1050., 57),
                         np.linspace(.4, .9, 57), single)
        m.substThickness = np.inf
        with self.assertRaisesRegex(ValueError, 'finite'):
            m.get_amplitude(8000., .5, ucl=self.gpu)

    def test_long_transmission_phase(self):
        m = rm.Multilayer(el.C(), 30., el.W(), 20., 100, el.Si(),
                          geom='transmitted', substThickness=1e6)
        for low, dtype in ((0., np.float64), (22., np.float32)):
            m.tThicknessLow = low
            self.compare(m, np.linspace(8000., 20000., 301).astype(dtype),
                         np.sin(np.deg2rad(np.linspace(80., 83., 301))).astype(dtype))

    def test_coating_and_scalar(self):
        m = rm.Coated(coating=el.Au(), cThickness=200., substrate=el.Si(),
                      surfaceRoughness=1., substRoughness=2.)
        self.compare(m, 850., .04)
        self.compare(m, np.linspace(700., 1200., 31), .04)
        m.geom = 'transmitted'
        m.substThickness = 200.
        self.compare(m, np.linspace(700., 1200., 31), .8, True)

    def test_singular_denominator_status(self):
        width = np.array([1.])
        with self.assertRaisesRegex(FloatingPointError, 'ray 0'):
            self.gpu.run_multilayer(width, width, (1., 1., 0., 0.),
                                    (0., -0.5, -0.5), 2., (0., 0.))

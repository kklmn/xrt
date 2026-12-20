"""WebGPU layer recursion versus the NumPy FP64 reference."""
import unittest

import numpy as np

from xrt.backends.raycing import materials as rm, mywgpu
from xrt.backends.raycing.materials import elemental as el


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
        self.assertEqual(actual.dtype, np.complex64)
        np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=0)
        np.testing.assert_allclose(abs(actual)**2, abs(expected)**2,
                                   atol=8e-5, rtol=0)
        # A phase is ill-conditioned at zeros of the complex field.
        strong = abs(expected) > 1e-2
        difference = np.angle(actual[strong] * expected[strong].conj())
        np.testing.assert_allclose(difference, 0, atol=3e-4)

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
            self.gpu.run_multilayer(width, width, 0., 0., (1., 1., -1., -1., 0., 0.))

"""Regression tests for the linear-strain crystal solvers."""
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from xrt.backends.raycing import materials as rm, myopencl as mcl
from xrt.backends.raycing.materials import crystals, pytte_reduced
from xrt.backends.raycing.materials.crystal import isPyTTE


class GradientExpansionTests(unittest.TestCase):
    def test_propagator(self):
        # Independent two-wave integration, including both signs of the
        # gradient, a crossing, off-resonant rays and a constant matrix.
        d0 = np.array([-0.4, 0.2, 3., -4., 0.3]) + 0.001j
        g = np.array([-0.05, 0.03, 0.02, -0.02, 0.])
        B = np.full_like(d0, 0.08-0.001j)
        for laue in (False, True):
            length = -80. if laue else 80.
            H = -B if laue else B
            start = 0. if laue else -length

            def rhs(z, fields):
                u, v = fields.reshape(2, -1)
                d = (d0+g*z)/2
                return 1j*np.concatenate((-d*u-B*v, H*u+d*v))

            y0 = np.concatenate((np.ones_like(d0), np.zeros_like(d0)))
            ref = solve_ivp(rhs, (start, start+length), y0, method='DOP853',
                            rtol=1e-12, atol=1e-14)
            self.assertTrue(ref.success)
            u, v = ref.y[:, -1].reshape(2, -1)
            for transmitted in ([False, True] if laue else [False]):
                result = pytte_reduced._propagate(
                    d0, g, B, H, length, laue, transmitted)
                expected = (u if transmitted else v) if laue else v/u
                np.testing.assert_allclose(result, expected, rtol=0, atol=3e-7)


@unittest.skipUnless(isPyTTE, 'pyTTE is unavailable')
class BentCrystalTests(unittest.TestCase):
    def test_weak_reflection_at_short_radius(self):
        # Si(10,10,0) is particularly sensitive to cancellation in the
        # phase integrals. Reference from the finite-slab Weber solution
        # with 40 decimal digits, at offsets in microradians.
        crystal = rm.CrystalSi(hkl=(10, 10, 0), t=0.1)
        theta = crystal.get_Bragg_angle(20000.) + np.array([-150, -80, -4, 10])*1e-6
        expected = [
            [0.01351045786-0.02681258091j, 0.05701818079+0.10032102604j,
             -0.12874015708-0.06490226448j, 0.02305181360-0.00466186754j],
            [-0.00395814623+0.00818293953j, -0.01783230859-0.03016310962j,
             0.03926516249+0.01971238701j, -0.00698421169+0.00140643266j]]
        result = crystal.get_amplitude_pytte_numpy(20000., -np.sin(theta), Ry=250.)
        np.testing.assert_allclose(result, expected, rtol=0, atol=5e-8)

    def test_broadcast_and_flat_limit(self):
        crystal = rm.CrystalSi(hkl=(4, 4, 4), t=0.1)
        e = np.array([9130., 9132.])
        normal = -np.sin(crystal.get_Bragg_angle(e))
        np.testing.assert_allclose(
            crystal.get_amplitude_pytte_numpy(e, normal, Rx=np.inf),
            crystal.get_amplitude(e, normal))
        angles = normal[:, None] + np.array([0., -0.00005])
        batch = crystal.get_amplitude_pytte_numpy(e[:, None], angles, Rx=250.)
        self.assertEqual(np.shape(batch), (2, 2, 2))
        for i, j in np.ndindex(2, 2):
            scalar = crystal.get_amplitude_pytte_numpy(e[i], angles[i, j], Rx=250.)
            np.testing.assert_allclose(np.asarray(batch)[:, i, j], scalar, atol=1e-10)
        empty = crystal.get_amplitude_pytte_numpy([], [], Ry=250.)
        self.assertEqual(np.shape(empty), (2, 0))

    @unittest.skipUnless(mcl.isOpenCL, 'PyOpenCL is unavailable')
    def test_thick_laue_fp32_phase(self):
        ucl = mcl.XRT_CL('materials.cl', targetOpenCL='auto', precisionOpenCL='float32')
        if not ucl.cl_ctx:
            self.skipTest('No OpenCL device')
        # At 50 keV the wing phases are tens of thousands of radians,
        # while the difference between the polarizations is only milliradians.
        alpha = np.radians(44.)
        offsets = np.r_[np.linspace(-80., -79.8, 81), np.linspace(-80., 1020., 500)]
        for geometry in ('Laue reflected', 'Laue transmitted'):
            with self.subTest(geometry=geometry):
                crystal = crystals.Si(hkl=(1, 1, 1), t=5., geom=geometry, useTT=True)
                theta = crystal.get_Bragg_angle(50000.) + offsets*1e-6
                args = (50000., -np.cos(theta+alpha), -np.cos(theta-alpha),
                        -np.sin(theta))
                kw = dict(alphaAsym=alpha, Ry=10000., Rx=np.inf, inPlaneRotation=0.)
                cpu = np.array(crystal.get_amplitude_pytte_numpy(*args, **kw))
                gpu = np.array(crystal.get_amplitude_pytte_opencl(*args, ucl=ucl, **kw))
                np.testing.assert_allclose(gpu, cpu, rtol=0, atol=2e-4)
                phase = np.angle(gpu[0]*gpu[1].conj()*cpu[0].conj()*cpu[1])
                np.testing.assert_allclose(phase, 0., rtol=0, atol=5e-5)

    @unittest.skipUnless(mcl.isOpenCL, 'PyOpenCL is unavailable')
    def test_opencl_and_rk45(self):
        ucl = mcl.XRT_CL('materials.cl', targetOpenCL='auto', precisionOpenCL='auto')
        if not ucl.cl_ctx:
            self.skipTest('No OpenCL device')
        fp64 = ucl.cl_precisionF == np.float64
        for geometry in ('Bragg reflected', 'Laue reflected', 'Laue transmitted'):
            with self.subTest(geometry=geometry):
                laue = geometry.startswith('Laue')
                crystal = rm.CrystalSi(hkl=(1, 1, 1) if laue else (4, 4, 4),
                                       t=0.1, geom=geometry)
                energy = (30000. if laue else 9132.) + np.linspace(-1., 1., 17)
                theta = crystal.get_Bragg_angle(energy) + np.linspace(-200, 200, 17)*1e-6
                alpha = np.radians(-12.) if laue else 0.
                direction = np.cos if laue else np.sin
                args = (energy, -direction(theta+alpha),
                        (-1 if laue else 1)*direction(theta-alpha), -np.sin(theta))
                kw = dict(alphaAsym=alpha, Ry=-250. if laue else None,
                          Rx=None if laue else 250., inPlaneRotation=np.pi/3)
                cpu = crystal.get_amplitude_pytte_numpy(*args, **kw)
                gpu = crystal.get_amplitude_pytte_opencl(*args, ucl=ucl, **kw)
                np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-9 if fp64 else 1e-4)
                if fp64:
                    rk = crystal.get_amplitude_pytte(
                        *args, ucl=ucl, tolerance=1e-11, autoLimits=False, **kw)
                    np.testing.assert_allclose(cpu, rk, rtol=0, atol=3e-7)


@unittest.skipUnless(isPyTTE, 'pyTTE is unavailable')
class WebGPUCrystalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from xrt.backends.raycing import mywgpu
        try:
            import wgpu
            adapter = wgpu.gpu.request_adapter_sync()
        except (ImportError, RuntimeError) as exc:
            raise unittest.SkipTest(str(exc))
        if adapter is None:
            raise unittest.SkipTest('No WebGPU adapter')
        cls.gpu = mywgpu.XRT_WGPU(device=adapter.request_device_sync(),
                                  workgroup_size=32, batch_size=257)

    def compare_scans(self, cl=None):
        # Include a weak Bragg reflection, both gradient signs and the
        # thick Laue scan with a rapidly varying common phase.
        regular = np.linspace(-200., 200., 515)
        thick = np.r_[np.linspace(-80., -79.8, 81), np.linspace(-80., 1020., 500)]
        cases = [
            ('Bragg reflected', (4, 4, 4), 9132., .1, regular, 0., None, 250., np.pi/3),
            ('Bragg reflected', (10, 10, 0), 20000., .1, regular, 0., 250., None, 0.)]
        for geom in ('Laue reflected', 'Laue transmitted'):
            cases.extend([
                (geom, (1, 1, 1), 30000., .1, regular, -12., -250., None, np.pi/3),
                (geom, (1, 1, 1), 50000., 5., thick, 44., 10000., np.inf, 0.)])
        for geom, hkl, energy, t, offsets, angle, ry, rx, rotation in cases:
            with self.subTest(geom=geom, hkl=hkl, thickness=t):
                crystal = crystals.Si(hkl=hkl, t=t, geom=geom, useTT=True)
                theta = crystal.get_Bragg_angle(energy) + offsets*1e-6
                alpha = np.radians(angle)
                laue = geom.startswith('Laue')
                direction = np.cos if laue else np.sin
                args = (energy, -direction(theta+alpha),
                        (-1 if laue else 1)*direction(theta-alpha), -np.sin(theta))
                kw = dict(alphaAsym=alpha, Ry=ry, Rx=rx, inPlaneRotation=rotation)
                if cl is None:
                    expected = crystal.get_amplitude_pytte_numpy(*args, **kw)
                else:
                    expected = crystal.get_amplitude_pytte_opencl(*args, ucl=cl, **kw)
                ref = np.asarray(expected)
                wg = np.asarray(crystal.get_amplitude_pytte_wgpu(
                    *args, ucl=self.gpu, **kw))
                np.testing.assert_allclose(wg, ref, rtol=0, atol=2e-4 if laue else 1e-4)
                np.testing.assert_allclose(abs(wg)**2, abs(ref)**2, rtol=0, atol=5e-5)
                # Wrapped sigma-pi phase difference, excluding vanishing fields.
                strong = np.min(abs(ref), axis=0) > 1e-3
                phase = np.angle(wg[0]*wg[1].conj()*ref[0].conj()*ref[1])
                np.testing.assert_allclose(phase[strong], 0., rtol=0,
                                           atol=5e-5 if laue else 1e-3)

    def test_numpy_fp64(self):
        self.compare_scans()

    @unittest.skipUnless(mcl.isOpenCL, 'PyOpenCL is unavailable')
    def test_opencl_fp32(self):
        cl = mcl.XRT_CL('materials.cl', targetOpenCL='auto', precisionOpenCL='float32')
        if not cl.cl_ctx:
            self.skipTest('No OpenCL device')
        self.assertIs(cl.cl_precisionF, np.float32)
        self.compare_scans(cl)

    def test_constant_and_crossing(self):
        d0 = np.array([-.4, .2, 3., -4., .3]) + .001j
        g = np.array([-.05, .03, .02, -.02, 0.])
        b = np.full_like(d0, .08-.001j)
        for laue, transmitted in ((False, False), (True, False), (True, True)):
            args = (d0, g, b, -b if laue else b, np.full(g.shape, .8),
                    80., laue, transmitted)
            actual = pytte_reduced.wgpu(*args, ucl=self.gpu)
            np.testing.assert_allclose(actual, pytte_reduced.numpy(*args),
                                       rtol=0, atol=5e-5)


if __name__ == '__main__':
    unittest.main()

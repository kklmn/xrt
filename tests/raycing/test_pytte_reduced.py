"""Regression tests for the two linear-strain crystal solvers."""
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

    def test_laue_endpoint_derivative(self):
        # Integrate the physical two-wave system and its tangent in positive
        # depth, independently of the endpoint identity. Include a crossing,
        # both wings, weak bending, zero gradient and a diffraction zero.
        t = 80.
        d0 = np.array([-0.4, 0.2, 3., -4., 0.3, -0.2, 0.01, 0., 0.]) + 0.001j
        g = np.array([-0.05, 0.03, 0.02, -0.02, 0., 1e-15, -1.9/t**2, 2.1/t**2, 0.])
        B = np.full_like(d0, 0.08-0.001j)
        H = np.full_like(d0, -0.07+0.002j)
        d0[-1], B[-1], H[-1] = 0., np.pi/t, -np.pi/t
        pol = np.linspace(0.8, 1., d0.size)
        args = (d0, g, B, H, pol, t, True)
        phase = np.exp(-0.5j*t*(d0-g*t/2))
        for transmitted in (False, True):
            result = pytte_reduced.numpy(*args, transmitted, returnDerivative=True)
            plain = pytte_reduced.numpy(*args, transmitted)
            np.testing.assert_allclose(result[:2], plain, atol=1e-13, rtol=0)
            for i, p in enumerate((1., pol)):
                def rhs(z, fields):
                    u, v, du, dv = fields.reshape(4, -1)
                    d = d0-g*z
                    return 1j*np.concatenate((
                        p*B*v, -p*H*u-d*v, p*B*dv, -p*H*du-d*dv-v/t))

                y0 = np.zeros((4, d0.size), complex)
                y0[0] = 1.
                ref = solve_ivp(rhs, (0., t), y0.ravel(), method='DOP853',
                                rtol=1e-12, atol=1e-14)
                self.assertTrue(ref.success)
                channel = 0 if transmitted else 1
                expected = ref.y[:, -1].reshape(4, -1)[channel::2]
                np.testing.assert_allclose(result[i::2]*phase, expected,
                                           rtol=0, atol=3e-7)

    def test_laue_derivative_interface(self):
        crystal = rm.CrystalSi(t=0.5)
        with self.assertRaisesRegex(ValueError, 'Laue'):
            crystal.get_amplitude_pytte_numpy(30000., -0.1, returnDerivative=True)
        for geom in ('Laue reflected', 'Laue transmitted'):
            crystal.geom = geom
            empty = crystal.get_amplitude_pytte_numpy([], [], returnDerivative=True)
            self.assertEqual(np.shape(empty), (4, 0))
            theta = crystal.get_Bragg_angle(30000.) + np.array([0., 1.e-6])
            args = (np.array([[30000.], [30001.]]), -np.cos(theta),
                    -np.cos(theta), -np.sin(theta))
            full = crystal.get_amplitude_pytte_numpy(*args, returnDerivative=True)
            self.assertEqual(np.shape(full), (4, 2, 2))
            np.testing.assert_allclose(full[:2], crystal.get_amplitude_pytte_numpy(*args),
                                       rtol=0, atol=1e-9)


@unittest.skipUnless(isPyTTE, 'pyTTE is unavailable')
class BentCrystalTests(unittest.TestCase):
    def test_weak_reflection_at_short_radius(self):
        # Si(10,10,0) is particularly sensitive to cancellation in the
        # phase integrals. Reference from the finite-slab Weber solution
        # with 50 decimal digits, at offsets in microradians.
        crystal = rm.CrystalSi(hkl=(10, 10, 0), t=0.1)
        theta = crystal.get_Bragg_angle(20000.) + np.array([-150, -80, -4, 10])*1e-6
        expected = [
            [0.00750001637+0.06151413854j, -0.11780782338-0.00498175311j,
             -0.12222587211-0.07096664256j, 0.02100381268-0.00438439192j],
            [-0.00262478506-0.01857058738j, 0.03582205915+0.00094542468j,
             0.03725439640+0.02157091338j, -0.00636150651+0.00133060161j]]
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
    def test_rk45_default_laue_asymmetry(self):
        ucl = mcl.XRT_CL('materials.cl', targetOpenCL='auto', precisionOpenCL='auto')
        if not ucl.cl_ctx:
            self.skipTest('No OpenCL device')
        for geometry in ('Laue reflected', 'Laue transmitted'):
            with self.subTest(geometry=geometry):
                crystal = crystals.Si(hkl=(1, 1, 1), t=.1, geom=geometry)
                theta = crystal.get_Bragg_angle(25000.) + np.linspace(-4., 4., 9)*1e-6
                args = (25000., -np.cos(theta), -np.cos(theta), -np.sin(theta))
                solve = crystal.get_amplitude_pytte
                reference = solve(*args, Ry=10000., ucl=ucl, alphaAsym=0.)
                self.assertGreater(np.max(np.abs(reference)), 0.)
                for kwargs in ({}, {'alphaAsym': None}):
                    result = solve(*args, Ry=10000., ucl=ucl, **kwargs)
                    np.testing.assert_array_equal(result, reference)

    @unittest.skipUnless(mcl.isOpenCL, 'PyOpenCL is unavailable')
    def test_thick_laue_rk45_fp32(self):
        ucl = mcl.XRT_CL('materials.cl', targetOpenCL='auto', precisionOpenCL='float32')
        if not ucl.cl_ctx:
            self.skipTest('No OpenCL device')
        crystal = crystals.Si(hkl=(1, 1, 1), t=5., geom='Laue reflected', useTT=True)
        alpha = np.radians(44.)
        offsets = np.linspace(-80., 1020., 500)[37:40]
        theta = crystal.get_Bragg_angle(50000.) + offsets*1e-6
        # Near 47 um the middle angle reaches |Dh/D0| ~ 2000 for p.
        # Check the complex exit fields against the 40-digit Weber solution
        # to catch both a stalled step controller and accumulated phase drift.
        expected = [
            [0.2566156266+0.4616474590j, 0.6272293135+0.2626026389j,
             0.4027861658-0.5167363327j],
            [0.2509824577+0.4639064143j, 0.6234914370+0.2701140640j,
             0.4096922601-0.5109221868j]]
        result = crystal.get_amplitude_pytte(
            50000., -np.cos(theta+alpha), -np.cos(theta-alpha), -np.sin(theta),
            alphaAsym=alpha, Ry=10000., Rx=np.inf, inPlaneRotation=0.,
            ucl=ucl, autoLimits=False, tolerance=1e-6, maxSteps=500000)
        np.testing.assert_allclose(result, expected, rtol=0, atol=0.015)

    @unittest.skipUnless(mcl.isOpenCL, 'PyOpenCL is unavailable')
    def test_thick_laue_fp32_phase(self):
        ucl = mcl.XRT_CL('materials.cl', targetOpenCL='auto', precisionOpenCL='float32')
        if not ucl.cl_ctx:
            self.skipTest('No OpenCL device')
        # Directly exercise the GPU's single-interval limit, including a
        # zero slope among bent rays and both sides of the subdivision point.
        t = 80.
        g = np.array([0., 1e-15, -1.9, 2.1])/t**2
        d = np.array([0., 0.3, -0.2, 0.01]) + 0.001j
        b = np.full_like(d, 0.08-0.001j)
        for transmitted in (False, True):
            args = (d, g, b, -b, np.full(len(g), 0.8), t, True, transmitted)
            result = pytte_reduced.opencl(*args, ucl, None, returnDerivative=True)
            expected = pytte_reduced.numpy(*args, returnDerivative=True)
            np.testing.assert_allclose(result, expected, rtol=0, atol=1e-5)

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
                for bend in (kw, {}):
                    full = crystal.get_amplitude_pytte_opencl(
                        *args, ucl=ucl, returnDerivative=True, **bend)
                    expected = crystal.get_amplitude_pytte_numpy(
                        *args, returnDerivative=True, **bend)
                    np.testing.assert_allclose(full, expected, rtol=0, atol=2e-4)
                    if bend:
                        np.testing.assert_allclose(full[:2], gpu, rtol=0, atol=2e-4)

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
                if laue:
                    full = crystal.get_amplitude_pytte_opencl(
                        *args, ucl=ucl, returnDerivative=True, **kw)
                    expected = crystal.get_amplitude_pytte_numpy(
                        *args, returnDerivative=True, **kw)
                    np.testing.assert_allclose(full, expected, rtol=0,
                                               atol=1e-9 if fp64 else 1e-4)
                if fp64:
                    rk = crystal.get_amplitude_pytte(
                        *args, ucl=ucl, tolerance=1e-11, autoLimits=False, **kw)
                    np.testing.assert_allclose(cpu, rk, rtol=0, atol=3e-7)


if __name__ == '__main__':
    unittest.main()

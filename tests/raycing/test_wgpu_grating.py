"""Reduced WebGPU grating reflection, including the FP32 failure cases."""
import unittest
from unittest.mock import patch

import numpy as np

from xrt.backends.raycing import materials as rm, myopencl, mywgpu
from xrt.backends.raycing.materials import grating_blazed, grating_layers, grating_reduced
from xrt.backends.raycing.physconsts import CHBAR


def cutoff_scan():
    # Sample both sides of the +1 Rayleigh cutoff down to 1e-13 in
    # the incident direction cosine. Other orders remain propagating.
    normal = np.sqrt(1 - (1 - 2*np.pi*CHBAR*800./(500.*1e7))**2)
    offsets = np.geomspace(1e-13, 1e-4, 50)
    return dict(E=500., beamInDotNormal=normal+np.r_[-offsets[::-1], 0., offsets],
                rho=800., aspect=.6, order=[0, -1, 1, -3])


def coated_scan():
    return dict(E=[517., 790., 937., 965.], beamInDotNormal=np.sin(np.deg2rad(2.)),
                rho=800., depth=85e-6, aspect=.6, order=-np.arange(8))


def blazed_scan(thickness):
    material = rm.Grating(substrate=rm.Material('Au', rho=19.32),
                          coating=rm.Material('Si', rho=2.33),
                          cThickness=thickness, reducedSolver='8+4+4')
    return material, dict(E=[200., 795.2635, 813.9, 814., 814.5, 900.76, 901.53436, 980.],
                          beamInDotNormal=np.sin(np.deg2rad(2.)), rho=400.,
                          order=-np.arange(4), blaze=np.deg2rad(1.5), antiblaze=np.deg2rad(6.))


class WebGPUGratingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import wgpu
            adapter = wgpu.gpu.request_adapter_sync()
        except (ImportError, RuntimeError) as exc:
            raise unittest.SkipTest(str(exc))
        if adapter is None:
            raise unittest.SkipTest('No WebGPU adapter')
        cls.gpu = mywgpu.XRT_WGPU(device=adapter.request_device_sync(), batch_size=29)

    def compare(self, material, args, *, intensity_tol=1e-5, gpu=None):
        expected = np.asarray(material.get_amplitude(**args))
        # A retry could make a broken shader look like a perfect FP64 match.
        with patch.object(material, 'get_amplitude_grating_numpy', side_effect=AssertionError), \
                patch.object(grating_blazed, '_numpy', side_effect=AssertionError), \
                patch.object(grating_reduced, '_numpy', side_effect=AssertionError), \
                patch.object(grating_layers, '_numpy', side_effect=AssertionError):
            actual = np.asarray(material.get_amplitude(**args, ucl=gpu or self.gpu))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-5)
        np.testing.assert_allclose(abs(actual)**2, abs(expected)**2,
                                   rtol=0, atol=intensity_tol)
        strong = abs(expected) > .01
        phase = np.angle(actual[strong]*expected[strong].conj())
        np.testing.assert_allclose(phase, 0., rtol=0, atol=5e-4)
        return actual

    def test_rayleigh_cutoff(self):
        g = rm.Grating(substrate='Ni', reducedSolver='auto')
        for depth in (np.inf, 85e-6):
            with self.subTest(depth=depth):
                field = self.compare(g, dict(cutoff_scan(), depth=depth))
                np.testing.assert_array_equal(field[:, 2, :50], 0.)
                self.assertTrue(np.all(abs(field[:, 2, 51:]) > 0))

    def test_mean_critical_angle(self):
        carbon = rm.Material('C', rho=2.2, table='Chantler total')
        energy = np.geomspace(1000., 20000., 47)
        chi = carbon.get_refractive_index(energy)**2-1
        args = dict(E=energy, beamInDotNormal=np.sqrt(-.6*chi.real),
                    rho=800., depth=np.inf, aspect=.6, order=-np.arange(8))
        for thickness in (0., 50.):
            g = rm.Grating(substrate=carbon, coating=rm.Material('Si', rho=2.33),
                            cThickness=thickness, reducedSolver='8+4+4')
            self.compare(g, args)

    def test_resonances_and_compact_workspace(self):
        for solver in ('8+4+4', '16+4+4'):
            g = rm.Grating(substrate='Si', coating='Au', cThickness=50.,
                            reducedSolver=solver)
            self.compare(g, coated_scan())
        # Force the largest basis through the 16 KiB workgroup layout.
        with patch.dict(self.gpu.device.limits, {'max-compute-workgroup-storage-size': 16384}):
            self.compare(g, coated_scan())
            self.compare(g, dict(coated_scan(), depth=np.inf))

    def test_early_pole_retries_only_affected_rays(self):
        # Three resonant QCT rays plus an ordinary ray. At 35 nm the pole
        # needs 64 matches. Doubling the depth exceeds the device bound.
        g = rm.Grating(substrate='Au', reducedSolver='auto')
        args = dict(E=[9820.624401652276, 9832.77863303011, 9822.446938991217, 500.],
                    beamInDotNormal=[.057914061315938556, .057902357136208664,
                                     .057903220689677806, .035],
                    rho=[750.9184041890632, 785.6458303858134, 762.9662000425512, 800.],
                    aspect=.6, order=[0, -1, -2])
        self.compare(g, dict(args, depth=35e-6))
        expected = g.get_amplitude(**args, depth=70e-6)
        with patch.object(grating_layers, '_numpy', wraps=grating_layers._numpy) as cpu:
            result = g.get_amplitude(**args, depth=70e-6, ucl=self.gpu)
        cpu.assert_called_once()
        self.assertEqual(len(cpu.call_args.args[0]), 3)
        np.testing.assert_allclose(result, expected, atol=5e-5, rtol=0)

    def test_per_ray_selection_and_single_polarization(self):
        gpu = mywgpu.XRT_WGPU(device=self.gpu.device, workgroup_size=17, batch_size=2)
        args = dict(E=500., beamInDotNormal=.035, aspect=.6, depth=np.inf,
                    order=[0, -1, 3, -2, -1], rho=[800., 800., -800., 810., 800.],
                    perRay=True, calculator=True)
        for solver, pol in [('4+4', ('s',)), ('4+4+4', ('p',))]:
            g = rm.Grating(substrate='Ni', reducedSolver=solver)
            s, p = self.compare(g, dict(args, polarization=pol), gpu=gpu)
            np.testing.assert_array_equal(s, p)

    def test_blazed_second_pass_and_fp64_retry(self):
        # The projected vacuum mode crosses cutoff at about 813.662 eV.
        # Mix ordinary rays, a successful second pass and a very slow ray.
        g, args = blazed_scan(50.)
        args['E'] = [200., 813.9, 813.66, 200.]
        expected = g.get_amplitude(**args)
        run = self.gpu.run_grating_blazed
        counts = []

        def record(*params):
            values, failed, steps = run(*params)
            counts.append(steps)
            return values, failed, steps

        with patch.object(self.gpu, 'run_grating_blazed', side_effect=record), \
                patch.object(grating_blazed, '_numpy', wraps=grating_blazed._numpy) as cpu, \
                patch.object(g, 'get_amplitude_grating_numpy', side_effect=AssertionError):
            actual = g.get_amplitude(**args, ucl=self.gpu)
        self.assertEqual(len(counts), 1)
        steps = counts[0]
        self.assertTrue(np.all((steps[[0, 3]] >= 5) & (steps[[0, 3]] <= 7)))
        self.assertGreater(steps[1, 0], 7)
        self.assertTrue(5 <= steps[1, 1] <= 7)
        np.testing.assert_array_equal(steps[2], [14, 0])
        cpu.assert_called_once()
        self.assertEqual(len(cpu.call_args.args[0]), 1)
        np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=0)

    def test_blazed_singular_and_wrong_mode_isolation(self):
        # Explicit order -1 at unit shift has no inverse. At 5 degrees
        # and 750 eV the rotated sign converges with the wrong mode count.
        normal = np.sin(np.deg2rad([90., 2., 5.]))
        energy = np.array([200., 200., 750.])
        step = 2*np.pi*CHBAR*1e-7*800./energy
        step[0] = -1.
        chi = np.conj(rm.Material('Ni', rho=8.902).get_refractive_index(energy))**2-1
        result, failed = grating_blazed.solve_blazed(
            '8+4+4', 25, np.deg2rad([1.5, 6.]), normal, np.sqrt(1-normal**2),
            step, chi, np.zeros((3, 1), int), (0, 1), self.gpu, 'auto', None, None)
        np.testing.assert_array_equal(failed, [True, False, True])
        self.assertTrue(np.all(np.isfinite(result)))
        self.assertTrue(np.all(abs(result[1]) > 0))

    def test_blazed_propagating_order_at_cutoff(self):
        # The positive order is solved with reversed Fourier indices.
        # Include both sides of its propagation threshold in one batch.
        g, args = blazed_scan(50.)
        normal = cutoff_scan()['beamInDotNormal'][50]
        offsets = np.geomspace(1e-8, 1e-4, 31)
        args.update(E=500., rho=800., order=[0, -1, 1, -3],
                    beamInDotNormal=normal+np.r_[-offsets[::-1], offsets])
        expected = np.asarray(g.get_amplitude(**args))
        with patch.object(g, 'get_amplitude_grating_numpy', side_effect=AssertionError):
            actual = np.asarray(g.get_amplitude(**args, ucl=self.gpu))
        np.testing.assert_array_equal(actual[:, 2, :len(offsets)], 0.)
        self.assertTrue(np.all(abs(actual[:, 2, len(offsets):]) > 0))
        np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=0)
        np.testing.assert_allclose(abs(actual)**2, abs(expected)**2, atol=1e-5, rtol=0)

    def test_blazed_layouts_and_order_selection(self):
        _, args = blazed_scan(0.)
        args.update(E=[200., 500., 517., 735., 937., 980.], rho=800.)
        for thickness in (0., 50.):
            g = rm.Grating(substrate='Si', coating='Au', cThickness=thickness,
                            reducedSolver='16+4+4')
            scan = dict(args, order=-np.arange(16))
            self.compare(g, scan)
            with patch.dict(self.gpu.device.limits,
                            {'max-compute-workgroup-storage-size': 16384}):
                self.compare(g, scan)
        gpu = mywgpu.XRT_WGPU(device=self.gpu.device, workgroup_size=17, batch_size=2)
        for solver, pol in [('4+4', 's'), ('4+4+4', 'p')]:
            g = rm.Grating(substrate='Ni', reducedSolver=solver)
            scan = dict(args, order=[0, -1, -2, -3, 1, -1], perRay=True,
                        polarization=(pol,))
            s, p = self.compare(g, scan, gpu=gpu)
            np.testing.assert_array_equal(s, p)
        with self.assertWarnsRegex(RuntimeWarning, 'above 6 degrees'):
            g.get_amplitude(**dict(scan, antiblaze=np.deg2rad(7.)), ucl=gpu)

    @unittest.skipUnless(myopencl.isOpenCL, 'PyOpenCL is unavailable')
    def test_opencl_fp32(self):
        cl = myopencl.XRT_CL('materials.cl', targetOpenCL='auto', precisionOpenCL='float32')
        if not cl.cl_ctx:
            self.skipTest('No OpenCL device')
        self.assertIs(cl.cl_precisionF, np.float32)
        for g, args in [
                blazed_scan(0.), blazed_scan(50.),
                (rm.Grating(substrate='Ni', reducedSolver='auto'),
                 dict(cutoff_scan(), depth=85e-6)),
                (rm.Grating(substrate='Si', coating='Au', cThickness=50.,
                             reducedSolver='auto'), coated_scan())]:
            wg = self.compare(g, args)
            # The OpenCL kernel evaluates beta squared in FP32 at the cutoff.
            ref = self.compare(g, args, intensity_tol=5e-5, gpu=cl)
            np.testing.assert_allclose(wg, ref, atol=5e-5, rtol=0)

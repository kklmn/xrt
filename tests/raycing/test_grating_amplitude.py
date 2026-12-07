import unittest
from unittest.mock import patch

import numpy as np

from xrt.backends import raycing
from xrt.backends.raycing import materials as rm, oes as roe
from xrt.backends.raycing.sources import Beam
from xrt.backends.raycing import myopencl as mcl


class GratingAmplitudeTests(unittest.TestCase):
    def setUp(self):
        self.substrate = rm.Material('Au', rho=19.3, kind='mirror')
        self.material = rm.Grating(
            substrate=self.substrate, truncation=4, integrationTolerance=1e-8)
        self.cosAlpha = np.sin(np.deg2rad(2))
        self.geometry = dict(depth=85e-6, aspect=0.4)

    def test_flat_limit_matches_xrt_complex_fresnel_amplitudes(self):
        rs, rp = self.material.get_amplitude(
            200., self.cosAlpha, rho=625, order=0, depth=1e-12, aspect=0.5)
        np.testing.assert_allclose(
            (rs, rp), self.substrate.get_amplitude(200., self.cosAlpha)[:2],
            atol=1e-7, rtol=0)

    def test_select_one_order_per_ray_from_a_multi_order_scan(self):
        E = np.array([120., 200.])
        rho = np.array([575., 650.])
        orders = [-1, 0]
        allOrders = self.material.get_amplitude(
            E, self.cosAlpha, rho=rho, order=orders, **self.geometry)
        selected = self.material.get_amplitude_grating(
            E, self.cosAlpha, rho, orders, perRay=True, **self.geometry)
        for scan, actual in zip(allOrders, selected):
            np.testing.assert_allclose(actual, scan.diagonal())

    def test_profiled_rays_use_local_density_and_bypass_other_surfaces(self):
        beam = Beam(nrays=3)
        beam.state[:] = 1
        beam.E[:] = [120., 140., 200.]
        beam.y[:] = [-1., 0., 1.]
        beam.z[:] = 0.001
        beam.c[:] = -self.cosAlpha
        beam.a[:] = [0., 0.01, 0.02]
        beam.b[:] = np.sqrt(1 - beam.a**2 - beam.c**2)
        cases = (
            (roe.LaminarGrating, self.geometry),
            (roe.VLSLaminarGrating, dict(self.geometry, coeffs=[1., 0.03])),
            (roe.BlazedGrating, dict(blaze=0.045, antiblaze=0.5)),
        )
        for cls, geometry in cases:
            with self.subTest(grating=cls.__name__):
                oe = cls(bl=raycing.BeamLine(), rho=625, order=-1,
                         material=self.material, propagationMode='rays', **geometry)
                with patch.object(
                        self.material, 'get_amplitude_grating',
                        wraps=self.material.get_amplitude_grating) as solve:
                    reflected, local = oe.reflect(beam)
                solve.assert_called_once()
                np.testing.assert_allclose(solve.call_args.args[2],
                                           oe.local_g(local.x, local.y)[1])
                self.assertTrue(np.all(reflected.Jss > 0))
                self.assertTrue(np.all(reflected.Jss < beam.Jss))

        for oe in (
                roe.OE(bl=raycing.BeamLine(), material=self.material),
                roe.LaminarGrating(bl=raycing.BeamLine(), rho=625,
                                  material=self.material, **self.geometry)):
            with self.subTest(oe=type(oe).__name__):
                with patch.object(
                        self.material, 'get_amplitude_grating',
                        side_effect=AssertionError('The grating solver is rays-only')):
                    oe.reflect(beam)


@unittest.skipUnless(mcl.isOpenCL, 'PyOpenCL is unavailable')
class OpenCLGratingAmplitudeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            platforms = mcl.cl.get_platforms()
        except mcl.cl.Error as error:
            raise unittest.SkipTest(str(error)) from error
        devices = [(ip, idv, device) for ip, platform in enumerate(platforms)
                   for idv, device in enumerate(platform.get_devices())
                   if device.max_work_group_size >= 64]
        if not devices:
            raise unittest.SkipTest('No compatible OpenCL device')
        ip, idv, device = next(
            (entry for entry in devices if entry[2].double_fp_config), devices[0])
        precision = 'float64' if device.double_fp_config else 'float32'
        cls.atol = 2e-7 if precision == 'float64' else 5e-5
        cls.ucl = mcl.XRT_CL(
            'materials.cl', targetOpenCL=(ip, idv), precisionOpenCL=precision)

    def test_single_ray_uses_shared_runners(self):
        material = rm.Grating(
            substrate=rm.Material('Au', rho=19.3), truncation=4)
        args = dict(rho=625., order=[-1, 0], depth=85e-6, aspect=0.4)
        expected = material.get_amplitude(200., 0.035, **args)
        for runner in (self.ucl.run_parallel_max, self.ucl.run_parallel_desktop):
            with self.subTest(runner=runner.__name__):
                with patch.object(self.ucl, 'run_parallel', wraps=runner) as launch:
                    actual = material.get_amplitude(
                        200., 0.035, ucl=self.ucl, **args)
                launch.assert_called_once()
                self.assertEqual(launch.call_args.kwargs['dimension'], 1)
                np.testing.assert_allclose(
                    actual, expected, atol=self.atol, rtol=0)

    def test_coated_gratings_match_numpy_complex_amplitudes(self):
        material = rm.Grating(
            substrate=rm.Material('Au', rho=19.3),
            coating=rm.Material('Ni', rho=8.902), cThickness=120,
            truncation=5, integrationTolerance=1e-7)
        energies = np.array([90., 180., 290.])
        cosAlpha = np.sin(np.deg2rad([2., 3., 4.]))
        cases = (dict(depth=85e-6, aspect=0.4),
                 dict(blaze=np.deg2rad(3.2), antiblaze=np.deg2rad(30)),
                 dict(blaze=np.deg2rad(3.2), antiblaze=np.deg2rad(85)))
        for geometry in cases:
            with self.subTest(geometry=geometry):
                kwargs = dict(rho=[550., -625., 700.], order=[-2, -1, 0, 1],
                              **geometry)
                expected = material.get_amplitude(energies, cosAlpha, **kwargs)
                actual = material.get_amplitude(
                    energies, cosAlpha, ucl=self.ucl, **kwargs)
                np.testing.assert_allclose(actual, expected, atol=self.atol, rtol=0)

    def test_more_modes_than_lanes(self):
        # At 65 modes the LU matrix also exceeds a 32 KiB local store in FP32.
        material = rm.Grating(substrate=rm.Material('Au', rho=19.3),
                              truncation=32, integrationTolerance=1e-7)
        args = dict(rho=-7500., blaze=np.deg2rad(2.), antiblaze=np.pi/2,
                    order=[-1, 0, 1])
        expected = material.get_amplitude(200., 0.18, **args)
        actual = material.get_amplitude(200., 0.18, ucl=self.ucl, **args)
        np.testing.assert_allclose(actual, expected, atol=self.atol, rtol=0)

    def test_vertical_back_facet_matches_cartesian_equations(self):
        material = rm.Grating(
            substrate=rm.Material('Au', rho=19.3),
            coating=rm.Material('Ni', rho=8.902), cThickness=35,
            truncation=5, integrationTolerance=1e-7)
        # Use a shorter period for the steep facet to bound the groove depth.
        for blaze, density in ((1.85, 600.), (50., 10000.)):
            with self.subTest(blaze=blaze):
                args = dict(rho=-density, order=[0, 1], blaze=np.deg2rad(blaze),
                            antiblaze=np.pi/2)
                expected = material.get_amplitude(180., 0.14, **args)
                actual = material.get_amplitude(180., 0.14, ucl=self.ucl, **args)
                np.testing.assert_allclose(actual, expected, atol=self.atol, rtol=0)


if __name__ == '__main__':
    unittest.main()

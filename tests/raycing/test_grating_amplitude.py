import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from xrt.backends import raycing
from xrt.backends.raycing import materials as rm, oes as roe
from xrt.backends.raycing.materials import grating_layers, grating_reduced
from xrt.backends.raycing.physconsts import CHBAR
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

    def test_cpu_solves_only_requested_polarization(self):
        from scipy.integrate import solve_ivp

        args = dict(rho=625., order=[0, -1], **self.geometry)
        with patch('scipy.integrate.solve_ivp', wraps=solve_ivp) as integrate:
            both = self.material.get_amplitude(200., self.cosAlpha, **args)
            bothCalls = integrate.call_count
            for pol, expected in zip(('s', 'p'), both):
                with self.subTest(pol=pol):
                    integrate.reset_mock()
                    actual = self.material.get_amplitude(
                        200., self.cosAlpha, polarization=(pol,), **args)
                    self.assertGreater(integrate.call_count, 0)
                    self.assertLess(integrate.call_count, bothCalls)
                    np.testing.assert_array_equal(actual[0], expected)
                    np.testing.assert_array_equal(actual[1], expected)

    def test_calculator_requires_uniform_incidence(self):
        for energy, cosine in (([120., 200.], 0.1), (120., [0.1, 0.2])):
            with self.assertRaisesRegex(ValueError, 'Calculator mode'):
                self.material.get_amplitude(
                    energy, cosine, rho=625., calculator=True, **self.geometry)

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
                self.assertTrue(solve.call_args.kwargs['perRay'])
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

    def test_rk45_requires_finite_depth(self):
        with self.assertRaisesRegex(ValueError, 'Infinite depth'):
            self.material.get_amplitude(500., self.cosAlpha, rho=800., order=-1,
                                        depth=np.inf, aspect=0.6)

    def test_reduced_retries_only_bad_device_rays(self):
        material = rm.Grating(substrate=self.substrate, reducedSolver='auto')
        scan = dict(E=[200., 300., 400., 500.], beamInDotNormal=.058,
                    rho=[790., 800., 810., 820.], order=[-1, 0, -2, 0],
                    perRay=True, depth=35e-6, aspect=.6)
        reference = np.array(material.get_amplitude(**scan))
        device = SimpleNamespace(useZMQ=True)
        original = grating_layers.solve_layers
        retried = []

        def solve(*args):
            if args[-2] is device:
                values = original(*args[:-2], None, args[-1])
                values[1, 0] = np.nan
                values[3, 1] = 2.
                return values
            retried.extend(args[8]*CHBAR)
            return original(*args)

        with patch.object(grating_layers, 'solve_layers', side_effect=solve):
            actual = material.get_amplitude(**scan, ucl=device)
        np.testing.assert_allclose(retried, [300., 500.])
        np.testing.assert_allclose(actual, reference, atol=1e-11)
        with patch.object(grating_layers, 'solve_layers', side_effect=RuntimeError('offline')):
            with self.assertRaisesRegex(RuntimeError, 'offline'):
                material.get_amplitude(**scan, ucl=device, allowPartial=True)

    def test_singular_reduced_ray_uses_rk45(self):
        material = rm.Grating(substrate=self.substrate, reducedSolver='auto', truncation=8)
        scan = dict(E=[300., 400., 500.], beamInDotNormal=.058, rho=800.,
                    order=[0, -1, -1], perRay=True, depth=35e-6, aspect=.6)
        reference = np.array(material.get_amplitude(**scan))
        full = rm.Grating(substrate=self.substrate, truncation=8)
        reference[:, 1] = full.get_amplitude(400., .058, rho=800., order=-1,
                                              depth=35e-6, aspect=.6)
        original = grating_layers._numpy

        def singular(*args):
            if np.any(np.isclose(args[8]*CHBAR, 400.)):
                raise np.linalg.LinAlgError('Singular matrix')
            return original(*args)

        with patch.object(grating_layers, '_numpy', side_effect=singular), \
                patch.object(material, 'get_amplitude_grating_numpy',
                             wraps=material.get_amplitude_grating_numpy) as rk45:
            actual = material.get_amplitude(**scan)
        rk45.assert_called_once()
        np.testing.assert_allclose(rk45.call_args.args[0][:, 0]*CHBAR, [400.])
        np.testing.assert_allclose(actual, reference, atol=1e-11)

    def test_infinite_depth_failure_cannot_use_rk45(self):
        material = rm.Grating(substrate=self.substrate, reducedSolver='auto')
        scan = dict(E=[300., 400., 500.], beamInDotNormal=.058, rho=800.,
                    order=[0, -1, -1], perRay=True, depth=np.inf, aspect=.6)
        reference = np.array(material.get_amplitude(**scan))
        reference[:, 1] = 0.
        original = grating_reduced._numpy

        def corrupt(*args):
            values = original(*args)
            values[1, 1] = np.inf
            return values

        with patch.object(grating_reduced, '_numpy', side_effect=corrupt), \
                patch.object(material, 'get_amplitude_grating_numpy') as rk45:
            with self.assertRaisesRegex(FloatingPointError, 'ray 1, E=400'):
                material.get_amplitude(**scan)
            with self.assertWarnsRegex(RuntimeWarning, '1 of 3 rays'):
                actual = material.get_amplitude(**scan, allowPartial=True)
        rk45.assert_not_called()
        np.testing.assert_allclose(actual, reference, atol=1e-11)

    def test_rk45_device_status_retries_only_failed_row(self):
        def run(kernels, scalars, sliced, shared, output, **kwargs):
            amplitudes, status = output
            amplitudes[:] = .25
            status[1, 0] = 2  # RK45 failed to converge for one polarization.
            return amplitudes, status

        device = SimpleNamespace(useZMQ=True, cl_precisionF=np.float32,
                                 cl_precisionC=np.complex64, run_parallel=run)
        scan = dict(E=[300., 400., 500.], beamInDotNormal=.058,
                    rho=800., order=0, perRay=True, **self.geometry)
        expected = self.material.get_amplitude(400., .058, rho=800., order=0, **self.geometry)
        with patch.object(self.material, 'get_amplitude_grating_numpy',
                          wraps=self.material.get_amplitude_grating_numpy) as solve:
            actual = np.array(self.material.get_amplitude(**scan, ucl=device, allowPartial=True))
        solve.assert_called_once()
        np.testing.assert_allclose(solve.call_args.args[0][:, 0]*CHBAR, [400.])
        np.testing.assert_allclose(actual[:, 1], expected)
        np.testing.assert_allclose(actual[:, [0, 2]], .25)
        with self.assertRaisesRegex(RuntimeError, 'RK45 did not converge'):
            self.material.get_amplitude(**scan, ucl=device)

    def test_wwg_unrecoverable_ray_warns_without_losing_beam(self):
        material = rm.Grating(substrate=self.substrate, reducedSolver='auto', name='wwgGold')
        wwg = roe.VLSLaminarGrating(bl=raycing.BeamLine(), rho=800., order=-1,
                                    material=material, propagationMode='rays',
                                    depth=35e-6, aspect=.6, coeffs=[1., .00044875])
        beam = Beam(nrays=3)
        beam.state[:] = 1
        beam.E[:] = [300., 400., 500.]
        beam.z[:] = .001
        beam.c[:] = -.058
        beam.b[:] = np.sqrt(1-beam.c**2)
        expected, _ = wwg.reflect(beam)
        original = grating_layers._numpy

        def corrupt(*args):
            values = original(*args)
            values[1] = np.nan
            return values

        with patch.object(grating_layers, '_numpy', side_effect=corrupt), \
                patch.object(material, 'get_amplitude_grating_numpy',
                             side_effect=np.linalg.LinAlgError('Singular matrix')), \
                self.assertWarnsRegex(RuntimeWarning, 'wwgGold.*1 of 3 rays.*E=400'):
            actual, _ = wwg.reflect(beam)
        np.testing.assert_allclose(actual.Jss, expected.Jss*[1, 0, 1])
        np.testing.assert_allclose(actual.Jpp, expected.Jpp*[1, 0, 1])

    def test_rk45_at_rayleigh_cutoff(self):
        # Order +1 is at cutoff. The reference amplitudes for 0 and -1
        # were computed by matrix exponentiation at truncation 4.
        cosine = np.sqrt(1 - (1 - 2*np.pi*CHBAR*800./(500.*1e7))**2)
        args = dict(E=500., beamInDotNormal=cosine, depth=85e-6,
                    rho=800., order=[0, -1], aspect=0.6)
        material = rm.Grating(substrate=rm.Material('Ni', rho=8.902),
                              truncation=4, integrationTolerance=1e-8)
        reference = [[0.12388001+0.45956062j, -0.32180751-0.01273899j],
                     [0.11977922+0.45824477j, -0.32190571-0.01509672j]]
        np.testing.assert_allclose(material.get_amplitude(**args), reference,
                                   rtol=0, atol=2e-8)
        material.substrate = rm.Material('Ni', refractiveIndex=1.)
        np.testing.assert_allclose(material.get_amplitude(**args), 0., rtol=0, atol=1e-11)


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
        cls.deviceIndex = (ip, idv)
        cls.atol = 2e-7 if precision == 'float64' else 5e-5
        cls.ucl = mcl.XRT_CL(
            'materials.cl', targetOpenCL=(ip, idv), precisionOpenCL=precision)

    def test_multilayer_gratings(self):
        energy = np.array([2950., 3000., 3020.])
        normal = np.sin(np.deg2rad([0.85, 1.44, 2.]))
        args = dict(rho=[1200., 1210., 1190.], order=[-1, 0, 1],
                    aspect=0.26, depth=7.5e-6)
        for precision in ('float32', 'float64'):
            dev = self.ucl
            if dev.cl_precisionF != np.dtype(precision):
                if precision == 'float64':
                    continue
                dev = mcl.XRT_CL('materials.cl', targetOpenCL=self.deviceIndex,
                                 precisionOpenCL=precision)
            atol = 2e-9 if precision == 'float64' else 5e-4
            for preset in ('coated', 'etched', 'checkerboard', 'custom'):
                custom = preset == 'custom'
                mg = rm.MultilayerGrating(
                    'Si', [('Cr', 52.5), ('C', 52.5)], preset=preset,
                    groove=[(None, 15.), ('C', 55.)] if custom else None,
                    repeats=(9, 12) if custom else 50, openCLWorkGroupSize=17)
                with self.subTest(preset=preset, precision=precision):
                    expected = mg.get_amplitude(energy, normal, **args)
                    actual = mg.get_amplitude(energy, normal, ucl=dev, **args)
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)

            # Force the global workspace on devices with ample local memory.
            run = dev.run_parallel

            def small_local_memory(kernel, scalars, *args, **kwargs):
                # The ZMQ worker looks for a floating-point scalar to select
                # a program. Integer-only arguments would always select FP64.
                self.assertTrue(any(isinstance(x, dev.cl_precisionF) for x in scalars))
                kwargs['localMemoryBytes'] = 2**40
                return run(kernel, scalars, *args, **kwargs)

            with patch.object(dev, 'run_parallel', small_local_memory):
                result = mg.get_amplitude_grating(
                    energy, normal, ucl=dev, polarization=('p',), perRay=True, **args)
            np.testing.assert_allclose(result, [expected[1].diagonal()]*2,
                                       atol=atol, rtol=0)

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

    def test_requested_order_buffers_and_calculator(self):
        material = rm.Grating(substrate=rm.Material('Au', rho=19.3),
                              truncation=5, integrationTolerance=1e-7)
        density = np.array([[600., -725.], [600., 850.]])
        cases = ((False, [1, -1, 0, -1], 4), (True, [[-1, 1], [-1, 0]], 1))
        for perRay, orders, columns in cases:
            args = dict(rho=density, perRay=perRay, order=orders, depth=85e-6, aspect=0.4)
            expected = material.get_amplitude(200., 0.14, **args)
            for calculator in (False, True):
                with self.subTest(calculator=calculator, perRay=perRay), \
                        patch.object(self.ucl, 'run_parallel', wraps=self.ucl.run_parallel) as run:
                    actual = material.get_amplitude(
                        200., 0.14, calculator=calculator, ucl=self.ucl, **args)
                    run.assert_called_once()
                    rows = 3 if calculator else 4
                    self.assertEqual(run.call_args.kwargs['dimension'], rows)
                    self.assertEqual(run.call_args.args[4][0].shape, (rows, 2, columns))
                    np.testing.assert_allclose(actual, expected, atol=self.atol, rtol=0)

    def test_opencl_launches_only_requested_polarization(self):
        material = rm.Grating(substrate=rm.Material('Au', rho=19.3), truncation=5)
        args = dict(rho=800., order=[0, -1], ucl=self.ucl,
                    blaze=np.deg2rad(1.5), antiblaze=np.deg2rad(6.))
        reference = material.get_amplitude([180., 220.], 0.14, **args)
        for pol, kernel, expected in zip(('s', 'p'), ('te', 'tm'), reference):
            with self.subTest(pol=pol), \
                    patch.object(self.ucl, 'run_parallel', wraps=self.ucl.run_parallel) as run:
                actual = material.get_amplitude(
                    [180., 220.], 0.14, polarization=(pol,), **args)
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0], ('get_amplitude_grating_blazed_' + kernel,))
                np.testing.assert_allclose(actual[0], expected, atol=self.atol, rtol=0)
                np.testing.assert_array_equal(actual[1], actual[0])

    def test_shared_runners_batch_one_submission(self):
        material = rm.Grating(substrate=rm.Material('Au', rho=19.3), truncation=4)
        energies = np.linspace(180., 220., 263)
        cosAlpha = np.full(energies.size, 0.035)
        cosAlpha[[0, 127, -1]] = 0.
        args = dict(rho=625., order=[-1, 0], depth=85e-6, aspect=0.4)
        with patch.object(self.ucl, 'run_parallel', self.ucl.run_parallel_max):
            expected = material.get_amplitude(energies, cosAlpha, ucl=self.ucl, **args)

        launchConfig = self.ucl._grouped_launch_config

        def limit_points(*args):
            scalarArgs, scratchBytes, localBytes, pointLimit, groupSize = launchConfig(*args)
            return scalarArgs, scratchBytes, localBytes, min(pointLimit, 127), groupSize

        for runner in (self.ucl.run_parallel_max, self.ucl.run_parallel_desktop):
            with self.subTest(runner=runner.__name__):
                with patch.object(self.ucl, 'run_parallel', wraps=runner) as run, \
                        patch.object(self.ucl, '_grouped_launch_config',
                                     side_effect=limit_points), \
                        patch.object(self.ucl, '_work_group_launch',
                                     wraps=self.ucl._work_group_launch) as launch:
                    actual = material.get_amplitude(
                        energies, cosAlpha, ucl=self.ucl, **args)
                run.assert_called_once()
                self.assertEqual(run.call_args.kwargs['dimension'], 260)
                counts = [call.args[2] for call in launch.call_args_list]
                self.assertEqual(sum(counts), 260)
                self.assertLessEqual(max(counts), 127)
                np.testing.assert_allclose(actual, expected, atol=self.atol, rtol=0)

    def test_reduced_te_uses_shared_runners(self):
        energies = np.linspace(100., 1000., 267)
        normal = np.sin(np.deg2rad(np.linspace(1.8, 2.2, len(energies))))
        orders = -(np.arange(len(energies)) % 4)
        args = dict(rho=np.linspace(780., 820., len(energies)), order=orders,
                    perRay=True, depth=np.inf, aspect=0.6, polarization=('s',))
        for solver, size in [('4+4', 'auto'), ('4+4+4', 32)]:
            material = rm.Grating(
                substrate=rm.Material('Ni', rho=8.902), reducedSolver=solver,
                openCLWorkGroupSize=size)
            reference = material.get_amplitude(energies, normal, **args)
            for runner in (self.ucl.run_parallel_max, self.ucl.run_parallel_desktop):
                with self.subTest(solver=solver, runner=runner.__name__), \
                        patch.object(self.ucl, 'run_parallel', wraps=runner) as run:
                    actual = material.get_amplitude(energies, normal, ucl=self.ucl, **args)
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0], 'get_amplitude_grating_reduced_te')
                self.assertIsInstance(run.call_args.args[1][-1], self.ucl.cl_precisionF)
                self.assertEqual(run.call_args.args[4][0].shape, (len(energies), 1))
                self.assertEqual(run.call_args.kwargs['workGroupSize'], size)
                np.testing.assert_allclose(actual, reference, atol=self.atol, rtol=0)
                np.testing.assert_array_equal(actual[0], actual[1])
            # Request both signs, with multiple columns and repeated orders.
            scan = dict(args, rho=-800., order=[1, -1, 2, 0, 1], perRay=False)
            expected = material.get_amplitude(500., 0.12, **scan)
            actual = material.get_amplitude(500., 0.12, ucl=self.ucl, **scan)
            np.testing.assert_allclose(actual, expected, atol=self.atol, rtol=0)

    def test_reduced_sp_shares_one_kernel(self):
        material = rm.Grating(substrate=rm.Material('Au', rho=19.3),
                              reducedSolver='4+4+4', openCLWorkGroupSize=32)
        energies = np.linspace(100., 1000., 267)
        normal = np.sin(np.deg2rad(np.linspace(1.8, 2.2, len(energies))))
        args = dict(rho=np.linspace(780., 820., len(energies)), depth=np.inf,
                    aspect=0.6, order=-(np.arange(len(energies)) % 4), perRay=True)
        reference = material.get_amplitude(energies, normal, **args)
        for runner in (self.ucl.run_parallel_max, self.ucl.run_parallel_desktop):
            for pol in [('s', 'p'), ('p',)]:
                with self.subTest(runner=runner.__name__, polarization=pol), \
                        patch.object(self.ucl, 'run_parallel', wraps=runner) as run:
                    actual = material.get_amplitude(
                        energies, normal, ucl=self.ucl, polarization=pol, **args)
                    run.assert_called_once()
                    self.assertEqual(run.call_args.args[0], 'get_amplitude_grating_reduced_sp')
                    self.assertEqual(run.call_args.args[4][0].shape, (len(energies), len(pol)))
                    expected = reference if len(pol) == 2 else (reference[1],)*2
                    np.testing.assert_allclose(actual, expected, atol=self.atol, rtol=0)
        scan = dict(args, rho=[800., -800., 800.], order=[0, -1, 1, 2, -3, 1],
                    perRay=False, calculator=True)
        expected = material.get_amplitude(500., 0.12, **scan)
        actual = material.get_amplitude(500., 0.12, ucl=self.ucl, **scan)
        np.testing.assert_allclose(actual, expected, atol=self.atol, rtol=0)

    def test_larger_reduced_bases_and_compact_workspace(self):
        substrate = rm.Material('Ni', rho=8.902)
        energies = np.linspace(180., 1000., 37)
        normal = np.sin(np.deg2rad(np.linspace(1.8, 2.2, len(energies))))

        def force_compact(kernel, scalars, *args, **kwargs):
            fallback, scratch, size = kwargs.pop('localMemoryFallback')
            self.assertLess(size, kwargs['localMemoryBytes'])
            return self.ucl.run_parallel_max(
                kernel, fallback, *args, **dict(kwargs, localMemoryBytes=size,
                                                scratchBytesPerPoint=scratch))

        for solver, count, physical in [('4+4+4', 4, 4), ('auto', 4, 8),
                                        ('auto', 8, 8), ('16+4+4', 16, 16)]:
            g = rm.Grating(substrate=substrate, reducedSolver=solver, openCLWorkGroupSize=17)
            args = dict(rho=800., depth=np.inf, aspect=0.6, order=-np.arange(count))
            reference = np.array(g.get_amplitude(energies, normal, **args))
            with self.subTest(count=count), \
                    patch.object(self.ucl, 'run_parallel', wraps=self.ucl.run_parallel) as run:
                actual = g.get_amplitude(energies, normal, ucl=self.ucl, **args)
                run.assert_called_once()
                self.assertEqual(run.call_args.args[1][:4], [physical+8, physical, physical, 51])
                np.testing.assert_allclose(actual, reference, atol=self.atol, rtol=0)
            orders = np.arange(len(energies)) % count
            for pol in [('s',), ('p',), ('s', 'p')]:
                with self.subTest(count=count, polarization=pol), \
                        patch.object(self.ucl, 'run_parallel', side_effect=force_compact):
                    actual = g.get_amplitude(
                        energies, normal, ucl=self.ucl, perRay=True, polarization=pol,
                        **dict(args, order=-orders))
                    selected = reference[:, orders, np.arange(len(energies))]
                    expected = selected if len(pol) == 2 else (selected['sp'.index(pol[0])],)*2
                    np.testing.assert_allclose(actual, expected, atol=self.atol, rtol=0)

    def test_blazed_reduced_matches_numpy(self):
        energy = np.linspace(100., 1000., 23)
        normal = np.sin(np.deg2rad(np.linspace(1.9, 2.1, len(energy))))
        args = dict(rho=np.linspace(790., 810., len(energy)),
                    blaze=np.deg2rad(1.5), antiblaze=np.deg2rad(6.))

        def force_compact(kernel, scalars, *args, **kwargs):
            fallback, scratch, size = kwargs.pop('localMemoryFallback')[-1]
            return self.ucl.run_parallel_max(
                kernel, fallback, *args, **dict(kwargs, localMemoryBytes=size,
                                                scratchBytesPerPoint=scratch))

        for solver, count in [('4+4+4', 4), ('auto', 8), ('auto', 16)]:
            g = rm.Grating(substrate=rm.Material('Ni', rho=8.902),
                           reducedSolver=solver, openCLWorkGroupSize=17)
            orders = -np.arange(count)
            with self.subTest(solver=solver, count=count), patch.object(
                    self.ucl, 'run_parallel', wraps=self.ucl.run_parallel) as launch:
                expected = np.array(g.get_amplitude(energy, normal, order=orders, **args))
                actual = g.get_amplitude(energy, normal, order=orders, ucl=self.ucl, **args)
                sizes = [call.args[1][0] for call in launch.call_args_list]
                if solver == 'auto':
                    self.assertGreater(len(set(sizes)), 1)
                else:
                    launch.assert_called_once()
                for call in launch.call_args_list:
                    self.assertEqual(call.args[0], 'get_amplitude_grating_blazed_reduced')
                np.testing.assert_allclose(actual, expected, atol=self.atol, rtol=0)
            choice = np.arange(len(energy)) % count
            for pol in ('s', 'p'):
                with self.subTest(count=count, pol=pol), patch.object(
                        self.ucl, 'run_parallel', side_effect=force_compact):
                    actual = g.get_amplitude(energy, normal, ucl=self.ucl, order=-choice,
                                             perRay=True, polarization=(pol,), **args)
                    ref = expected['sp'.index(pol), choice, np.arange(len(choice))]
                    np.testing.assert_allclose(actual, (ref, ref), atol=self.atol, rtol=0)

    def test_bethe_opencl_windows(self):
        # Include a 28+4+4 projection. Its FP64 triangle alone exceeds
        # 32 KiB. Exercise the device-selected and fully spilled layouts.
        energy = np.array([200., 500., 1000., 1245., 1000., 1500., 4000.])
        args = dict(E=energy, beamInDotNormal=np.sin(np.deg2rad(
            [2., 2., 3.475, 3., 4.25, 5., 5.])), order=-1,
            rho=[1200., 800., 400., 400., 600., 400., 400.])
        gold = rm.Material('Au', rho=19.32, table='Chantler total')
        bare = rm.Grating(substrate=gold, reducedSolver='auto')
        coated = rm.Grating(substrate='Si', coating=gold, cThickness=50., reducedSolver='auto')
        facets = dict(blaze=np.deg2rad(1.5), antiblaze=np.deg2rad(6.))
        for material, profile in [(bare, facets), (coated, facets),
                                  (bare, dict(aspect=.5, depth=15e-6)),
                                  (bare, dict(aspect=.5, depth=np.inf))]:
            with self.subTest(profile=profile, coating=material.cThickness):
                reference = material.get_amplitude(**args, **profile)
                with patch.object(self.ucl, 'run_parallel', wraps=self.ucl.run_parallel) as run:
                    actual = material.get_amplitude(**args, **profile, ucl=self.ucl)
                sizes = {call.args[1][0] for call in run.call_args_list}
                self.assertEqual(sizes, {16, 20, 28, 36} if profile is facets else {16, 20})
                self.assertEqual(sum(c.kwargs['dimension'] for c in run.call_args_list),
                                 len(energy))
                np.testing.assert_allclose(actual, reference, atol=self.atol, rtol=0)

    def test_coated_reduced_profiles_and_compact_workspace(self):
        def force_compact(kernel, scalars, *args, **kwargs):
            layouts = kwargs.pop('localMemoryFallback')
            fallback, scratch, size = layouts[0] if isinstance(layouts, list) else layouts
            self.assertLess(size, kwargs['localMemoryBytes'])
            return self.ucl.run_parallel_max(
                kernel, fallback, *args, **dict(kwargs, localMemoryBytes=size,
                                                scratchBytesPerPoint=scratch))

        energies = np.array([200., 500., 517., 735., 937., 980.])
        normal = np.sin(np.deg2rad(2.))
        for solver, depth, thickness in [('4+4', 85., 0.), ('8+4+4', 85., 5.),
                                         ('8+4+4', 0., 10.), ('4+4+4', 20., 20.),
                                         ('16+4+4', 10., 20.), ('8+4+4', np.inf, 5.),
                                         ('8+4+4', None, 5.), ('16+4+4', None, 20.)]:
            g = rm.Grating(substrate=rm.Material('Si', rho=2.33),
                            coating=rm.Material('Au', rho=19.3),
                            cThickness=10*thickness, reducedSolver=solver,
                            openCLWorkGroupSize=17)
            if depth is None:
                shape = dict(blaze=np.deg2rad(1.5), antiblaze=np.deg2rad(6.))
                kernel = 'get_amplitude_grating_blazed_coated'
            else:
                shape = dict(depth=depth*1e-6, aspect=0.6)
                kernel = 'get_amplitude_grating_layers'
            pols = ('s',) if solver == '4+4' else ('s', 'p')
            args = dict(rho=800., order=-np.arange(4), polarization=pols, **shape)
            with self.subTest(solver=solver, depth=depth, thickness=thickness):
                expected = np.array(g.get_amplitude(energies, normal, **args))
                with patch.object(self.ucl, 'run_parallel', wraps=self.ucl.run_parallel) as run:
                    actual = g.get_amplitude(energies, normal, ucl=self.ucl, **args)
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0], kernel)
                np.testing.assert_allclose(actual, expected, atol=self.atol, rtol=0)
                choice = np.arange(len(energies)) % 4
                for pol in pols:
                    with patch.object(self.ucl, 'run_parallel', side_effect=force_compact):
                        actual = g.get_amplitude(
                            energies, normal, ucl=self.ucl, perRay=True,
                            **dict(args, order=-choice, polarization=(pol,)))
                    ref = expected['sp'.index(pol), choice, np.arange(len(choice))]
                    np.testing.assert_allclose(actual, (ref, ref), atol=self.atol, rtol=0)

    def test_single_precision_at_mean_critical_angle(self):
        # The incident diagonal nearly cancels. Check both workspace
        # layouts, including the handoff from both roots to a coating.
        ucl = mcl.XRT_CL('materials.cl', targetOpenCL=self.deviceIndex,
                         precisionOpenCL='float32')
        carbon = rm.Material('C', rho=2.2, table='Chantler total')
        energy = np.geomspace(1000., 20000., 47)
        chi = carbon.get_refractive_index(energy)**2-1
        normal = np.sqrt(-0.6*chi.real)
        args = dict(rho=800., aspect=0.6, depth=np.inf, order=-np.arange(8))

        def compact(kernel, scalars, *buffers, **kwargs):
            kwargs['localMemoryBytes'] = 2**40
            return ucl.run_parallel_max(kernel, scalars, *buffers, **kwargs)

        for thickness in (0., 50.):
            g = rm.Grating(substrate=carbon, coating=rm.Material('Si', rho=2.33),
                            cThickness=thickness, reducedSolver='8+4+4')
            expected = np.array(g.get_amplitude(energy, normal, **args))
            for runner in (ucl.run_parallel_max, compact):
                with self.subTest(thickness=thickness, layout=runner.__name__), \
                        patch.object(ucl, 'run_parallel', side_effect=runner), \
                        patch.object(grating_reduced, '_numpy', side_effect=AssertionError), \
                        patch.object(grating_layers, '_numpy', side_effect=AssertionError):
                    actual = np.array(g.get_amplitude(energy, normal, ucl=ucl, **args))
                    np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=0)
                    np.testing.assert_allclose(abs(actual)**2, abs(expected)**2,
                                               atol=1e-5, rtol=0)

    def test_single_precision_near_layer_resonances(self):
        # Doubling the middle layer crosses a cotangent pole near these
        # energies. Check the complex phase as well as the power.
        ucl = mcl.XRT_CL('materials.cl', targetOpenCL=self.deviceIndex,
                         precisionOpenCL='float32')
        # WWG at the QCT beamline reaches a pole six doublings before
        # the final match. The original FP32 kernel returned NaN or gain.
        wwg = rm.Grating(substrate='Au', truncation=25, reducedSolver='auto')
        scan = dict(E=[9820.624401652276, 9832.77863303011, 9822.446938991217],
                    beamInDotNormal=[.057914061315938556, .057902357136208664,
                                     .057903220689677806],
                    rho=[750.9184041890632, 785.6458303858134, 762.9662000425512],
                    aspect=.6, order=[0, -1, -2])
        # Doubling the thickness moves the same pole one step earlier
        # and exercises the host retry for the bounded device loop.
        for depth in (35e-6, 70e-6):
            expected = wwg.get_amplitude(**scan, depth=depth)
            actual = wwg.get_amplitude(**scan, depth=depth, ucl=ucl)
            np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=0)
        args = dict(E=[517., 790., 937., 965.], beamInDotNormal=np.sin(np.deg2rad(2.)),
                    rho=800., depth=85e-6, aspect=0.6, order=-np.arange(8))
        for solver in ('8+4+4', '16+4+4'):
            g = rm.Grating(substrate=rm.Material('Si', rho=2.33),
                           coating=rm.Material('Au', rho=19.3), cThickness=50.,
                           reducedSolver=solver)
            expected = g.get_amplitude(**args)
            actual = g.get_amplitude(**args, ucl=ucl)
            np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=0)

    def test_blazed_single_precision_sign_iteration(self):
        # Both slow convergence at cutoff and ill-conditioned intermediate
        # pivots occur in this 400 lines/mm scan. Exercise both workspaces.
        ucl = mcl.XRT_CL('materials.cl', targetOpenCL=self.deviceIndex,
                         precisionOpenCL='float32')
        energies = np.array([200., 795.2635, 813.9, 814., 814.5, 900.76, 901.53436, 980.])
        normal = np.sin(np.deg2rad(2.))
        args = dict(rho=400., order=-np.arange(4),
                    blaze=np.deg2rad(1.5), antiblaze=np.deg2rad(6.))

        def compact(kernel, scalars, *buffers, **kwargs):
            kwargs['localMemoryBytes'] = 2**40
            return ucl.run_parallel_max(kernel, scalars, *buffers, **kwargs)

        for thickness in (0., 50.):
            g = rm.Grating(substrate=rm.Material('Au', rho=19.32),
                           coating=rm.Material('Si', rho=2.33),
                           cThickness=thickness, reducedSolver='8+4+4')
            expected = np.array(g.get_amplitude(energies, normal, **args))
            for runner in (ucl.run_parallel_max, compact):
                with self.subTest(thickness=thickness, layout=runner.__name__), \
                        patch.object(ucl, 'run_parallel', side_effect=runner) as run:
                    actual = np.array(g.get_amplitude(energies, normal, ucl=ucl, **args))
                    run.assert_called_once()
                    np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=0)
                    np.testing.assert_allclose(abs(actual)**2, abs(expected)**2,
                                               atol=1e-5, rtol=0)

        with self.assertWarnsRegex(RuntimeWarning, 'above 6 degrees'):
            steep = g.get_amplitude(200., normal, ucl=ucl,
                                    **dict(args, antiblaze=np.deg2rad(7.)))
        self.assertTrue(np.isfinite(steep).all())

    def test_blazed_reduced_mixed_rk45_retry(self):
        g = rm.Grating(substrate=rm.Material('Ni', rho=8.902), reducedSolver='8+4+4')
        args = dict(rho=800., order=-1, blaze=np.deg2rad(1.5), antiblaze=np.deg2rad(6.))
        # Ordinary convergence, slow convergence near cutoff, wrong mode count.
        energy = np.array([200., 407., 750.])
        normal = np.sin(np.deg2rad([2., 2., 5.]))
        with patch.object(self.ucl, 'run_parallel', wraps=self.ucl.run_parallel) as run:
            actual = np.array(g.get_amplitude(energy, normal, ucl=self.ucl, **args))
        self.assertEqual([call.kwargs['dimension'] for call in run.call_args_list], [3, 1])
        reduced = g.get_amplitude(energy[:2], normal[:2], **args)
        np.testing.assert_allclose(actual[:, :2], reduced, rtol=0, atol=self.atol)
        full = rm.Grating(substrate=g.substrate, truncation=g.truncation)
        expected = full.get_amplitude(energy[2], normal[2], ucl=self.ucl, **args)
        np.testing.assert_allclose(actual[:, 2], expected, rtol=0, atol=self.atol)

    def test_variable_work_group_matches_explicit_size(self):
        materialArgs = dict(substrate=rm.Material('Au', rho=19.3),
                            coating=rm.Material('Ni', rho=8.902),
                            cThickness=45, truncation=9)
        fixed = rm.Grating(openCLWorkGroupSize=64, **materialArgs)
        args = dict(rho=[1800., -2100., 2400.], order=[-1, 0, 1], ucl=self.ucl,
                    blaze=np.deg2rad(3.2), antiblaze=np.pi/2)
        energies = [180., 200., 220.]
        expected = fixed.get_amplitude(energies, 0.14, **args)
        cases = (('auto', self.ucl.run_parallel_max),
                 ('auto', self.ucl.run_parallel_desktop),
                 (17, self.ucl.run_parallel_max))
        for size, runner in cases:
            with self.subTest(size=size, runner=runner.__name__):
                variable = rm.Grating(openCLWorkGroupSize=size, **materialArgs)
                with patch.object(self.ucl, 'run_parallel', wraps=runner) as run, \
                        patch.object(self.ucl, '_work_group_launch',
                                     wraps=self.ucl._work_group_launch) as launch:
                    actual = variable.get_amplitude(energies, 0.14, **args)
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0], (
                    'get_amplitude_grating_blazed_te', 'get_amplitude_grating_vertical_tm'))
                launch.assert_called_once()
                actualSize = launch.call_args.args[3]
                self.assertGreater(actualSize, 0)
                if size != 'auto':
                    self.assertEqual(actualSize, size)
                np.testing.assert_allclose(actual, expected, atol=self.atol, rtol=0)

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

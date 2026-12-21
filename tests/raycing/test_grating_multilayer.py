"""Laminar multilayers, positive and negative orders and both polarizations."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from xrt.backends import raycing
from xrt.backends.raycing import materials as rm, myopencl as mcl, oes as roe
from xrt.backends.raycing.materials import grating_layers, grating_multilayer
from xrt.backends.raycing.materials.grating_basis import stack_widths
from xrt.backends.raycing.physconsts import CHBAR
from xrt.backends.raycing.sources import Beam


class TestMultilayerGrating(unittest.TestCase):
    def setUp(self):
        self.z = np.sin(np.deg2rad([0.85, 1.44, 2.]))
        self.energy = np.array([2900., 3000., 3100.])
        self.stack = [('Cr', 52.5), ('C', 52.5)]
        self.args = dict(rho=1200., aspect=0.26, order=[-1, 0, 1])

    def test_mirror_bilayer_inputs(self):
        layers = dict(tLayer=rm.Material('C', rho=2.2), tThickness=57.75,
                      bLayer=rm.Material('Cr', rho=7.19), bThickness=47.25,
                      nPairs=5, substrate=rm.Material('Si', rho=2.33))
        mirror = rm.Multilayer(**layers)
        mg = rm.MultilayerGrating(**layers, truncation=2)
        self.assertIsInstance(mg, rm.Multilayer)
        self.assertNotIsInstance(mg, rm.Coated)
        self.assertEqual(mg.ridge, ((mirror.bLayer, mirror.bThickness),
                                    (mirror.tLayer, mirror.tThickness)))
        np.testing.assert_allclose(mg.get_amplitude(self.energy, self.z),
                                   mirror.get_amplitude(self.energy, self.z))
        mg.tThickness = 41.
        mg.nPairs = 7
        explicit = rm.MultilayerGrating(
            layers['substrate'], [(mirror.bLayer, 47.25), (mirror.tLayer, 41.)],
            repeats=7, truncation=2)
        self.assertEqual(mg.ridge, explicit.ridge)
        self.assertEqual(mg.bThickness, explicit.bThickness)
        self.assertEqual(mg.tThickness, explicit.tThickness)
        self.assertEqual(mg.repeats, (7, 7))
        args = dict(depth=7.5e-6, **self.args)
        np.testing.assert_allclose(mg.get_amplitude(self.energy, self.z, **args),
                                   explicit.get_amplitude(self.energy, self.z, **args))
        mg.nPairs = 10**6
        self.assertEqual(mg.dti.strides, (0,))
        self.assertEqual(mg.dbi.strides, (0,))
        self.assertEqual(mg.get_t_thickness(None, None, 999999), 41.)
        for extra in (dict(ridge=self.stack), dict(repeats=3),
                      dict(grooveRepeats=2), dict(preset='checkerboard')):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                rm.MultilayerGrating(**layers, **extra)

    def test_flat_limit(self):
        """Compare complex specular reflection to scalar Fresnel recursion."""
        mg = rm.MultilayerGrating('Si', self.stack, repeats=50)
        s, p = mg.get_amplitude(self.energy, self.z, **self.args)
        k = self.energy/CHBAR
        for tm, field in enumerate((s, p)):
            def wave(medium):
                eps = np.conj(medium.get_refractive_index(self.energy))**2
                q = np.sqrt(self.z**2 + (eps-1))
                return q, q/eps if tm else q

            _, y = wave(mg.substrate)
            height = 0.
            for medium, width in mg.ridge*50:
                q, adm = wave(medium)
                r = (adm-y)/(adm+y)*np.exp(2j*k*width*q)
                y = adm*(1-r)/(1+r)
                height += width
            reference = (self.z-y)/(self.z+y)*np.exp(-2j*k*height*self.z)
            np.testing.assert_allclose(field[1], np.conj(reference), atol=1e-10, rtol=0)
            np.testing.assert_allclose(field[[0, 2]], 0, atol=1e-11)

    def test_checkerboard_vs_sequential_admittance(self):
        """Build the actual interfaces explicitly and propagate layer by layer."""
        count, n, width = 13, 3, 52.5
        mg = rm.MultilayerGrating('Si', self.stack, repeats=count,
                                  preset='checkerboard', truncation=n)
        orders = np.arange(-n, n+1)
        eye = np.eye(len(orders))
        k = self.energy/CHBAR
        shift = (2*np.pi*1200e-7/k)[:, None]*orders
        x = np.sqrt(1-self.z**2)[:, None]
        b2 = self.z[:, None]**2 - shift*(2*x+shift)
        beta = np.sqrt(b2+0j)
        mask = 0.26*np.sinc(0.26*(orders[:, None]-orders))
        phases = np.pi*0.26*orders - (k*width*2*count)[:, None]*(
            self.z[:, None]+beta.real)
        eps = [np.conj(m.get_refractive_index(self.energy))[:, None, None]**2
               for m in (mg.substrate, mg.ridge[0][0], mg.ridge[1][0])]
        sub, a, b = eps
        layers = [(sub, a)] + [(a, b), (b, a)]*(count-1) + [(a, b), (b, 1.)]
        actual = mg.get_amplitude(self.energy, self.z, rho=1200., aspect=0.26,
                                  order=orders)
        for tm, field in enumerate(actual):
            y = eye*np.sqrt(b2[:, :, None]+(sub-1))/(sub if tm else 1.)
            for land, groove in layers:
                dielectric = groove*eye + (land-groove)*mask
                if tm:
                    m = eye/groove + (1/land-1/groove)*mask
                    tangent = eye*(x+shift)[:, :, None]
                    h = eye - tangent @ np.linalg.inv(dielectric) @ tangent
                else:
                    m = None
                    h = b2[:, :, None]*eye + (dielectric-eye)
                y = grating_layers._propagate(k*width, m, h, y)
            rhs = (2*self.z[:, None]*eye[n])[:, :, None]
            r = np.linalg.solve(y+beta[:, :, None]*eye, rhs)[:, :, 0]-eye[n]
            r *= np.exp(1j*phases)*np.sqrt(beta.real/self.z[:, None])
            np.testing.assert_allclose(field, np.conj(r.T), atol=1e-9, rtol=0)

    def test_plan_and_presets(self):
        for name, offset, count in [('coated', 75., 49), ('checkerboard', 52.5, 49),
                                    ('etched', 0., 50)]:
            mg = rm.MultilayerGrating('Si', self.stack, repeats=50, preset=name)
            self.assertEqual(mg.truncation, 7)
            _, plan, height = grating_multilayer._plan(mg, offset)
            self.assertEqual(height, 5250.)
            self.assertEqual(max(layer[-1] for layer in plan), count)
            explicit = rm.MultilayerGrating(
                'Si', self.stack, repeats=50, preset='custom',
                groove=() if name == 'etched' else self.stack)
            # Compare the two layer plans in exactly the same Fourier space.
            mg.truncation = explicit.truncation
            expected = explicit.get_amplitude(
                self.energy, self.z, depth=offset*1e-7, **self.args)
            field = mg.get_amplitude(self.energy, self.z, depth=75e-7, **self.args)
            np.testing.assert_allclose(field, expected, atol=1e-11)
        mg = rm.MultilayerGrating('Si', self.stack, repeats=10**6)
        _, plan, _ = grating_multilayer._plan(mg, 75.)
        self.assertLess(len(plan), 12)
        self.assertIn(10**6-1, [layer[-1] for layer in plan])

    def test_custom_unequal_periods_and_counts(self):
        groove = [(None, 15.), ('Ni', 55.)]
        mg = rm.MultilayerGrating('Si', self.stack, groove, (9, 12), preset='custom')
        expanded = rm.MultilayerGrating(
            'Si', self.stack*9, groove*12, preset='custom')
        expected = expanded.get_amplitude(self.energy, self.z, depth=25e-7, **self.args)
        field = mg.get_amplitude(self.energy, self.z, depth=25e-7, **self.args)
        np.testing.assert_allclose(field, expected, atol=1e-10, rtol=0)
        selected = mg.get_amplitude_grating(
            self.energy, self.z, perRay=True, depth=25e-7, polarization=('p',), **self.args)
        np.testing.assert_allclose(selected, [expected[1].diagonal()]*2, atol=1e-10)

    def test_fp32_reference_admittance(self):
        """Match the incident wave with a material-dependent floor at grazing."""
        remote = Mock(cl_program=[], useZMQ=True, cl_precisionF=np.float32,
                      cl_precisionC=np.complex64)
        remote.run_parallel.return_value = [np.zeros((2, 2, 3), dtype=np.complex64)]
        mg = rm.MultilayerGrating('Si', self.stack, repeats=50, preset='etched')
        normal = np.array([1e-6, .04])
        mg.get_amplitude(3000., normal, ucl=remote, **self.args)
        kernel, scalars, inputs = remote.run_parallel.call_args.args[:3]
        self.assertEqual(kernel, 'get_amplitude_grating_multilayer')
        rays, chi = inputs[:2]
        floor = 0.5*np.sqrt(np.max(abs(chi[0])))
        self.assertLess(normal[0], floor)
        self.assertLess(floor, normal[1])
        np.testing.assert_allclose(rays[:, 4], [floor, normal[1]], rtol=1e-7)
        # A worker running the Taylor slab must still receive its safe limit.
        self.assertIsInstance(scalars[6], np.float32)
        self.assertEqual(scalars[6], 1.)

    @unittest.skipUnless(mcl.isOpenCL, 'PyOpenCL is unavailable')
    def test_fp32_etched_peak(self):
        """Check both complex fields where repeated Cr/C layers amplify roundoff."""
        device = mcl.XRT_CL('materials.cl', targetOpenCL='auto', precisionOpenCL='float32')
        if not getattr(device, 'cl_program', ()):
            self.skipTest('No compatible OpenCL device')
        si, cr, c = [rm.Material(symbol, rho=rho, table='Henke')
                     for symbol, rho in [('Si', 2.33), ('Cr', 7.19), ('C', 2.2)]]
        mg = rm.MultilayerGrating(si, [(cr, 47.25), (c, 57.75)], repeats=50,
                                  preset='etched', truncation=7)
        normal = np.sin(np.deg2rad(np.linspace(1.1, 1.3, 51)))
        expected = mg.get_amplitude(3000., normal, **self.args)
        actual = mg.get_amplitude(3000., normal, ucl=device, **self.args)
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)

    def test_signed_density_and_calculator(self):
        mg = rm.MultilayerGrating('Si', self.stack, repeats=4, preset='etched')
        rho = np.array([-1200., 1250., -1200., 1250.])
        order = np.array([1, -1, 1, 1])
        result = mg.get_amplitude_grating(
            3000., self.z[0], rho, order, perRay=True, calculator=True)
        expected = mg.get_amplitude_grating(
            3000., self.z[0], abs(rho), order*np.sign(rho), perRay=True)
        np.testing.assert_allclose(result, expected, atol=1e-12)
        self.assertEqual(result[0][-1], 0.)  # evanescent +1
        self.assertGreater(abs(result[0][0]), 0.)

    def test_bethe_stack_widths(self):
        # Move the two refracted beams through the first and second Bragg
        # peaks at fixed order spacing, as in the web predictor checks.
        step = np.full(4, .0005)
        t = 1-step*np.array([1., 1., 4., 8.])
        z = np.sqrt(1-t*t)
        order = -np.ones((4, 1), int)
        bottom = np.full(4, .0002+0j)
        top = np.full(4, .0003+0j)
        mean = (2*bottom.real+3*top.real)/5
        k = np.array([0., 1., 1., 2.])*np.pi/(50*np.sqrt(z*z+mean))
        k[0] = .1
        args = z, t, step, order, k, .3, bottom, top, 20., 30., 40
        predicted = stack_widths(*args, etched=False, transmit=False)
        np.testing.assert_array_equal(predicted[:, 0], [7, 11, 11, 15])
        k[:] = 1.9
        top.imag[:] = .003
        for transmit, width in [(False, 8), (True, 9)]:
            predicted = stack_widths(*args, etched=True, transmit=transmit)
            self.assertEqual(predicted[0, 0], width)

    def test_auto_bilayer_matches_fixed_widths(self):
        mg = rm.MultilayerGrating('Si', self.stack, repeats=50, preset='coated')
        scan = dict(E=self.energy, beamInDotNormal=self.z, depth=7.5e-6, **self.args)
        with patch.object(grating_multilayer, '_numpy', wraps=grating_multilayer._numpy) as run:
            actual = np.array(mg.get_amplitude(**scan))
        self.assertEqual({len(c.args[5]) for c in run.call_args_list}, {15, 23})
        selected = mg.get_amplitude(**scan, perRay=True)
        np.testing.assert_allclose(selected, actual.diagonal(axis1=1, axis2=2), atol=1e-11)
        mg.truncation = 7
        narrow = np.array(mg.get_amplitude(**scan))
        mg.truncation = 11
        wide = np.array(mg.get_amplitude(**scan))
        self.assertGreater(np.max(abs(narrow-wide)), 1e-6)
        np.testing.assert_allclose(np.minimum(abs(actual-narrow), abs(actual-wide)), 0.,
                                   atol=1e-11)

    def test_profiled_rays(self):
        mg = rm.MultilayerGrating(substrate='Si', tLayer='C', tThickness=52.5,
                                  bLayer='Cr', bThickness=52.5, nPairs=5)
        oe = roe.VLSLaminarGrating(
            bl=raycing.BeamLine(), material=mg, rho=1200., coeffs=[1., 0.03],
            depth=7.5e-6, aspect=0.26, order=-1, propagationMode='rays')
        beam = Beam(nrays=3)
        beam.state[:] = 1
        beam.E[:] = self.energy
        beam.y[:] = [-1., 0., 1.]
        beam.z[:] = 0.001
        beam.c[:] = -self.z
        beam.b[:] = np.sqrt(1-beam.c**2)
        with patch.object(mg, 'get_amplitude_grating', wraps=mg.get_amplitude_grating) as run:
            reflected, local = oe.reflect(beam)
        run.assert_called_once()
        self.assertTrue(run.call_args.kwargs['perRay'])
        np.testing.assert_allclose(run.call_args.args[2], oe.local_g(local.x, local.y)[1])
        self.assertTrue(np.all((reflected.Jss > 0) & (reflected.Jss < 1)))

    def test_invalid_inputs(self):
        for kw in [dict(ridge=[]), dict(ridge=[('Cr', -1.)]), dict(repeats=0),
                   dict(preset='unknown'), dict(groove=self.stack),
                   dict(preset='checkerboard', ridge=[('Cr', 1.), ('C', 2.)])]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                rm.MultilayerGrating('Si', **{'ridge': self.stack, **kw})
        mg = rm.MultilayerGrating('Si', self.stack)
        for kw in [dict(depth=np.inf), dict(blaze=0.02, antiblaze=0.03), dict(order=8)]:
            with self.assertRaises(ValueError):
                mg.get_amplitude(3000., 0.03, rho=1200., **kw)


if __name__ == '__main__':
    unittest.main()

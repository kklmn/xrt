"""Reflection and transmission of finite gratings and zone plates."""
import unittest

import numpy as np

from xrt.backends import raycing
from xrt.backends.raycing import materials as rm, myopencl as mcl, oes as roe
from xrt.backends.raycing.physconsts import CHBAR
from xrt.backends.raycing.sources import Beam


class TransmissionTests(unittest.TestCase):
    def setUp(self):
        self.scan = dict(E=[800., 1000., 1100.], beamInDotNormal=[1., .84, .95],
                         order=np.arange(-3, 4), rho=[10000., -12000., 13000.])
        self.relief = dict(depth=18e-6, aspect=.42)
        self.facets = dict(blaze=.04, antiblaze=.3)

    def test_lossless_flux(self):
        a = rm.Material('Si', rho=2.33, refractiveIndex=0.993+0j)
        b = rm.Material('C', rho=2., refractiveIndex=0.984+0j)
        kw = dict(truncation=3, substThickness=120.)
        for grating, profile in [
                (rm.Grating(substrate=a, **kw), self.relief),
                (rm.Grating(substrate=a, coating=b, cThickness=75., **kw), self.relief),
                (rm.Grating(substrate=a, coating=b, cThickness=25.,
                            integrationTolerance=1e-9, **kw), self.facets),
                (rm.ZonePlate(b, 145., a, **kw), {}),
                (rm.MultilayerGrating(a, [(b, 23.), (a, 51.)], repeats=9, **kw),
                 self.relief)]:
            with self.subTest(material=type(grating).__name__, profile=profile):
                grating.geom = 'reflected'
                r = np.asarray(grating.get_amplitude(**self.scan, **profile))
                grating.geom = 'transmitted'
                t = np.asarray(grating.get_amplitude(**self.scan, **profile))
                power = (abs(r)**2+abs(t)**2).sum(axis=1)
                np.testing.assert_allclose(power, 1., rtol=0,
                                           atol=2e-6 if 'blaze' in profile else 1e-10)

    def test_uniform_membrane(self):
        """A flat substrate has the closed-form Fabry-Perot transmission."""
        grating = rm.Grating(substrate='Si', substThickness=250., geom='transmitted',
                             truncation=3)
        energy = np.array([700., 1100.])
        normal = np.array([.91, .76])
        eps = grating.substrate.get_refractive_index(energy).conj()**2
        q = np.sqrt(normal**2+eps-1)
        length = energy*grating.substThickness/CHBAR
        for tm, actual in enumerate(grating.get_amplitude(energy, normal)):
            y = q/eps if tm else q
            r = (normal-y)/(normal+y)
            expected = ((1-r**2)*np.exp(1j*length*(q-normal)) /
                        (1-r**2*np.exp(2j*length*q)))
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    def test_binary_and_stack_reference_planes(self):
        """The three material classes describe the same rectangular pattern."""
        width = self.relief['depth']*1e7
        aspect = self.relief['aspect']
        kw = dict(truncation=3, substThickness=120.)
        binary = rm.Grating(substrate='Au', **kw)
        plate = rm.ZonePlate('Au', width, 'Au', aspect=aspect, **kw)
        etched = rm.MultilayerGrating('Au', [('Au', width)], preset='etched', **kw)
        orders = self.scan['order'][:, None]*np.sign(self.scan['rho'])
        normal = np.array(self.scan['beamInDotNormal'])
        k = np.array(self.scan['E'])/CHBAR
        shift = 2*np.pi*orders*abs(np.array(self.scan['rho']))*1e-7/k
        exit_cos = np.sqrt(normal**2-shift*(2*np.sqrt(1-normal**2)+shift))
        for geom in ('reflected', 'transmitted'):
            binary.geom = plate.geom = etched.geom = geom
            r = np.asarray(binary.get_amplitude(**self.scan, **self.relief))
            z = np.asarray(plate.get_amplitude(**self.scan))
            m = np.asarray(etched.get_amplitude(**self.scan, aspect=aspect))
            phase = np.exp(1j*np.pi*aspect*orders)
            if geom == 'reflected':
                phase = phase.conj()
                m *= np.exp(-1j*k*width*(normal+exit_cos))
            np.testing.assert_allclose(r, z*phase, atol=2e-11, rtol=0)
            np.testing.assert_allclose(r, m, atol=2e-11, rtol=0)

    def test_repeated_stack_and_selection(self):
        kwargs = dict(substrate='Si', geom='transmitted', substThickness=120., truncation=3)
        pair = [('Cr', 17.), ('C', 25.)]
        mg = rm.MultilayerGrating(ridge=pair, repeats=13, **kwargs)
        expanded = rm.MultilayerGrating(ridge=pair*13, **kwargs)
        fields = expanded.get_amplitude(**self.scan, **self.relief)
        actual = mg.get_amplitude(**self.scan, **self.relief)
        np.testing.assert_allclose(actual, fields, rtol=0, atol=2e-11)
        scan = dict(self.scan, order=[-2, 0, 1])
        selected = mg.get_amplitude(**scan, **self.relief, perRay=True, polarization=('p',))
        expected = fields[1][[1, 3, 4], np.arange(3)]
        np.testing.assert_allclose(selected, [expected, expected], atol=2e-11, rtol=0)

    def test_direction_and_focus(self):
        beam = Beam(nrays=2)
        beam.x[:] = [.015, .019]
        beam.state[:] = 1
        beam.E[:] = 1000.
        for geom, sign in [('transmitted', 1), ('reflected', -1)]:
            plate = rm.ZonePlate('Au', 180., 'Si', 100., truncation=3, geom=geom)
            for cls, kwargs in [
                    (roe.NormalFZP, dict(f=2.)),
                    (roe.GeneralFZP, dict(f1='inf', f2=(0., 0., -sign*2.)))]:
                oe = cls(bl=raycing.BeamLine(), center=[0, 1, 0], pitch=np.pi/2,
                         material=plate, order=1, E=1000., N=500, **kwargs)
                rays, _ = oe.reflect(beam)
                self.assertTrue(np.all(sign*rays.b > 0))
                np.testing.assert_allclose(rays.x+sign*2*rays.a/rays.b, 0., atol=1e-14)
                self.assertTrue(np.all(rays.Jss > 0))

            grating = rm.Grating(substrate='Au', substThickness=100., truncation=3,
                                 geom=geom)
            oe = roe.LaminarGrating(bl=raycing.BeamLine(), center=[0, 1, 0],
                                    pitch=np.pi/2, material=grating, order=1,
                                    rho=1200., propagationMode='rays', **self.relief)
            rays, _ = oe.reflect(beam)
            self.assertTrue(np.all(sign*rays.b > 0))
            expected, _ = grating.get_amplitude(1000., 1., rho=1200., **self.relief)
            np.testing.assert_allclose(rays.Jss, abs(expected)**2, rtol=1e-8)

    def test_reflective_plate_polarization(self):
        # With zero coating height the plate is an isotropic flat mirror.
        # A radial change of polarization basis must cancel in the output.
        plate = rm.ZonePlate('Au', 0., 'Si', geom='reflected')
        oe = roe.NormalFZP(bl=raycing.BeamLine(), center=[0, 1, 0], pitch=np.pi/2,
                           material=plate, order=0, f=2., E=1000., N=500)
        beam = Beam(nrays=3, withAmplitudes=True)
        beam.x[:] = [.01, .01, 0.]
        beam.z[:] = [0., .01, .01]
        beam.state[:] = 1
        beam.E[:] = 1000.
        beam.Es[:] = 1.
        rays, _ = oe.reflect(beam)
        np.testing.assert_allclose(rays.Es, rays.Es[0], rtol=0, atol=1e-15)
        np.testing.assert_allclose(rays.Ep, 0., atol=1e-15)
        np.testing.assert_allclose(rays.Jpp, 0., atol=1e-16)

    def test_geometry_defaults(self):
        g = rm.Grating(substrate='Au')
        self.assertEqual(g.geom, 'reflected')
        self.assertTrue(np.isinf(g.substThickness))
        g.geom = 'transmitted'
        self.assertEqual(g.substThickness, 0.)
        self.assertEqual(rm.ZonePlate().geom, 'transmitted')
        self.assertTrue(np.isinf(rm.ZonePlate(substrate='Si', geom='reflected').substThickness))
        with self.assertRaises(ValueError):
            g.geom = 'forward'
        with self.assertRaises(ValueError):
            g.substThickness = np.inf
        with self.assertRaises(ValueError):
            rm.Grating(substrate='Au', substThickness=-1.)

    @unittest.skipUnless(mcl.isOpenCL, 'PyOpenCL is unavailable')
    def test_device(self):
        for precision in ('float32', 'float64'):
            device = mcl.XRT_CL('materials.cl', targetOpenCL='auto',
                                precisionOpenCL=precision)
            if not getattr(device, 'cl_program', ()):
                self.skipTest('No compatible OpenCL device')
            tol = 2e-4 if precision == 'float32' else 1e-9
            for geom in ('reflected', 'transmitted'):
                kw = dict(geom=geom, substThickness=100., truncation=3)
                for grating, profile in [
                        (rm.ZonePlate('Au', 120., 'Si', **kw), {}),
                        (rm.MultilayerGrating('Si', [('Au', 10.), ('C', 20.)],
                                              repeats=5, **kw), self.relief),
                        (rm.Grating(substrate='Au', coating='Cr', cThickness=20.,
                                    **kw), self.relief),
                        (rm.Grating(substrate='Au', coating='Cr', cThickness=20.,
                                    integrationTolerance=1e-7, **kw), self.facets)]:
                    scan = dict(self.scan, order=[-1, 1, 0], perRay=True)
                    expected = grating.get_amplitude(**scan, **profile)
                    actual = grating.get_amplitude(**scan, **profile, ucl=device)
                    atol = max(tol, 5e-6) if 'blaze' in profile else tol
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


if __name__ == '__main__':
    unittest.main()

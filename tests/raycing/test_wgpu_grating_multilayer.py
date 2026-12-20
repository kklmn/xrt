"""Multilayer grating scattering in WebGPU FP32."""
import unittest
from unittest.mock import patch

import numpy as np

from xrt.backends.raycing import materials as rm, myopencl, mywgpu
from xrt.backends.raycing.materials import grating_multilayer
from xrt.backends.raycing.physconsts import CHBAR


def etched(geom):
    si, cr, c = [rm.Material(symbol, rho=rho, table='Henke')
                 for symbol, rho in [('Si', 2.33), ('Cr', 7.19), ('C', 2.2)]]
    return rm.MultilayerGrating(
        si, [(cr, 47.25), (c, 57.75)], preset='etched', repeats=50,
        geom=geom, substThickness=100. if geom == 'transmitted' else None)


def scans():
    args = dict(E=3000., rho=1200., aspect=.26, order=[-1, 0, 1])
    yield 'peak', dict(args, beamInDotNormal=np.sin(np.deg2rad(np.linspace(1.1, 1.3, 101))))
    yield 'grazing', dict(args, beamInDotNormal=np.geomspace(1e-6, .06, 31))
    offsets = np.geomspace(1e-13, 1e-4, 20)
    for order in (1, 7):
        shift = order*2*np.pi*CHBAR*1e-7*args['rho']/args['E']
        normal = np.sqrt(shift*(2-shift))
        yield 'cutoff', dict(args, order=[-1, 0, order],
                             beamInDotNormal=normal+np.r_[-offsets[::-1], 0., offsets])


class WebGPUMultilayerGratingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.gpu = mywgpu.XRT_WGPU(batch_size=37)
        except (ImportError, RuntimeError) as exc:
            raise unittest.SkipTest(str(exc))

    def compare(self, plate, args, *, gpu=None, expected=None, tol=1.5e-4):
        if expected is None:
            expected = np.asarray(plate.get_amplitude(**args))
        with patch.object(grating_multilayer, '_numpy', side_effect=AssertionError):
            actual = np.asarray(plate.get_amplitude(**args, ucl=gpu or self.gpu))
        np.testing.assert_allclose(actual, expected, atol=tol, rtol=0)
        np.testing.assert_allclose(abs(actual)**2, abs(expected)**2, atol=tol, rtol=0)
        strong = abs(expected) > .01
        phase = np.angle(actual[strong]*expected[strong].conj())
        np.testing.assert_allclose(phase, 0., atol=1e-3, rtol=0)
        return actual

    def test_peak_cutoffs_and_grazing_floor(self):
        for geom in ('reflected', 'transmitted'):
            plate = etched(geom)
            for label, args in scans():
                with self.subTest(geom=geom, scan=label, order=args['order'][-1]):
                    field = self.compare(plate, args)
                    if label == 'cutoff':
                        np.testing.assert_array_equal(field[:, -1, :20], 0.)
                        self.assertTrue(np.all(abs(field[:, -1, 21:]) > 0))

    def test_presets_and_workspace(self):
        stack = [('Cr', 52.5), ('C', 52.5)]
        args = dict(E=[2950., 3000., 3020.], rho=[1200., -1210., 1190.],
                    beamInDotNormal=np.sin(np.deg2rad([.85, 1.44, 2.])),
                    depth=7.5e-6, aspect=.26, order=[-1, 0, 1])
        gpu = mywgpu.XRT_WGPU(device=self.gpu.device, workgroup_size=17, batch_size=2)
        small = {'max-compute-workgroup-storage-size': 16384}
        for geom in ('reflected', 'transmitted'):
            for preset in ('coated', 'checkerboard', 'etched', 'custom'):
                custom = preset == 'custom'
                plate = rm.MultilayerGrating(
                    'Si', stack, preset=preset, geom=geom, substThickness=100.,
                    groove=[(None, 15.), ('C', 55.)] if custom else None,
                    repeats=(9, 12) if custom else 50)
                with self.subTest(geom=geom, preset=preset):
                    self.compare(plate, args)
                    with patch.dict(gpu.device.limits, small):
                        self.compare(plate, args, gpu=gpu)
                        if custom:
                            # A larger basis moves even the slab into storage.
                            plate.truncation = 10
                            scan = dict(args, perRay=True, polarization=('p',))
                            fields = self.compare(plate, scan, gpu=gpu)
                            np.testing.assert_array_equal(fields[0], fields[1])

    def test_expanded_stack_and_calculator(self):
        pair = [('Cr', 17.), ('C', 25.)]
        for geom in ('reflected', 'transmitted'):
            kw = dict(substrate='Si', geom=geom, substThickness=120., truncation=3)
            plate = rm.MultilayerGrating(ridge=pair, repeats=13, **kw)
            explicit = rm.MultilayerGrating(ridge=pair*13, **kw)
            args = dict(E=3000., beamInDotNormal=.024, rho=[1200., -1200., 1200., 800.],
                        order=[1, -1, 1, 0], perRay=True, aspect=.42, depth=18e-6,
                        polarization=('s',))
            expected = np.asarray(explicit.get_amplitude(**args))
            self.compare(plate, dict(args, calculator=True), expected=expected, tol=3e-5)

    def test_lossless_guided_resonance(self):
        # Only the central harmonic propagates. Track both beams even
        # when requesting reflection, so that missing power is detectable.
        top = rm.Material('C', refractiveIndex=1.9)
        bottom = rm.Material('Si', refractiveIndex=2.)
        base = rm.Material('Si', refractiveIndex=1.)
        density = 520./(2*np.pi*CHBAR*1e-7)*np.linspace(1.001, 1.6, 1201)
        args = dict(E=520., beamInDotNormal=1., rho=density, order=0, aspect=.5)
        power = 0.
        for geom in ('reflected', 'transmitted'):
            plate = rm.MultilayerGrating(base, [(bottom, 2.5), (top, 2.5)], repeats=3,
                                          geom=geom, substThickness=0., preset='etched')
            expected = plate.get_amplitude(**args)
            with patch.object(grating_multilayer, '_numpy',
                              wraps=grating_multilayer._numpy) as cpu:
                actual = np.asarray(plate.get_amplitude(**args, ucl=self.gpu))
            retries = sum(len(call.args[0]) for call in cpu.call_args_list)
            self.assertLess(retries, len(density)//10)
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)
            power += abs(actual)**2
        np.testing.assert_allclose(power, 1., atol=5.1e-5, rtol=0)

    @unittest.skipUnless(myopencl.isOpenCL, 'PyOpenCL is unavailable')
    def test_opencl_fp32(self):
        cl = myopencl.XRT_CL('materials.cl', targetOpenCL='auto', precisionOpenCL='float32')
        if not cl.cl_ctx:
            self.skipTest('No OpenCL device')
        self.assertIs(cl.cl_precisionF, np.float32)
        for geom in ('reflected', 'transmitted'):
            plate = etched(geom)
            for label, args in scans():
                with self.subTest(geom=geom, scan=label):
                    ref = np.asarray(plate.get_amplitude(**args))
                    wg = self.compare(plate, args, expected=ref)
                    op = self.compare(plate, args, gpu=cl, expected=ref)
                    np.testing.assert_allclose(wg, op, atol=2e-4, rtol=0)

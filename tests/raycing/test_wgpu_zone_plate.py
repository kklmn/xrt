"""WebGPU zone-plate propagation and comparison with both reference paths."""
import unittest
from unittest.mock import patch

import numpy as np

from xrt.backends.raycing import materials as rm, myopencl, mywgpu
from xrt.backends.raycing.materials import compounds, zone_plate
from xrt.backends.raycing.physconsts import CHBAR


def cutoff_scan(order):
    offsets = np.geomspace(1e-13, 1e-3, 25)
    threshold = 520./(2*np.pi*CHBAR*1e-7*order)
    rho = threshold*(1+np.r_[-offsets[::-1], 0., offsets])
    return dict(E=520., rho=rho, order=[0, 1, -1, order])


def supported(geom):
    return rm.ZonePlate('Ni', 1000., compounds.SiliconNitride(), 1000., geom=geom)


def resonance(geom):
    # At normal incidence k*t*n = pi near 1127 eV. The high-reflectance
    # support also exercises the direct match on the smallest paired basis.
    coating = rm.Material('Si', refractiveIndex=.95)
    support = rm.Material('Si', refractiveIndex=.1)
    plate = rm.ZonePlate(coating, 100., support, 55., aspect=.65,
                         truncation=1, geom=geom)
    return plate, dict(E=np.linspace(1020., 1230., 211), rho=8000., order=[-1, 0, 1])


class WebGPUZonePlateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.gpu = mywgpu.XRT_WGPU(batch_size=29)
        except (ImportError, RuntimeError) as exc:
            raise unittest.SkipTest(str(exc))

    def compare(self, plate, scan, *, gpu=None, atol=5e-5, intensity_tol=5e-5):
        expected = np.asarray(plate.get_amplitude(**scan))
        # Individual numerical retries must not hide a broken shader.
        with patch.object(zone_plate, '_numpy', side_effect=AssertionError):
            actual = np.asarray(plate.get_amplitude(**scan, ucl=gpu or self.gpu))
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)
        np.testing.assert_allclose(abs(actual)**2, abs(expected)**2,
                                   atol=intensity_tol, rtol=0)
        strong = abs(expected) > .01
        phase = np.angle(actual[strong]*expected[strong].conj())
        np.testing.assert_allclose(phase, 0., atol=2e-4, rtol=0)
        return actual

    def test_rayleigh_cutoffs(self):
        for geom in ('reflected', 'transmitted'):
            for order in (1, 7):
                with self.subTest(geom=geom, order=order):
                    field = self.compare(supported(geom), cutoff_scan(order),
                                         atol=8e-5, intensity_tol=1e-4)
                    self.assertTrue(np.all(abs(field[:, -1, :25]) > 0))
                    np.testing.assert_array_equal(field[:, -1, 26:], 0.)
                    np.testing.assert_array_equal(field[:, 1], field[:, 2])

    def test_support_resonance_and_carrier(self):
        for geom in ('reflected', 'transmitted'):
            self.compare(*resonance(geom), atol=4e-6, intensity_tol=4e-6)
            # Tens of thousands of radians of vacuum phase, weak reflection.
            plate = rm.ZonePlate('Au', 30000., 'Si', 1000., geom=geom)
            scan = dict(E=12000., rho=np.linspace(100., 22000., 31), order=[-1, 0, 1])
            self.compare(plate, scan, atol=2e-6 if geom == 'transmitted' else 1e-9)

    def test_lossless_guided_resonance(self):
        # A synthetic high-index pattern has a narrow resonance near
        # lambda/period = 1.251. Only order zero carries outgoing power.
        index = rm.Material('Si', refractiveIndex=2.)
        ratio = np.linspace(1.001, 1.6, 1201)[400:601]
        scan = dict(E=520., rho=520./(2*np.pi*CHBAR*1e-7)*ratio, order=0)
        power = 0.
        for geom in ('reflected', 'transmitted'):
            plate = rm.ZonePlate(index, 15., geom=geom)
            expected = plate.get_amplitude(**scan)
            with patch.object(zone_plate, '_numpy', wraps=zone_plate._numpy) as cpu:
                actual = np.asarray(plate.get_amplitude(**scan, ucl=self.gpu))
            # The number crossing the power threshold varies by adapter.
            retried = sum(len(call.args[0]) for call in cpu.call_args_list)
            self.assertLess(retried, len(ratio)//2)
            np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=0)
            power += abs(actual)**2
        np.testing.assert_allclose(power, 1., atol=5.1e-5, rtol=0)

    def test_tilted_and_paired_rays(self):
        tangent = np.array([-.03, -.025, -.035, -.04, 0.])
        scan = dict(E=520., beamInDotNormal=np.sqrt(1-tangent**2), beamInDotG=tangent,
                    rho=[12400., 22000., 58000., 70000., 75000.], order=[-1, 0, 1])
        for geom in ('reflected', 'transmitted'):
            plate = supported(geom)
            self.compare(plate, scan)
            self.compare(plate, dict(scan, rho=[12400., 10100., -6500., 4300., 2800.]),
                         atol=2e-6)

    def test_workspace_and_order_selection(self):
        gpu = mywgpu.XRT_WGPU(device=self.gpu.device, workgroup_size=17, batch_size=2)
        plate = rm.ZonePlate('Au', 800., 'Si', 1000., truncation=25, aspect=.37)
        scan = dict(E=1000., rho=[0., 4000., -12000.], order=[1, 0, -1], perRay=True)
        for solver in ('4+4+4', '8+4+4', '16+4+4'):
            plate.reducedSolver = solver
            self.compare(plate, scan, gpu=gpu, atol=2e-6)
        with patch.dict(gpu.device.limits, {'max-compute-workgroup-storage-size': 16384}):
            self.compare(plate, scan, gpu=gpu, atol=2e-6)
        # A full signed slab also needs storage scratch on a 32 KiB device.
        plate = rm.ZonePlate('Au', 1500., 'Si', 1000., truncation=18, reducedSolver=None)
        s, p = self.compare(plate, dict(scan, E=8000., polarization=('p',)), atol=2e-6)
        np.testing.assert_array_equal(s, p)
        plate = rm.ZonePlate('Ni', 500., 'Si', geom='reflected')
        s, p = self.compare(plate, dict(scan, polarization=('s',)), gpu=gpu)
        np.testing.assert_array_equal(s, p)

    def test_retry_only_flagged_rays(self):
        plate = supported('transmitted')
        scan = dict(E=520., rho=[3000., 6000., 7000.], order=[-1, 0, 1])
        expected = plate.get_amplitude(**scan)
        run = self.gpu.run_zone_plate

        def flag(*params):
            fields, failed = run(*params)
            failed[1] = True
            fields[1] = 0.
            return fields, failed

        with patch.object(self.gpu, 'run_zone_plate', side_effect=flag), \
                patch.object(zone_plate, '_numpy', wraps=zone_plate._numpy) as cpu:
            actual = plate.get_amplitude(**scan, ucl=self.gpu)
        cpu.assert_called_once()
        self.assertEqual(len(cpu.call_args.args[0]), 1)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6)

    @unittest.skipUnless(myopencl.isOpenCL, 'PyOpenCL is unavailable')
    def test_opencl_fp32(self):
        cl = myopencl.XRT_CL('materials.cl', targetOpenCL='auto', precisionOpenCL='float32')
        if not cl.cl_ctx:
            self.skipTest('No OpenCL device')
        self.assertIs(cl.cl_precisionF, np.float32)
        for geom in ('reflected', 'transmitted'):
            for plate, scan in [resonance(geom), (supported(geom), cutoff_scan(1)),
                                (supported(geom), cutoff_scan(7))]:
                wg = self.compare(plate, scan, atol=8e-5, intensity_tol=1e-4)
                op = self.compare(plate, scan, gpu=cl, atol=8e-5, intensity_tol=1e-4)
                np.testing.assert_allclose(wg, op, rtol=0, atol=1e-4)

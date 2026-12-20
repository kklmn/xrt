"""Zone plate reflection and transmission, with independent slab references."""
import unittest
from unittest.mock import Mock

import numpy as np
from scipy.linalg import expm

from xrt.backends import raycing
from xrt.backends.raycing import materials as rm, myopencl as mcl, oes as roe
from xrt.backends.raycing.materials import compounds
from xrt.backends.raycing.physconsts import CH, CHBAR
from xrt.backends.raycing.sources import Beam


def reference(plate, energy, normal, rho, tm):
    """Independent transfer matrix for a small, well-conditioned test slab."""
    n = plate.truncation
    modes = np.arange(-n, n+1)
    k = energy/CHBAR
    shift = modes*rho*1e-7*CH/energy
    x = np.diag(np.sqrt(1-normal**2)+shift)
    eye = np.eye(len(modes))
    zero = np.zeros_like(eye)
    beta = np.sqrt(eye-x@x+0j)
    mask = plate.aspect*np.sinc(plate.aspect*(modes[:, None]-modes))

    def layer(medium, thickness, land):
        eps = np.conj(medium.get_refractive_index(energy))**2
        dielectric = eye + (eps-1)*land
        if tm:
            u = np.linalg.inv(eye+(1/eps-1)*land)
            h = eye - x @ np.linalg.inv(dielectric) @ x
        else:
            u, h = eye, dielectric-x@x
        return expm(1j*k*thickness*np.block([[zero, u], [h, zero]]))

    transfer = layer(plate.coating, plate.cThickness, mask)
    if plate.substrate is not None:
        transfer = layer(plate.substrate, plate.substThickness, eye) @ transfer
    down = transfer @ np.vstack((eye, beta))[:, n]
    up = transfer @ np.vstack((eye, -beta))
    exit_bc = np.hstack((-beta, eye))
    reflected = np.linalg.solve(exit_bc @ up, -exit_bc @ down)
    transmitted = (down+up @ reflected)[:len(modes)]
    phase = np.exp(-1j*k*normal*(plate.cThickness+plate.substThickness))
    return transmitted*phase*np.sqrt(np.diag(beta).real/normal)


class ZonePlateTests(unittest.TestCase):
    def test_fp32_dispatch(self):
        """A remote worker gets the carrier and the grazing floor per ray."""
        remote = Mock(cl_program=[], useZMQ=True, cl_precisionF=np.float32,
                      cl_precisionC=np.complex64)
        remote.run_parallel.return_value = [np.zeros((3, 2, 1), dtype=np.complex64)]
        coating = rm.Material('Si', refractiveIndex=np.sqrt(.99))
        plate = rm.ZonePlate(coating, 1000., reducedSolver=None)
        # The outer mode shifts by 0.4 or 0.6 at normal incidence. Only
        # the first ray stays within the FP32 bound of 1/4.
        energy = 1000.
        rho = np.array([.4, .6, .1])*energy/(plate.truncation*CH*1e-7)
        plate.get_amplitude(energy, [1., 1., .001], rho=rho, order=0, ucl=remote)
        kernel, scalars, inputs = remote.run_parallel.call_args.args[:3]
        self.assertEqual(kernel, 'get_amplitude_zone_plate')
        rays = inputs[0]
        np.testing.assert_array_equal(rays[:, 7] > 0, [True, False, False])
        np.testing.assert_allclose(rays[:, 4], [1., 1., .05], rtol=1e-7)
        phase = energy*plate.cThickness/CHBAR
        np.testing.assert_allclose(rays[0, 5:7], [np.cos(phase), np.sin(phase)], atol=1e-7)
        # Keep the typed Taylor limit compatible with older workers.
        self.assertIsInstance(scalars[5], np.float32)
        self.assertEqual(scalars[5], 1.)

    @unittest.skipUnless(mcl.isOpenCL, 'PyOpenCL is unavailable')
    def test_fp32_interfaces_and_cutoff(self):
        device = mcl.XRT_CL('materials.cl', targetOpenCL='auto', precisionOpenCL='float32')
        if not getattr(device, 'cl_program', ()):
            self.skipTest('No compatible OpenCL device')
        for geom in ('reflected', 'transmitted'):
            # Mix forward and scattering rays in the full basis. The last
            # ray also exercises the paired TM spectrum beyond cutoff.
            plate = rm.ZonePlate('Ni', 1000., compounds.SiliconNitride(), 1000., geom=geom)
            tangent = np.array([-.03, -.025, -.035, -.04, 0.])
            scan = dict(E=520., beamInDotNormal=np.sqrt(1-tangent**2), beamInDotG=tangent,
                        rho=[12400., 22000., 58000., 70000., 75000.], order=[-1, 0, 1])
            expected = np.array(plate.get_amplitude(**scan))
            actual = np.array(plate.get_amplitude(**scan, ucl=device))
            np.testing.assert_allclose(actual[..., :2], expected[..., :2], rtol=0,
                                       atol=2e-7 if geom == 'reflected' else 2e-6)
            np.testing.assert_allclose(actual[..., 2:], expected[..., 2:], rtol=0, atol=5e-5)

            # A strongly reflecting support makes four sweeps insufficient.
            # The direct fallback must recover the field for the smallest
            # paired basis, where the vector workspace has the least room.
            coating = rm.Material('Si', refractiveIndex=.95)
            support = rm.Material('Si', refractiveIndex=.1)
            plate = rm.ZonePlate(coating, 100., support, 55., aspect=.65,
                                 truncation=1, geom=geom)
            scan = dict(E=[520., 580., 620.], rho=8000., order=[-1, 0, 1])
            np.testing.assert_allclose(plate.get_amplitude(**scan, ucl=device),
                                       plate.get_amplitude(**scan), rtol=0, atol=4e-6)

    def test_diverging_beam(self):
        # Representative radial components and local periods for the Ni
        # zone plate behind the capillary on the QCT beamline.
        tangent = np.array([-.030, -.025, -.016, -.010, -.008])
        scan = dict(E=520., beamInDotNormal=-np.sqrt(1-tangent**2),
                    rho=[12400., 10100., 6500., 4300., 2800.], order=[-1, 0, 1])
        for geom in ('transmitted', 'reflected'):
            plate = rm.ZonePlate('Ni', 1000., compounds.SiliconNitride(), 1000., geom=geom)
            actual = np.array(plate.get_amplitude(**scan, beamInDotG=tangent))
            reverse = np.array(plate.get_amplitude(**scan, beamInDotG=-tangent))
            # Reversing incidence interchanges the two distinct orders.
            np.testing.assert_allclose(actual, reverse[:, ::-1], atol=1e-12, rtol=0)
            self.assertGreater(abs(actual[:, 0]-actual[:, 2]).max(), 1e-4)
            selected = np.array([1, 0, -1, 1, -1])
            per_ray = plate.get_amplitude(**dict(scan, order=selected),
                                          beamInDotG=tangent, perRay=True)
            np.testing.assert_allclose(per_ray, actual[:, selected+1, np.arange(5)], atol=1e-12)
            plate.reducedSolver = None
            full = np.array(plate.get_amplitude(**scan, beamInDotG=tangent))
            error = abs(actual-full).max()
            self.assertGreater(error, 1e-9)
            self.assertLess(error, 1.5e-4 if geom == 'transmitted' else 2e-5)

    def test_divergent_and_full_rays_in_one_call(self):
        plate = rm.ZonePlate('Ni', 1000.)
        # First ray uses exact pairs, second a signed projection. High tilt,
        # a wide propagation phase range and a cutoff need the full basis.
        tangent = np.array([0., -.015, .55, -.04, -.05])
        scan = dict(E=520., beamInDotNormal=np.sqrt(1-tangent**2), beamInDotG=tangent,
                    rho=[6000., -6000., 5000., 20000., 65000.], order=1)
        auto = np.array(plate.get_amplitude(**scan))
        plate.reducedSolver = None
        full = np.array(plate.get_amplitude(**scan))
        np.testing.assert_allclose(auto[:, [0, 2, 3, 4]], full[:, [0, 2, 3, 4]],
                                   rtol=0, atol=1e-10)
        self.assertGreater(abs(auto[:, 1]-full[:, 1]).max(), 1e-10)
        np.testing.assert_allclose(auto[:, 1], full[:, 1], rtol=0, atol=1e-4)

    def test_paired_reference(self):
        # Include an oblique ray, signed densities, an evanescent tail and
        # all signed orders so an incorrect cosine normalization is visible.
        scan = dict(E=[1000., 800., 1300., 700.], beamInDotNormal=[1., 1., .92, 1.],
                    rho=[0., -15000., 9000., 110000.], order=np.arange(-7, 8))
        for geom, support in [('transmitted', {}), ('transmitted', dict(
                substrate='Si', substThickness=400.)), ('reflected', dict(
                    substrate='Si')), ('reflected', dict(substrate='Si', substThickness=400.))]:
            with self.subTest(geom=geom, support=support):
                plate = rm.ZonePlate('Au', 450., geom=geom, aspect=.37, **support)
                self.assertEqual(plate.reducedSolver, 'auto')
                paired = plate.get_amplitude(**scan)
                plate.reducedSolver = None
                full = plate.get_amplitude(**scan)
                np.testing.assert_allclose(paired, full, rtol=0, atol=3e-11)

    def test_perturbative_tail(self):
        scan = dict(E=1000., rho=[0., -3500., 6000., 9000., 16000.], order=[-1, 0, 1])
        for geom in ('transmitted', 'reflected'):
            def fields(solver):
                plate = rm.ZonePlate('Au', 2000., 'Si', 1000., aspect=.37,
                                     geom=geom, truncation=25, reducedSolver=solver)
                return np.asarray(plate.get_amplitude(**scan))
            full = fields(None)
            auto = fields('auto')
            np.testing.assert_allclose(auto, fields('8+4+4'), rtol=0, atol=1e-13)
            np.testing.assert_allclose(auto[:, 0], auto[:, 2], rtol=0, atol=1e-13)
            for solver, tolerance in [('4+4+4', 1e-3), ('8+4+4', 3e-4), ('16+4+4', 2e-5)]:
                with self.subTest(geom=geom, solver=solver):
                    delta = np.max(abs(fields(solver)-full))
                    self.assertGreater(delta, 1e-12)
                    self.assertLess(delta, tolerance if geom == 'transmitted' else 4e-6)

    def test_auto_basis_per_ray(self):
        # The first two rays use different correction sizes. Keep all pairs
        # for large phase and at cutoff, and all signed waves for tilt.
        scan = dict(E=[8000., 15000., 4000., 800., 8000.],
                    beamInDotNormal=[1., 1., 1., 1., .97],
                    rho=[3500., -3000., 3400., 32000., 5000.],
                    order=[1, -1, 0, -2, 1], perRay=True)
        plate = rm.ZonePlate('Au', 30000., truncation=25)
        actual = np.array(plate.get_amplitude(**scan))
        for i, solver in enumerate(('16+4+4', '8+4+4', None, None, None)):
            args = {key: values[i] for key, values in scan.items() if key != 'perRay'}
            plate.reducedSolver = solver
            np.testing.assert_allclose(actual[:, i], plate.get_amplitude(**args),
                                       atol=1e-9, rtol=0)
        with self.assertRaises(ValueError):
            rm.ZonePlate(reducedSolver='4+4')
        with self.assertRaises(ValueError):
            rm.ZonePlate(reducedSolver='4+4+4').get_amplitude(8000., rho=5000., order=-4)

    def test_transfer_matrix(self):
        for support in ({}, dict(substrate='Si', substThickness=85.)):
            plate = rm.ZonePlate('Au', 130., aspect=0.37, truncation=3, **support)
            for energy, normal, density in [(8000., 1., 20000.),
                                            (1000., 0.87, 60000.)]:
                with self.subTest(support=support, energy=energy):
                    actual = plate.get_amplitude(energy, normal, rho=density,
                                                 order=np.arange(-3, 4))
                    for tm, field in enumerate(actual):
                        expected = reference(plate, energy, normal, density, tm)
                        np.testing.assert_allclose(field, expected, rtol=0, atol=3e-10)

    def test_uniform_limits(self):
        plate = rm.ZonePlate('Au', 0., truncation=2)
        vacuum = plate.get_amplitudes(1000., rho=0, order=[-1, 0, 1])
        np.testing.assert_array_equal(vacuum, [[0, 1, 0]]*2)
        support = rm.ZonePlate('Au', 0., substrate='Si', substThickness=200.,
                               truncation=2)
        for tm, field in enumerate(support.get_amplitude(
                1000., 0.8, rho=10000., order=np.arange(-2, 3))):
            np.testing.assert_allclose(field, reference(support, 1000., 0.8, 10000., tm),
                                       rtol=0, atol=1e-11)

    def test_selection_and_cutoff(self):
        plate = rm.ZonePlate('Ni', 700., truncation=4)
        rho = np.array([-16000., 12000., -16000.])
        orders = np.array([1, 0, -1])
        all_orders = plate.get_amplitude(1300., 0.98, rho=rho, order=orders)
        for pol, arr in zip(('s', 'p'), all_orders):
            single = plate.get_amplitude(1300., 0.98, rho=rho, order=orders,
                                         perRay=True, calculator=True, polarization=(pol,))
            np.testing.assert_allclose(single, [arr.diagonal()]*2, atol=2e-12)
        cutoff = plate.get_amplitude(500., rho=300000., order=[-2, 2])
        np.testing.assert_array_equal(cutoff, np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            plate.get_amplitude(500., rho=20000., order=5)
        with self.assertRaises(ValueError):
            rm.ZonePlate('Au', substrate='Si')
        with self.assertRaises(ValueError):
            rm.ZonePlate('Au', cThickness=-1.)

    def test_full_aperture_and_phase(self):
        plate = rm.ZonePlate('Au', 2000., 'Si', 1000.)
        beam = Beam(nrays=5, withAmplitudes=True)
        beam.x[:] = [0., 0.01, 0., 0.025, 0.2]
        beam.z[:] = [0., 0., 0.01, 0., 0.]
        beam.E[:] = 1000.
        beam.Es[:] = 1.
        beam.state[:] = 1
        f = 2.
        for cls, kwargs in [(roe.NormalFZP, dict(f=f)),
                            (roe.GeneralFZP, dict(f1='inf', f2=(0., 0., f),
                                                  phaseShift=np.pi))]:
            oe = cls(bl=raycing.BeamLine(), center=[0., 1., 0.], pitch=np.pi/2,
                     material=plate, E=1000., N=500, order=1, **kwargs)
            oe.reset()
            result, _ = oe.reflect(beam)
            good = result.state == 1
            np.testing.assert_array_equal(good, [True, True, True, True, False])
            for pos, direction in [(result.x, result.a), (result.z, result.c)]:
                np.testing.assert_allclose((pos+f*direction/result.b)[good], 0, atol=1e-14)
            # A horizontal input is radial at (r,0) and azimuthal at (0,r).
            r = np.hypot(beam.x[good], beam.z[good])
            distance = np.hypot(r, f)
            wavelength = CH/1000.*1e-7
            s, p = plate.get_amplitude(1000., rho=r/(distance*wavelength))
            expected = np.where(beam.x[good] != 0, p, s)
            np.testing.assert_allclose(result.Jss[good], abs(expected)**2, atol=2e-12)
            phase = (1.-(distance-f))/wavelength+plate.aspect/2
            np.testing.assert_allclose(result.Es[good], expected*np.exp(2j*np.pi*phase),
                                       rtol=0, atol=3e-9)

    def test_legacy_mask(self):
        oe = roe.NormalFZP(bl=raycing.BeamLine(), material=rm.Material(
            'Au', rho=19.3, kind='FZP'), N=10)
        r = (oe.rn[:-1]+oe.rn[1:])/2
        state, _ = oe.rays_good_gn(r, 0*r, 0*r)
        np.testing.assert_array_equal(state == 1, np.arange(len(r)) % 2 == 1)

    def test_two_finite_foci(self):
        plate = rm.ZonePlate('Au', 1500.)
        oe = roe.GeneralFZP(bl=raycing.BeamLine(), pitch=np.pi/2, material=plate,
                            f1=(0., 0., 5.), f2=(0., 0., -2.), E=1000., N=1000)
        x = np.array([0.005, 0.01, 0.02])
        z = np.zeros_like(x)
        state, g = oe.rays_good_gn(x, z, z)
        np.testing.assert_array_equal(state, 1)
        # Incident tangent plus lambda*g must point at the second focus.
        np.testing.assert_allclose(x/np.hypot(x, 5.) + oe.lambdaE*g[0],
                                   -x/np.hypot(x, 2.))
        _, single = oe.rays_good_gn(x[-1:], z[-1:], z[-1:])
        np.testing.assert_allclose(single[0], g[0][-1:])

    @unittest.skipUnless(mcl.isOpenCL, 'PyOpenCL is unavailable')
    def test_device(self):
        for precision, tol in [('float32', 1e-4), ('float64', 1e-9)]:
            device = mcl.XRT_CL('materials.cl', targetOpenCL='auto',
                                precisionOpenCL=precision)
            if not getattr(device, 'cl_program', ()):
                self.skipTest('No compatible OpenCL device')
            for support in ({}, dict(substrate='Si', substThickness=1000.)):
                for e, t, tol32 in [(12000., 30000., 2e-6), (500., 400., tol)]:
                    plate = rm.ZonePlate('Au', t, **support)
                    kwargs = dict(rho=np.linspace(100., 22000., 31), order=[-1, 0, 1])
                    expected = plate.get_amplitude(e, **kwargs)
                    actual = plate.get_amplitude(e, ucl=device, **kwargs)
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=min(tol, tol32))
            # Keep a full, large reference for the global workspace fallback.
            plate = rm.ZonePlate('Au', 1500., 'Si', 1000., truncation=18, reducedSolver=None)
            kwargs = dict(rho=[10000., 11000., 12000.], order=[0, 1, -2],
                          polarization=('p',), perRay=True)
            expected = plate.get_amplitude(8000., **kwargs)
            actual = plate.get_amplitude(8000., ucl=device, **kwargs)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=min(tol, 2e-6))
            for geom in ('reflected', 'transmitted'):
                plate = rm.ZonePlate('Ni', 1000., compounds.SiliconNitride(), 1000., geom=geom)
                tangent = np.array([-.03, -.018, 0., .012, .024])
                args = dict(E=520., beamInDotNormal=np.sqrt(1-tangent**2),
                            beamInDotG=tangent, rho=[12400., 7200., 6000., 4500., -10000.],
                            order=[-1, 0, 1])
                np.testing.assert_allclose(plate.get_amplitude(**args, ucl=device),
                                           plate.get_amplitude(**args), rtol=0, atol=tol)
                plate = rm.ZonePlate('Au', 800., 'Si', 1000., truncation=25,
                                     geom=geom, aspect=.37)
                for pols in [('s',), ('p',), ('s', 'p')]:
                    args = dict(E=1000., rho=[0., 4000., -12000.],
                                order=[1, 0, -1], perRay=True, polarization=pols)
                    np.testing.assert_allclose(plate.get_amplitude(ucl=device, **args),
                                               plate.get_amplitude(**args), rtol=0, atol=tol)


if __name__ == '__main__':
    unittest.main()

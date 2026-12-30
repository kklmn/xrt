# -*- coding: utf-8 -*-
import unittest

import numpy as np

from xrt.backends import raycing
from xrt.backends.raycing import materials, oes, sources


class OverRayTest(unittest.TestCase):
    def test_plate_after_withdrawn_plate(self):
        bl = raycing.BeamLine()
        diamond = materials.Material('C', rho=3.5, kind='plate')
        withdrawn = oes.Plate(
            bl, center=[0., 13550., 12.], pitch=np.pi/2, t=0.7,
            material=diamond, limPhysX=[-5., 5.], limPhysY=[-5., 5.],
            overEdge='all')
        inserted = oes.Plate(
            bl, center=[0., 13600., 0.], pitch=np.pi/2, t=0.05,
            material=diamond, limPhysX=[-5., 5.], limPhysY=[-5., 5.],
            overEdge='all')
        beam = sources.Beam(5, forceState=1)
        beam.E[:] = 8000.
        beam.c[:] = np.linspace(-2e-4, 2e-4, 5)
        beam.b[:] = np.sqrt(1. - beam.c**2)
        direct, _, _ = inserted.double_refract(beam)

        for needLocal in (True, False):
            with self.subTest(needLocal=needLocal):
                bypass, _, _ = withdrawn.double_refract(
                    beam, needLocal=needLocal)
                np.testing.assert_array_equal(bypass.state, 3)
                self.assertEqual(withdrawn.footprint, [])
                for field in ('x', 'y', 'z', 'a', 'b', 'c', 'path', 'Jss'):
                    np.testing.assert_array_equal(
                        getattr(bypass, field), getattr(beam, field))
                transmitted, _, _ = inserted.double_refract(
                    bypass, needLocal=needLocal)
                np.testing.assert_array_equal(transmitted.state, 1)
                np.testing.assert_allclose(transmitted.Jss, direct.Jss)
                np.testing.assert_allclose(transmitted.path, direct.path)

    def test_over_rays_at_mirror_front_face(self):
        mirror = oes.OE(
            raycing.BeamLine(), center=[0., 1000., 0.], pitch=0.01,
            limPhysX=[-5., 5.], limPhysY=[-50., 50.])
        beam = sources.Beam(3, forceState=3)
        # Hit the front face, reflect at the center, or clear the mirror.
        beam.z[:] = [-1., 0., 1.]
        reflected, local = mirror.reflect(beam)
        expected = [mirror.lostNum, 1, 3]
        np.testing.assert_array_equal(reflected.state, expected)
        np.testing.assert_array_equal(local.state, expected)

    def test_selected_edges_use_the_same_frame_on_both_faces(self):
        plate = oes.Plate(
            raycing.BeamLine(), center=[0., 100., 0.], pitch=np.pi/2, t=1.,
            limPhysX=[-2., 5.], limPhysY=[-4., 3.], overEdge='xMax yMin')
        beam = sources.Beam(4, forceState=1)
        beam.x[:] = [-3., 6., 0., 0.]
        beam.z[:] = [0., 0., -5., 4.]
        output, _, _ = plate.double_refract(beam)
        np.testing.assert_array_equal(
            output.state, [plate.lostNum, 3, 3, plate.lostNum])

    def test_all_edges_on_nonrectangular_plates(self):
        beam = sources.Beam(2, forceState=1)
        beam.z[:] = [-6., 6.]
        for shape in ('round', [[-5, -5], [5, -5], [0, 5]]):
            with self.subTest(shape=shape):
                plate = oes.Plate(
                    raycing.BeamLine(), center=[0., 100., 0.], pitch=np.pi/2,
                    t=1., shape=shape, limPhysX=[-5., 5.], limPhysY=[-5., 5.],
                    overEdge='all')
                output, _, _ = plate.double_refract(beam)
                np.testing.assert_array_equal(output.state, 3)


class PlateAlarmTest(unittest.TestCase):
    def setUp(self):
        self.bl = raycing.BeamLine()
        self.plate = oes.Plate(
            self.bl, 'Filter1', center=[0., 100., 0.], pitch=np.pi/2, t=1.,
            material=materials.Material('C', rho=3.52, kind='plate'),
            limPhysX=[-5., 5.], limPhysY=[-5., 5.], alarmLevel=0.)
        self.beam = sources.Beam(5, forceState=1)
        self.beam.E[:] = 9000.
        # Two upstream losses, including one from a previous pass.
        self.beam.state[:2] = [-1001, self.plate.lostNum]
        self.beam.Jss[:] = [100., 100., 1., 3., 5.]
        self.beam.Jpp[2] = 1.

    def test_upstream_losses_keep_their_state_and_raise_no_alarm(self):
        for needLocal in (True, False):
            with self.subTest(needLocal=needLocal):
                output, _, _ = self.plate.double_refract(
                    self.beam, needLocal=needLocal)
                np.testing.assert_array_equal(
                    output.state, [-1001, self.plate.lostNum, 1, 1, 1])
                self.assertEqual(self.bl.alarms, [])

    def test_plate_counts_clipped_ray_once_using_incident_flux(self):
        self.beam.x[2] = 6.
        output, _, _ = self.plate.double_refract(self.beam)
        self.assertEqual(output.state[2], self.plate.lostNum)
        self.assertEqual(len(self.bl.alarms), 1)
        self.assertIn('33.33% of rays or 20.00% of flux', self.bl.alarms[0])

    def test_no_rays_reach_second_surface(self):
        self.beam.x[:] = 6.
        output, _, _ = self.plate.double_refract(self.beam, needLocal=False)
        lost = self.plate.lostNum
        np.testing.assert_array_equal(
            output.state, [-1001, lost, lost, lost, lost])
        self.assertEqual(len(self.bl.alarms), 1)
        self.assertIn('100.00% of rays or 100.00% of flux', self.bl.alarms[0])

    def test_withdrawn_plate_raises_no_alarm(self):
        self.beam.x[:] = 6.
        self.plate.overEdge = 'all'
        output, _, _ = self.plate.double_refract(self.beam)
        np.testing.assert_array_equal(
            output.state, [-1001, self.plate.lostNum, 3, 3, 3])
        self.assertEqual(self.bl.alarms, [])

    def test_single_face_hits_are_lost_and_double_miss_is_over(self):
        # Cross the upper edge in opposite directions between the faces.
        self.beam.c[2:4] = [-0.01, 0.01]
        self.beam.b[:] = np.sqrt(1. - self.beam.c**2)
        self.beam.z[2:] = [6.005, 3.995, 6.]
        self.plate.overEdge = 'all'
        lost = self.plate.lostNum
        for needLocal in (True, False):
            with self.subTest(needLocal=needLocal):
                self.bl.alarms.clear()
                output, _, local2 = self.plate.double_refract(
                    self.beam, needLocal=needLocal)
                np.testing.assert_array_equal(
                    output.state, [-1001, lost, lost, lost, 3])
                if needLocal:
                    np.testing.assert_array_equal(
                        local2.state, [0, 0, lost, lost, 3])
                self.assertEqual(len(self.bl.alarms), 1)
                self.assertIn('66.67% of rays or 50.00% of flux',
                              self.bl.alarms[0])

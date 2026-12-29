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
            material=diamond, limPhysX=[-5., 5.], limPhysY=[-5., 5.])
        inserted = oes.Plate(
            bl, center=[0., 13600., 0.], pitch=np.pi/2, t=0.05,
            material=diamond, limPhysX=[-5., 5.], limPhysY=[-5., 5.])
        beam = sources.Beam(5, forceState=1)
        beam.E[:] = 8000.
        beam.c[:] = np.linspace(-2e-4, 2e-4, 5)
        beam.b[:] = np.sqrt(1. - beam.c**2)
        direct, _, _ = inserted.double_refract(beam)

        for needLocal in (True, False):
            with self.subTest(needLocal=needLocal):
                bypass, _, _ = withdrawn.double_refract(
                    beam, needLocal=needLocal, lostAsOver=True)
                np.testing.assert_array_equal(bypass.state, 3)
                transmitted, _, _ = inserted.double_refract(
                    bypass, needLocal=needLocal, lostAsOver=True)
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

"""Check the limits of rendered aperture blades without a GL context."""
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from xrt.backends.raycing import BeamLine
from xrt.backends.raycing.apertures import RectangularAperture


class GlowApertureTest(unittest.TestCase):
    def test_mask_outer_edges(self):
        # Qt's help module copies resources into the user profile at import.
        with TemporaryDirectory() as home, patch.dict(
                os.environ, HOME=home, USERPROFILE=home):
            try:
                from xrt.gui.xrtGlow.ogl.objects import OEMesh3D
            except ImportError as exc:
                self.skipTest(str(exc))

        aperture = RectangularAperture(
            BeamLine(), blades=dict(left=-5, right=5, bottom=-5, top=5),
            outerLimits=dict(left=-17, right=14, bottom=-9, top=8),
            renderOptions=dict(apertureBladeWidth=3))
        mesh = OEMesh3D(aperture, None)
        self.assertEqual(mesh.get_limits('left'), ([-17, -5], [-5, 5]))
        self.assertEqual(mesh.get_limits('right'), ([5, 14], [-5, 5]))
        self.assertEqual(mesh.get_limits('bottom'), ([-17, 14], [-9, -5]))
        self.assertEqual(mesh.get_limits('top'), ([-17, 14], [5, 8]))

        # Unbounded edges and separate blades use the visual blade width.
        aperture.outerLimits = dict(left=-17, top=float('inf'))
        self.assertEqual(mesh.get_limits('top'), ([-17, 8], [5, 8]))
        mesh.apertureStyle = 'blades'
        self.assertEqual(mesh.get_limits('left'), ([-8, -5], [-5, 5]))

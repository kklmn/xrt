"""Exercise the Qt Glow shadow pass without opening a window."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from xrt.backends.raycing import BeamLine
from xrt.backends.raycing._flow_utils import (
    limited_source_rays, run_process_from_file)


class GlowShadowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
            raise unittest.SkipTest('Qt Glow requires a display with OpenGL')
        try:
            from xrt.gui.commons import gl, qt
        except ImportError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        if not gl.isOpenGL:
            raise unittest.SkipTest('PyOpenGL unavailable')
        cls.app = qt.QApplication.instance() or qt.QApplication([])
        fmt = qt.QSurfaceFormat()
        fmt.setVersion(4, 1)
        fmt.setProfile(qt.QSurfaceFormat.CoreProfile)
        fmt.setDepthBufferSize(24)
        fmt.setStencilBufferSize(8)
        context = qt.QOpenGLContext()
        context.setFormat(fmt)
        if not context.create() or context.format().version() < (4, 1):
            raise unittest.SkipTest('OpenGL 4.1 unavailable')
        cls.fmt = fmt

    def test_tripod_shadows(self):
        from xrt.gui.xrtGlow import xrtGlow

        example = (Path(__file__).resolve().parents[2] / 'examples' /
                   'withRaycing' / '21_Kinematics' / '07_round_tripod.xml')
        bl = BeamLine()
        bl.load_from_xml(str(example))
        with limited_source_rays(bl, 100):
            outDict = run_process_from_file(bl)  # read by prepare_flow
        bl.prepare_flow()
        viewer = xrtGlow(bl.export_to_glow())
        self.addCleanup(viewer.close)
        widget = viewer.customGlWidget
        widget.setFormat(self.fmt)
        widget.beamline.stagesDict.update(bl.stagesDict)
        widget.beamline.stagenamesToUUIDs.update(bl.stagenamesToUUIDs)
        viewer.updateStagesModel()
        viewer.loadScene(str(example.with_suffix('.scene_properties.json')))
        widget.resize(640, 480)
        toggle = viewer.sceneControls['showShadows']
        self.assertTrue(toggle.isChecked())
        shadows = widget.shadows
        widget.grabFramebuffer()  # initialize the Qt framebuffer
        on = widget.grabFramebuffer()
        self.assertFalse(on.isNull())
        self.assertTrue(shadows.fbo)
        toggle.click()
        self.assertNotEqual(on, widget.grabFramebuffer())
        self.assertFalse(shadows.fbo)
        with tempfile.TemporaryDirectory() as directory:
            scene = os.path.join(directory, 'scene.json')
            self.assertTrue(viewer.saveScene(scene))
            toggle.click()
            self.assertEqual(on, widget.grabFramebuffer())
            with patch.object(shadows, '_render', wraps=shadows._render) as draw:
                widget.rotations[0] += 10.
                widget.updateQuats()
                widget.grabFramebuffer()
                draw.assert_not_called()
                bl.stagesDict[bl.stagenamesToUUIDs['Upstream__X']].position += 1.
                widget.grabFramebuffer()
                draw.assert_called_once()
            viewer.loadScene(scene)
            self.assertFalse(toggle.isChecked())
            self.assertFalse(widget.showShadows)

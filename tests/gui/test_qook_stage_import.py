"""Check stage refreshes during Qook import and subsequent edits."""
from ast import literal_eval
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import DEFAULT, patch


class QookStageImportTest(unittest.TestCase):
    def test_import_refreshes_each_stage_once_and_edits_update_children(self):
        # Qook copies help files into the user profile on first import.
        home = TemporaryDirectory()
        self.addCleanup(home.cleanup)
        profile = patch.dict(os.environ, HOME=home.name, USERPROFILE=home.name)
        profile.start()
        self.addCleanup(profile.stop)
        try:
            from xrt.gui.commons import ext, qt
            from xrt.gui.xrtQook import XrtQook
        except ImportError as exc:
            self.skipTest(str(exc))

        self.app = qt.QApplication.instance() or qt.QApplication(
            ['qook-test', '-platform', 'offscreen'])
        example = (Path(__file__).resolve().parents[2] / 'examples' /
                   'withRaycing' / '21_Kinematics' / 'dcm_stages.xml')

        # Keep the real stage tree, without starting Glow or the help server.
        with patch.multiple(ext, isSphinx=False, LocalWebServer=DEFAULT), \
                patch.multiple(XrtQook, check_pypi_version=DEFAULT,
                               blRunGlow=DEFAULT,
                               showWelcomeScreen=DEFAULT, showDoc=DEFAULT,
                               showTutorial=DEFAULT):
            qook = XrtQook()
            qook.isGlowAutoUpdate = False
            self.addCleanup(qook.close)
            with patch.object(qook, 'updateBeamlineModel',
                              wraps=qook.updateBeamlineModel) as refresh:
                qook.importLayout(filename=str(example))

            stages = qook.beamLine.stagesDict
            self.assertGreater(len(stages), 1)
            refreshed = [call.args[0][0] for call in refresh.call_args_list]
            self.assertCountEqual([sid for sid in refreshed if sid in stages],
                                  list(stages))

            disk, = qook.stagesModel.findItems(
                'Bragg_disk', qt.Qt.MatchRecursive)

            def disk_height():
                props = qook.treeToDict(disk)['properties']
                return literal_eval(props['center'])[2]

            initial = disk_height()
            base = qook.beamLine.stagenamesToUUIDs['Base_height']
            qook.updateBeamlineStages(base, {'position': 5.0})
            self.assertAlmostEqual(disk_height(), initial + 5.0)

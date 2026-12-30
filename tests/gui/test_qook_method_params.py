"""Check optics and propagation parameters in imported Qook layouts."""
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import DEFAULT, patch

from xrt.backends import raycing
from xrt.backends.raycing import oes, sources


class QookMethodParamsTest(unittest.TestCase):
    def test_plate_defaults_saved_values_and_hidden_parameters(self):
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
        bl = raycing.BeamLine()
        source = sources.GeometricSource(bl, 'Source')
        first = oes.Plate(bl, 'Foil1')
        second = oes.Plate(bl, 'Foil2', overEdge='all')
        bl.flowU[source.uuid] = {'shine': {}}
        bl.flowU[first.uuid] = {
            'double_refract': {'beam': source.uuid, 'needLocal': False}}
        bl.flowU[second.uuid] = {'double_refract': {'beam': first.uuid}}

        with patch.multiple(ext, isSphinx=False, LocalWebServer=DEFAULT), \
                patch.multiple(XrtQook, check_pypi_version=DEFAULT,
                               blRunGlow=DEFAULT, showWelcomeScreen=DEFAULT,
                               showDoc=DEFAULT, showTutorial=DEFAULT):
            qook = XrtQook()
            self.addCleanup(qook.close)
            qook.isGlowAutoUpdate = False
            qook.importLayout(layoutJSON=bl.export_to_json())

            flow = qook.beamLine.flowU
            self.assertIs(flow[source.uuid]['shine']['withAmplitudes'], False)
            self.assertEqual(flow[first.uuid]['double_refract'],
                             {'beam': source.uuid})
            self.assertEqual(flow[second.uuid]['double_refract'],
                             {'beam': first.uuid})

            firstRow, secondRow = qook.beamLineModel.findItems(
                'overEdge', qt.Qt.MatchRecursive)
            self.assertEqual(firstRow.parent().text(), 'properties')
            self.assertEqual(
                secondRow.parent().child(secondRow.row(), 1).text(), 'all')
            index = firstRow.parent().child(firstRow.row(), 1).index()
            self.assertEqual(index.data(), '')
            delegate = qook.tree.itemDelegateForColumn(1)
            editor = delegate.createEditor(qook.tree, None, index)

            def select_edges(dialog):
                edges = dialog.findChild(qt.QListWidget)
                for row in range(edges.count()):
                    if edges.item(row).text() in ('xMin', 'yMax'):
                        edges.item(row).setCheckState(qt.Qt.Checked)
                dialog.accept()

            with patch.object(qt.QDialog, 'exec', select_edges):
                editor.click()
            self.assertEqual(index.data(), 'xMin yMax')
            foil = qook.beamLine.oesDict[first.uuid][0]
            self.assertEqual(foil.overEdge, 'xMin yMax')
            qook.generateCode()
            code = qook.codeEdit.toPlainText()
            self.assertIn("overEdge='all'", code)
            self.assertIn("overEdge='xMin yMax'", code)

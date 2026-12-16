"""Headless checks for the grating calculator."""

from configparser import ConfigParser
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
try:
    from xrt.gui.commons import qt
except ImportError:
    qt = None
else:
    from xrt.gui import xrtGrating as gui
    from xrt.gui.commons import config


@unittest.skipIf(qt is None, 'Requires the Qt GUI dependencies')
class TestGratingCalculator(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = qt.QApplication.instance() or qt.QApplication([])

    def setUp(self):
        self.window = gui.PlotWidget()
        self.addCleanup(self.window.close)
        self.root = self.window.selected_plot()
        self.root.values['Scan points'].setText('41')

    def wait(self):
        deadline = monotonic() + 20
        while self.window.running:
            self.app.processEvents()
            self.assertLess(monotonic(), deadline, 'Calculator timed out')
            sleep(0.005)
        for root in self.window.roots():
            self.assertEqual(root.error, '')

    def widget(self, name, root=None):
        item = (root or self.root).values[name]
        return self.window.tree_view.indexWidget(item.index())

    def test_peg_material_choices(self):
        materials = ['Al', 'Au', 'C', 'Cr', 'Ir', 'MgF2', 'Mo', 'Ni',
                     'Ni2O3', 'NiO', 'Pt', 'Rh', 'Si', 'SiO2']
        for field, expected in [('Substrate', materials),
                                ('Coating', ['None', *materials])]:
            menu = self.widget(field)
            self.assertEqual([menu.itemText(i) for i in range(menu.count())],
                             expected)

        for substrate, coating in [('SiO2', 'NiO'), ('MgF2', 'Ni2O3')]:
            self.widget('Substrate').setCurrentText(substrate)
            self.widget('Coating').setCurrentText(coating)
            self.wait()
            material = self.root.scan.material()
            self.assertEqual(material.substrate.name, substrate)
            self.assertEqual(material.coating.name, coating)

    def test_progress_and_export(self):
        w = self.window
        self.root.values['Orders'].setText('0, -1')
        progress = []
        w.statusUpdate.connect(lambda status: progress.append(status[1]))
        self.assertFalse(w.export_button.isEnabled())
        self.wait()
        self.assertTrue(any(0 < percent < 100 for percent in progress))
        self.assertEqual(w.progressBar.value(), 100)
        scan = self.root.scan
        self.assertGreater(scan.elapsed, 0)
        self.assertEqual(w.progressBar.text(), f'Ready in {scan.elapsed:.3f} s')
        material = gui.rm.Grating(substrate=gui.elemental.Au(), reducedSolver='auto')
        x = np.linspace(100., 1000., 41)
        s, p = material.get_amplitude(
            x, np.sin(np.deg2rad(2)), rho=800., order=(0, -1),
            depth=85e-6, aspect=0.6)
        np.testing.assert_allclose(scan.data['s'], s)
        np.testing.assert_allclose(scan.data['p'], p)
        self.widget('Curves').buttons[2].click()
        self.widget('Curves').buttons[1].click()
        self.assertIs(scan, self.root.scan)
        self.assertTrue(w.ax2.get_visible())
        w.tree_view.setCurrentIndex(self.root.values['Orders'].index())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'export.txt'
            with patch.object(qt.QFileDialog, 'getSaveFileName',
                              return_value=(str(path), '')), \
                    patch.object(config, 'configPaths', ConfigParser()), \
                    patch.object(config, 'write_configs'):
                w.export_button.click()
            self.assertIn('Geometry = Laminar', path.read_text(encoding='utf-8'))
            phase = np.angle(s * p.conj())
            expected = np.column_stack(
                (x, abs(s[0])**2, phase[0], abs(s[1])**2, phase[1]))
            np.testing.assert_allclose(np.loadtxt(path, encoding='utf-8'), expected)

    def test_clone_color_and_independent_edit(self):
        w = self.window
        self.wait()
        original = self.root.scan
        original_status = w.progressBar.text()
        w.clone_button.click()
        clone = w.selected_plot()
        self.assertEqual(w.progressBar.text(), original_status)
        self.assertIsNot(clone, self.root)
        self.assertNotEqual(self.root.values['Curve Color'].text(),
                            clone.values['Curve Color'].text())
        self.widget('Curve Color', clone).setCurrentText('red')
        clone.setText('Comparison')
        self.assertFalse(w.running)
        line = w.plot_lines[clone.number][0]
        self.assertEqual(line.get_color(), 'tab:red')
        self.assertIn('Comparison', line.get_label())
        self.widget('Geometry', clone).setCurrentText('Blazed')
        self.assertNotIn('Ready', w.progressBar.text())
        self.wait()
        self.assertEqual(w.progressBar.text(), f'Ready in {clone.scan.elapsed:.3f} s')
        self.assertIs(self.root.scan, original)
        self.assertEqual(clone.scan.geometry, dict(
            blaze=np.deg2rad(1.5), antiblaze=np.deg2rad(6.)))
        w.delete_button.click()
        self.assertEqual(w.model.rowCount(), 1)
        self.assertEqual(len(w.axes.lines), 2)

    def test_replacement_invalid_input_and_solver_controls(self):
        w = self.window
        old = self.root.scan
        self.root.values['Scan range'].setText('invalid')
        self.assertTrue(old.cancelled.is_set())
        self.assertFalse(w.export_button.isEnabled())
        self.assertIsNone(self.root.scan)
        self.root.values['Scan range'].setText('320, 420')
        self.widget('Basis').setCurrentText('4+4')
        self.wait()
        self.assertEqual(self.root.scan.polarization, ('s',))
        self.assertFalse(self.widget('Curves').buttons[1].isEnabled())
        self.root.values['Scan points'].setText('3')
        self.root.values['Fourier truncation'].setText('3')
        self.widget('Solver').setCurrentText('RK45')
        w.axis.setCurrentText(gui.ANGLE)
        self.wait()
        scan = self.root.scan
        self.assertEqual(scan.polarization, ('s', 'p'))
        self.assertIsNone(scan.material().reducedSolver)
        self.assertEqual(scan.material().truncation, 3)
        np.testing.assert_allclose(scan.normal, np.sin(np.deg2rad(scan.x)))
        w.axis.setCurrentText(gui.ENERGY)
        self.assertEqual(self.root.values['Scan range'].text(), '320, 420')
        w.delete_selected()
        self.app.processEvents()
        self.assertFalse(w.running)
        self.assertFalse(w.plot_lines)

    def test_remote_context_uses_selected_precision(self):
        worker = gui.ScanWorker()
        values = {'Backend': 'OpenCL FP64', 'OpenCL target': 'worker:15559'}
        with patch.object(gui.mcl, 'XRT_CL') as create:
            create.return_value.useZMQ = True
            self.assertIs(worker.context(values), worker.context(values))
            create.assert_called_once_with(
                'materials.cl', targetOpenCL='worker:15559',
                precisionOpenCL='float64')


if __name__ == '__main__':
    unittest.main()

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

    def test_wgpu_only_for_reduced_gratings(self):
        from xrt.backends.raycing import mywgpu
        backend = self.widget('Backend')
        if backend.findText(gui.WGPU) < 0:
            backend.addItem(gui.WGPU)
        self.wait()
        with patch.object(mywgpu, 'XRT_WGPU') as build:
            solve = build.return_value.run_grating_reduced
            solve.return_value = (np.zeros((41, 2, 1), complex), np.zeros(41, bool))
            backend.setCurrentText(gui.WGPU)
            self.wait()
            solve.assert_called_once()
            self.assertNotIn('OpenCL target', self.root.scan.values)
            blazed = build.return_value.run_grating_blazed
            blazed.return_value = (*solve.return_value, np.zeros((41, 2), int))
            self.widget('Geometry').setCurrentText('Blazed')
            self.wait()
            blazed.assert_called_once()
            self.assertEqual(backend.currentText(), gui.WGPU)
            self.widget('Solver').setCurrentText('RK45')
            self.assertEqual(backend.currentText(), 'NumPy')
            self.assertFalse(backend.model().item(backend.findText(gui.WGPU)).isEnabled())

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

    def test_fixed_cff_matches_grating_and_round_trips(self):
        from xrt.backends.raycing import oes as roe
        from xrt.backends.raycing.physconsts import CH

        energy = np.array([100., 500., 1000.])
        for cff, order in ((2.25, -1), (0.7, 1), (1.01, -2)):
            with self.subTest(cff=cff, order=order):
                angle = gui.fixed_cff(gui.ENERGY, energy, 800., cff, order)
                oe = roe.LaminarGrating(rho=800., targetE=(energy[0], order, cff))
                self.assertAlmostEqual(angle[0], 90-oe.diffractionAngle-oe.includedAngle)
                a = np.deg2rad(angle)
                cos_exit = np.cos(a) + order*CH*800e-7/energy
                np.testing.assert_allclose(np.sqrt(1-cos_exit**2)/np.sin(a), cff,
                                           atol=1e-11, rtol=0)
                recovered = gui.fixed_cff(gui.ANGLE, angle, 800., cff, order)
                np.testing.assert_allclose(recovered, energy, rtol=1e-12)

        with self.assertRaisesRegex(ValueError, 'No forward'):
            gui.fixed_cff(gui.ENERGY, np.array([1., 100.]), 800., 2.25, -1)
        with self.assertRaisesRegex(ValueError, 'at most'):
            gui.fixed_cff(gui.ANGLE, np.array([2., 30.]), 800., 2.25, -1)

    def test_fixed_cff_multi_order_scan_and_export(self):
        w = self.window
        self.root.values['Orders'].setText('0, -1, -2')
        self.widget('Scan mode').setCurrentText(gui.FIXED_CFF)
        self.wait()
        scan = self.root.scan
        self.assertNotIn(gui.ANGLE, scan.values)
        self.assertNotIn(gui.ENERGY, scan.values)
        self.assertIn('°', self.root.scan_summary.text())
        # All plotted orders share the incidence set by the reference order.
        self.assertEqual(scan.normal.shape, (41,))
        self.assertTrue(np.all(np.diff(scan.normal) < 0))
        expected = scan.material().get_amplitude(
            scan.x, scan.normal, rho=800., order=[0, -1, -2], **scan.geometry)
        for pol, field in zip(('s', 'p'), expected):
            np.testing.assert_allclose(scan.data[pol], field, atol=1e-12)
        w.axis.setCurrentText(gui.ANGLE)
        self.wait()
        by_angle = self.root.scan
        self.assertEqual(w.axes.get_xlabel(), gui.ANGLE)
        self.assertIn('eV', self.root.scan_summary.text())
        np.testing.assert_allclose(by_angle.energy[[0, -1]], [1000., 100.])
        np.testing.assert_allclose(by_angle.x, np.linspace(*scan.other[[-1, 0]], 41))
        with patch.object(w, 'save_curve') as save:
            w.export_curve()
        _, _, columns, header = save.call_args.args
        self.assertIn('Cff order = -1', header)
        self.assertIn(gui.ANGLE + '\t' + gui.ENERGY + '\t', header)
        np.testing.assert_array_equal(columns[0], by_angle.x)
        np.testing.assert_array_equal(columns[1], by_angle.energy)
        w.axis.setCurrentText(gui.ENERGY)
        self.wait()
        self.assertEqual(self.root.values['Scan range'].text(), '100, 1000')

    def test_mixed_scan_modes_and_invalid_cff(self):
        w = self.window
        self.root.values['Scan points'].setText('7')
        self.root.values['Scan range'].setText('320, 420')
        self.wait()
        w.clone_button.click()
        clone = w.selected_plot()
        self.widget('Scan mode', clone).setCurrentText(gui.FIXED_CFF)
        clone.values['Cff order'].setText('0')
        self.assertIn('order', clone.error)
        clone.values['Cff order'].setText('1')
        self.assertIn('negative', clone.error)
        clone.values['Cff'].setText('1')
        self.assertIn('different from 1', clone.error)
        clone.values['Cff'].setText('0.65')
        self.wait()
        w.axis.setCurrentText(gui.ANGLE)
        self.wait()
        self.assertEqual(self.root.scan.values['Scan mode'], 'Fixed energy')
        self.assertEqual(self.root.scan.values['Scan range'], '0.1, 5')
        self.assertEqual(clone.scan.values['Scan mode'], gui.FIXED_CFF)
        np.testing.assert_allclose(clone.scan.energy[[0, -1]], [420., 320.])
        clone.values['Scan range'].setText('0, 5')
        self.assertIn('grazing angle', clone.error)
        self.assertIsNone(clone.scan)
        self.assertTrue(self.root.scan.done.all())
        clone.values['Scan range'].setText('2, 3')
        self.wait()
        w.clone_button.click()
        copy = w.selected_plot()
        self.assertIs(copy.scan, clone.scan)
        self.assertEqual(self.widget('Scan mode', copy).currentText(), gui.FIXED_CFF)
        self.assertEqual(copy.scan_summary.text(), clone.scan_summary.text())

    def test_multilayer_presets_and_custom_clone(self):
        self.root.values['Scan points'].setText('5')
        self.widget('Geometry').setCurrentText('Multilayer')
        self.widget('Stack preset').setCurrentText('Checkerboard')
        self.wait()
        original = self.root.scan
        self.assertNotIn('Depth (nm)', original.values)
        self.assertNotIn('Solver', original.values)
        self.assertNotIn('Groove stack (nm)', original.values)
        self.assertEqual(original.material().truncation, 7)
        self.assertEqual(original.material().preset, 'checkerboard')
        self.window.clone_button.click()
        clone = self.window.selected_plot()
        self.widget('Stack preset', clone).setCurrentText('Custom')
        clone.values['Ridge stack (nm)'].setText('Cr 4, C 6')
        clone.values['Groove stack (nm)'].setText('vacuum 1, SiO2 9')
        clone.values['Repeats'].setText('5, 3')
        self.wait()
        self.assertIs(self.root.scan, original)
        mg = clone.scan.material()
        self.assertEqual(mg.repeats, (5, 3))
        self.assertEqual(mg.ridge[0][1], 40.)
        self.assertEqual(mg.groove[0], (None, 10.))
        self.assertEqual(mg.groove[1][0].name, 'SiO2')
        self.assertIn('Depth (nm)', clone.scan.values)
        self.assertFalse(np.allclose(original.data['s'], clone.scan.data['s']))

    def test_zone_plate_local_efficiency_and_export(self):
        w = self.window
        self.widget('Scan mode').setCurrentText(gui.FIXED_CFF)
        self.widget('Geometry').setCurrentText('Zone plate')
        self.wait()
        scan = self.root.scan
        self.assertEqual(scan.orders, (1,))
        self.assertEqual(scan.values['Output beam'], 'Transmitted')
        self.assertFalse(scan.fixed_cff)
        np.testing.assert_array_equal(scan.normal, np.ones(41))
        self.assertEqual(scan.material().reducedSolver, 'auto')
        for key in ('Substrate', 'Base (nm)', 'Lines/mm', 'Coating', 'Depth (nm)',
                    'Solver', 'Basis', 'Cff', 'Support (nm)'):
            self.assertNotIn(key, scan.values)
        self.assertIsNone(scan.material().substrate)
        expected = gui.rm.ZonePlate().get_amplitude(scan.x, rho=1/60e-6, order=(1,))
        for pol, field in zip(('s', 'p'), expected):
            np.testing.assert_allclose(scan.data[pol], field, atol=1e-12)

        self.widget('Zone material').setCurrentText('Ni')
        self.widget('Support').setCurrentText('Si')
        for key, value in [('Support (nm)', '75'), ('Zone height (nm)', '180'),
                           ('Local period (nm)', '48'), ('Zone / period', '0.4'),
                           ('Orders', '0, 1, -1')]:
            self.root.values[key].setText(value)
        self.wait()
        scan = self.root.scan
        self.assertEqual(scan.material().truncation, 7)
        plate = gui.rm.ZonePlate('Ni', 1800., 'Si', 750., aspect=.4)
        expected = plate.get_amplitude(scan.x, rho=1/48e-6, order=(0, 1, -1))
        for pol, field in zip(('s', 'p'), expected):
            np.testing.assert_allclose(scan.data[pol], field, atol=1e-12)
        w.clone_button.click()
        clone = w.selected_plot()
        self.assertIs(clone.scan, scan)
        self.widget('Output beam', clone).setCurrentText('Reflected')
        self.widget('Zone solver', clone).setCurrentText('Fourier slab')
        self.wait()
        self.assertIs(self.root.scan, scan)
        self.assertIsNone(clone.scan.material().reducedSolver)
        plate.geom = 'reflected'
        expected = plate.get_amplitude(scan.x, rho=1/48e-6, order=(0, 1, -1))
        with patch.object(w, 'save_curve') as save:
            w.export_curve()
        _, _, columns, header = save.call_args.args
        self.assertIn('Output beam = Reflected', header)
        self.assertIn('Zone solver = Fourier slab', header)
        self.assertIn('Local period (nm) = 48', header)
        self.assertNotIn('Lines/mm', header)
        for i in range(3):
            for j in range(2):
                np.testing.assert_allclose(columns[1+2*i+j], abs(expected[j][i])**2,
                                           atol=1e-12)

    def test_zone_plate_angle_and_grating_settings(self):
        self.root.values['Scan points'].setText('5')
        self.window.axis.setCurrentText(gui.ANGLE)
        self.root.values['Scan range'].setText('1, 3')
        self.widget('Basis').setCurrentText('4+4')
        self.widget('Geometry').setCurrentText('Zone plate')
        self.wait()
        self.assertEqual(self.root.scan.polarization, ('s', 'p'))
        self.assertEqual(self.root.scan.values['Scan range'], '85, 90')
        self.assertEqual(self.root.scan.material().reducedSolver, 'auto')
        self.widget('Zone solver').setCurrentText('Fourier slab')
        self.wait()
        self.assertIsNone(self.root.scan.material().reducedSolver)
        self.root.values['Local period (nm)'].setText('0')
        self.assertIn('period', self.root.error)
        self.root.values['Local period (nm)'].setText('60')
        self.root.values['Scan range'].setText('88, 90')
        self.root.values['Orders'].setText('-1, 1')
        self.widget('Geometry').setCurrentText('Laminar')
        self.wait()
        self.assertEqual(self.root.scan.polarization, ('s',))
        self.assertEqual(self.root.scan.orders, (-1,))
        self.assertEqual(self.root.scan.values['Scan range'], '1, 3')
        self.assertEqual(self.root.scan.material().geom, 'reflected')
        self.widget('Geometry').setCurrentText('Zone plate')
        self.wait()
        self.assertEqual(self.root.scan.orders, (-1, 1))
        self.assertEqual(self.root.scan.values['Scan range'], '88, 90')
        np.testing.assert_allclose(self.root.scan.normal, np.sin(np.deg2rad(
            np.linspace(88, 90, 5))))

    def test_whole_plate_matches_radial_power_integral(self):
        w = self.window
        f = self.root.values
        f['Scan points'].setText('5')
        f['Scan range'].setText('700, 1100')
        f['Fourier truncation'].setText('3')
        self.widget('Geometry').setCurrentText('Zone plate')
        f['Orders'].setText('0, 1, -1')
        f['Outer zone width (nm)'].setText('14')
        f['Zone / period'].setText('0.4')
        f['Zone height (nm)'].setText('230')
        f['Central stop / diameter'].setText('0.3')
        self.widget('Curves').buttons[1].click()  # local s only
        self.widget('Calculation mode').setCurrentText(gui.WHOLE)
        self.wait()
        scan = self.root.scan
        self.assertEqual(scan.polarization, ('s', 'p'))
        self.assertEqual(w.active(self.root), ['η'])
        self.assertEqual(w.axes.get_ylabel(), 'Diffraction efficiency')
        self.assertNotIn('Local period (nm)', scan.values)
        self.assertEqual(len(scan.weights), 32)
        self.assertAlmostEqual(scan.weights.sum(), 1.)

        # Independent Simpson integration on an equispaced grid in r, not r².
        r = np.linspace(.3, 1., 257)
        plate = gui.rm.ZonePlate('Au', 2300., aspect=.4, truncation=3)
        s, p = plate.get_amplitude(scan.x[:, None], 1., rho=r*1e6/28,
                                   order=(0, 1, -1))
        integrand = (abs(s)**2 + abs(p)**2)*r
        expected = ((integrand[..., :-1:2] + 4*integrand[..., 1::2] +
                     integrand[..., 2::2]).sum(axis=-1) *
                    (r[1]-r[0])/(3*(1-.3**2)))
        self.assertEqual(len(w.axes.lines), 3)
        for line, power in zip(w.axes.lines, expected):
            np.testing.assert_allclose(line.get_ydata(), power, rtol=0, atol=1e-9)
        with patch.object(w, 'save_curve') as save:
            w.export_curve()
        _, _, columns, header = save.call_args.args
        self.assertIn('Calculation mode = Whole plate', header)
        self.assertIn('Central stop / diameter = 0.3', header)
        self.assertIn('Radial points = 32', header)
        np.testing.assert_allclose(columns[1:], expected, rtol=0, atol=1e-9)

        w.clone_button.click()
        clone = w.selected_plot()
        self.assertIs(clone.scan, scan)
        self.widget('Calculation mode', clone).setCurrentText('Local')
        self.wait()
        self.assertEqual(w.active(clone), ['s'])
        self.assertIs(self.root.scan, scan)
        self.assertEqual(w.axes.get_ylabel(), 'Diffraction efficiency')
        # With only local curves left, restore the amplitude label.
        self.widget('Curves').buttons[-1].click()
        self.assertEqual(w.axes.get_ylabel(), '|Amplitude|²')
        self.widget('Curves').buttons[-1].click()
        self.assertEqual(w.axes.get_ylabel(), 'Diffraction efficiency')
        w.tree_view.setCurrentIndex(self.root.index())
        w.delete_selected()
        self.assertEqual(w.axes.get_ylabel(), '|Amplitude|²')

    def test_zone_plate_radius_scan_and_stop(self):
        w = self.window
        self.widget('Geometry').setCurrentText('Zone plate')
        self.root.values['Orders'].setText('0, 1')
        self.root.values[gui.ENERGY].setText('900')
        w.axis.setCurrentText(gui.RADIUS)
        self.wait()
        scan = self.root.scan
        r = np.linspace(0., 1., 41)
        np.testing.assert_array_equal(scan.x, r)
        self.assertEqual(w.axes.get_xlabel(), gui.RADIUS)
        self.assertNotIn('Local period (nm)', scan.values)
        self.assertNotIn('Radial points', scan.values)
        s, p = gui.rm.ZonePlate().get_amplitude(900., rho=r/60e-6, order=(0, 1))
        np.testing.assert_allclose(scan.data['s'], s, atol=1e-12)
        np.testing.assert_allclose(scan.data['p'], p, atol=1e-12)
        self.root.values['Central stop / diameter'].setText('0.25')
        self.widget('Calculation mode').setCurrentText(gui.WHOLE)
        self.wait()
        expected = (abs(s)**2 + abs(p)**2)/2
        expected[:, r < .25] = 0.
        np.testing.assert_allclose(self.root.scan.data['η'], expected, atol=1e-12)
        self.assertIn('Ring mean', w.axes.lines[0].get_label())
        self.assertEqual(w.axes.get_ylabel(), 'Diffraction efficiency')
        self.root.values['Scan range'].setText('0, 1.1')
        self.assertIn('radius', self.root.error)
        self.root.values['Scan range'].setText('0.2, 0.9')
        w.axis.setCurrentText(gui.ANGLE)
        self.wait()
        self.assertNotIn('Calculation mode', self.root.scan.values)
        self.assertEqual(w.active(self.root), ['s', 'p'])
        self.assertEqual(w.axes.get_ylabel(), '|Amplitude|²')
        self.assertEqual(w.ax2.get_ylabel(), 'Δφ (rad)')
        w.axis.setCurrentText(gui.RADIUS)
        self.wait()
        self.assertEqual(self.root.scan.values['Scan range'], '0.2, 0.9')
        self.assertTrue(self.root.scan.whole)

    def test_plate_limits_and_mixed_axes(self):
        w = self.window
        self.root.values['Scan points'].setText('3')
        self.widget('Scan mode').setCurrentText(gui.FIXED_CFF)
        self.wait()
        original = self.root.scan
        w.clone_button.click()
        clone = w.selected_plot()
        self.widget('Geometry', clone).setCurrentText('Zone plate')
        self.widget('Calculation mode', clone).setCurrentText(gui.WHOLE)
        for name, invalid in [('Radial points', '0'), ('Outer zone width (nm)', '0'),
                              ('Central stop / diameter', '1')]:
            item = clone.values[name]
            saved = item.text()
            item.setText(invalid)
            self.assertIsNone(clone.scan)
            self.assertTrue(clone.error)
            item.setText(saved)
        clone.values['Radial points'].setText('8')
        self.wait()
        self.assertEqual(clone.scan.weights.size, 8)
        w.axis.setCurrentText(gui.RADIUS)
        self.wait()
        self.assertIsNone(self.root.scan)
        self.assertFalse(w.plot_lines[self.root.number])
        w.add_plot()
        self.wait()
        self.assertTrue(w.selected_plot().zone_plate)
        w.delete_selected()
        w.tree_view.setCurrentIndex(clone.index())
        w.delete_selected()
        self.wait()
        self.assertEqual(w.axis.currentText(), gui.ENERGY)
        self.assertEqual(self.root.scan.values, original.values)
        np.testing.assert_allclose(self.root.scan.data['s'], original.data['s'])

    def test_grating_output_beam_and_base(self):
        fields = self.root.values
        fields['Scan points'].setText('3')
        fields['Scan range'].setText('500, 550')
        fields[gui.ANGLE].setText('80')
        fields['Lines/mm'].setText('20000')
        fields['Orders'].setText('0, -1')
        fields['Fourier truncation'].setText('2')
        fields['Depth (nm)'].setText('15')
        fields['Repeats'].setText('2')
        self.widget('Output beam').setCurrentText('Transmitted')
        self.wait()
        self.assertEqual(self.root.scan.material().substThickness, 0.)
        fields['Base (nm)'].setText('8')
        for profile in ('Laminar', 'Blazed', 'Multilayer'):
            self.widget('Geometry').setCurrentText(profile)
            for beam in ('Transmitted', 'Reflected'):
                with self.subTest(profile=profile, beam=beam):
                    self.widget('Output beam').setCurrentText(beam)
                    self.wait()
                    scan = self.root.scan
                    self.assertNotIn('Basis', scan.values)
                    self.assertEqual('RK45 tolerance' in scan.values, profile == 'Blazed')
                    kw = dict(substrate='Au', geom=beam.lower(),
                              substThickness=80., truncation=2)
                    if profile == 'Multilayer':
                        ref = gui.rm.MultilayerGrating(
                            ridge=[('Cr', 52.5), ('C', 52.5)], repeats=2, **kw)
                    else:
                        ref = gui.rm.Grating(**kw)
                    expected = ref.get_amplitude(
                        scan.x, np.sin(np.deg2rad(80)), rho=20000,
                        order=(0, -1), **scan.geometry)
                    for pol, field in zip(('s', 'p'), expected):
                        np.testing.assert_allclose(scan.data[pol], field, atol=1e-12)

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

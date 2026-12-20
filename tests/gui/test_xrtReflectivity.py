"""Offscreen integration tests for xrtReflectivity."""
import os
from threading import Event, current_thread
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
    from xrt.gui import xrtReflectivity as gui
    from xrt.gui.commons import opticalmaterials as om


@unittest.skipIf(qt is None, 'Requires Qt')
class TestReflectivity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = qt.QApplication.instance() or qt.QApplication([])

    def setUp(self):
        self.w = gui.PlotWidget()
        self.addCleanup(self.w.close)
        self.root = self.w.selected_plot()
        self.root.values['Scan points'].setText('9')

    def choose(self, name, value, root=None):
        widget = self.w.widget(root or self.root, name)
        widget.setCurrentText(value)
        if widget.isEditable():
            widget.lineEdit().editingFinished.emit()

    def wait_for(self, condition):
        deadline = monotonic() + 25
        while not condition():
            self.app.processEvents()
            self.assertLess(monotonic(), deadline)
            sleep(.005)

    def wait(self, root=None):
        self.wait_for(lambda: not self.w.running)
        for item in self.w.roots():
            self.assertFalse(item.error, item.error)
        return (root or self.root).scan

    def test_formula_and_bulk_fresnel(self):
        self.choose('Substrate', 'SiO2')
        scan = self.wait()
        self.assertEqual(float(scan.values['Density (g/cm³)']), 2.2)
        ref = om.compounds.Silica(kind='mirror')
        expected = ref.get_amplitude(scan.x, np.sin(np.radians(2)))
        np.testing.assert_allclose(scan.data['s'][0], expected[0])
        np.testing.assert_allclose(scan.data['p'][0], expected[1])
        self.choose('Substrate', 'Ca(OH)2')
        self.root.values['Density (g/cm³)'].setText('2.3')
        mat = self.wait().material()
        self.assertEqual(mat.rho, 2.3)
        self.assertEqual(dict(zip([e.name for e in mat.elements], mat.quantities)),
                         {'Ca': 1, 'O': 2, 'H': 2})
        self.assertEqual(dict(om.parse_compound('C0.5Si0.5')), {'C': .5, 'Si': .5})
        with self.assertRaises(ValueError):
            om.medium('Ca(OH)2')
        with self.assertRaises(ValueError):
            om.parse_compound('Si)2')

    def test_clone_keeps_scan_and_changes_only_one_beam(self):
        self.root.values['Scan range'].setText('8000, 10000')
        self.root.values[gui.gr.ANGLE].setText('75')
        original = self.wait()
        requests = []
        self.w.request.connect(requests.append)
        self.w.clone_plot()
        clone = self.w.selected_plot()
        self.assertIs(clone.scan, original)
        self.assertFalse(requests)
        self.choose('Output beam', 'Transmitted', clone)
        plate = self.wait(clone)
        self.assertEqual(requests, [plate])
        self.assertIs(original, self.root.scan)
        self.assertEqual(plate.optic, 'Plate')
        np.testing.assert_array_equal(plate.x, original.x)
        np.testing.assert_array_equal(plate.normal, original.normal)
        self.assertEqual(len(self.w.axes.lines), 4)
        mat = om.elemental.Si(kind='plate')
        n = mat.get_refractive_index(plate.x)
        cos2 = np.sqrt(1-(1-plate.normal**2)/n.real**2)
        front = mat.get_amplitude(plate.x, plate.normal)
        back = mat.get_amplitude(plate.x, cos2, fromVacuum=False)
        for i, pol in enumerate(('s', 'p')):
            expected = abs(front[i]*back[i])**2*np.exp(-back[2]*plate.thickness*.1/cos2)
            np.testing.assert_allclose(plate.curve(0, pol), expected)
        self.w.units.setCurrentText('keV')
        self.assertEqual(requests, [plate])
        np.testing.assert_allclose(clone.scan.x, plate.x/1000)
        self.assertIs(self.root.scan.data, original.data)
        with patch.object(self.w, 'save_curve') as save:
            self.w.export_curve()
        app, _, columns, header = save.call_args.args
        self.assertEqual(app, 'xrtReflectivity')
        self.assertIn('Photon energy (keV)', header)
        self.assertIn('Output beam = Transmitted', header)
        self.assertNotIn('m=', header)
        np.testing.assert_allclose(columns[0], plate.x/1000)

    def test_coating_and_stack(self):
        self.choose('Structure', 'Coated')
        self.root.values['Scan range'].setText('700, 1200')
        scan = self.wait()
        ref = gui.rm.Coated(coating=om.elemental.Au(), cThickness=200.,
                            substrate=om.elemental.Si())
        expected = ref.get_amplitude(scan.x, scan.normal)
        np.testing.assert_allclose(scan.data['s'][0], expected[0])
        self.choose('Structure', 'Multilayer')
        self.root.values['Pairs'].setText('4')
        self.root.values['Top thickness (nm)'].setText('3.675')
        self.root.values['Bottom thickness (nm)'].setText('6.825')
        scan = self.wait()
        ref = gui.rm.Multilayer(om.elemental.C(), 36.75, om.elemental.Cr(),
                                68.25, 4, om.elemental.Si())
        expected = ref.get_amplitude(scan.x, scan.normal)
        np.testing.assert_allclose(scan.data['p'][0], expected[1], atol=1e-13)
        self.choose('Output beam', 'Transmitted')
        self.root.values['Thickness (mm)'].setText('0.00002')
        self.root.values[gui.gr.ANGLE].setText('45')
        scan = self.wait()
        ref.geom, ref.substThickness = 'transmitted', 200.
        expected = ref.get_amplitude(scan.x, scan.normal, singlePass=True)
        np.testing.assert_allclose(scan.data['p'][0], expected[1], atol=1e-12)
        self.assertNotIn('Coating', scan.values)

    def test_wgpu_bulk_backend(self):
        backend = self.w.widget(self.root, 'Backend')
        if backend.findText(gui.WGPU) < 0:
            backend.addItem(gui.WGPU)
        self.root.values['Scan range'].setText('8000, 10000')
        self.root.values[gui.gr.ANGLE].setText('75')
        self.wait()
        from xrt.backends.raycing import mywgpu
        with patch.object(mywgpu, 'XRT_WGPU', autospec=True) as build:
            solve = build.return_value.run_fresnel
            solve.return_value = (np.ones(9), np.zeros(9))
            self.choose('Backend', gui.WGPU)
            scan = self.wait()
            self.assertEqual(scan.values['Backend'], gui.WGPU)
            self.assertFalse(solve.call_args.kwargs['transmit'])
            cl = backend.model().item(backend.findText('OpenCL FP32'))
            self.assertFalse(cl.isEnabled())
            self.choose('Output beam', 'Transmitted')
            scan = self.wait()
            self.assertEqual(scan.values['Backend'], gui.WGPU)
            self.assertTrue(solve.call_args.kwargs['transmit'])
            self.assertIn('plate', solve.call_args.kwargs)
            self.choose('Backend', 'NumPy')
            self.choose('Structure', 'Coated')
            self.wait()
            self.assertTrue(cl.isEnabled())

    def test_wgpu_layer_backend(self):
        backend = self.w.widget(self.root, 'Backend')
        if backend.findText(gui.WGPU) < 0:
            backend.addItem(gui.WGPU)
        self.choose('Structure', 'Coated')
        self.wait()
        from xrt.backends.raycing import mywgpu
        with patch.object(mywgpu, 'XRT_WGPU', autospec=True) as build:
            solve = build.return_value.run_multilayer
            solve.return_value = (np.ones(9), np.zeros(9))
            self.choose('Backend', gui.WGPU)
            scan = self.wait()
            self.assertNotIn('OpenCL target', scan.values)
            self.assertEqual(scan.values['Backend'], gui.WGPU)
            self.choose('Structure', 'Multilayer')
            self.choose('Output beam', 'Transmitted')
            self.wait()
            self.assertTrue(solve.call_args.kwargs['single_pass'])
            self.assertIsNotNone(solve.call_args.kwargs['substrate'])
            build.assert_called_once_with()
            multilayer = build.return_value.run_grating_multilayer
            multilayer.return_value = (np.zeros((9, 2, 1), complex), np.zeros(9, bool))
            self.root.values['Fourier truncation'].setText('2')
            self.choose('Optical element', 'Grating')
            self.assertEqual(self.wait().values['Backend'], gui.WGPU)
            self.assertFalse(multilayer.call_args.args[-1])
            self.choose('Output beam', 'Transmitted')
            self.assertEqual(self.wait().values['Backend'], gui.WGPU)
            self.assertTrue(multilayer.call_args.args[-1])
            self.choose('Structure', 'Bulk')
            self.assertEqual(backend.currentText(), 'NumPy')
            self.assertFalse(backend.model().item(backend.findText(gui.WGPU)).isEnabled())
            self.assertEqual(self.wait().values['Backend'], 'NumPy')

    def test_wgpu_zone_plate(self):
        from xrt.backends.raycing import mywgpu
        backend = self.w.widget(self.root, 'Backend')
        if backend.findText(gui.WGPU) < 0:
            backend.addItem(gui.WGPU)
        self.choose('Optical element', 'Zone plate')
        self.wait()
        with patch.object(mywgpu, 'XRT_WGPU', autospec=True) as build:
            build.return_value.cl_precisionF = np.float32
            solve = build.return_value.run_zone_plate
            solve.return_value = (np.zeros((9, 2, 1), complex), np.zeros(9, bool))
            self.choose('Backend', gui.WGPU)
            self.assertEqual(self.wait().values['Backend'], gui.WGPU)
            self.assertFalse(solve.call_args.args[-1])
            self.choose('Output beam', 'Reflected')
            self.assertEqual(self.wait().values['Backend'], gui.WGPU)
            self.assertTrue(solve.call_args.args[-1])

    def test_mirror_and_grating_share_bilayer(self):
        self.choose('Structure', 'Multilayer')
        self.choose('Top layer', 'SiO2')
        self.choose('Bottom layer', 'Ni')
        fields = self.root.values
        params = {'Top ρ (g/cm³)': '2.35', 'Top thickness (nm)': '3.1',
                  'Bottom ρ (g/cm³)': '8.6', 'Bottom thickness (nm)': '7.4',
                  'Pairs': '6', 'Scan range': '2800, 3200', gui.gr.ANGLE: '1.2'}
        for key, value in params.items():
            fields[key].setText(value)
        fields['Interface RMS (nm)'].setText('0.12')
        fields['Fourier truncation'].setText('2')
        fields['Depth (nm)'].setText('7.5')
        mirror = self.wait()
        layers = mirror.material()
        self.choose('Optical element', 'Grating')
        grating = self.wait()
        for key in (*params, 'Top layer', 'Bottom layer'):
            self.assertEqual(grating.values[key], mirror.values[key])
        self.assertNotIn('Ridge stack (nm)', grating.values)
        self.assertNotIn('Interface RMS (nm)', grating.values)
        self.assertIn('SiO2/Ni', self.root.text())
        ref = gui.rm.MultilayerGrating(
            substrate=layers.substrate, repeats=6, truncation=2,
            ridge=[(layers.bLayer, 74.), (layers.tLayer, 31.)])
        expected = ref.get_amplitude(
            grating.energy, grating.normal, rho=grating.rho,
            order=grating.orders, **grating.geometry)
        for pol, field in zip(('s', 'p'), expected):
            np.testing.assert_allclose(grating.data[pol], field, atol=1e-12)
        self.choose('Stack preset', 'Custom')
        fields['Groove stack (nm)'].setText('vacuum 1, Cr 9.5')
        self.assertEqual(self.wait().material().repeats, (6, 6))
        fields['Groove repeats'].setText('3')
        self.assertEqual(self.wait().material().repeats, (6, 3))
        fields['Top thickness (nm)'].setText('4.2')
        self.choose('Optical element', 'Mirror')
        restored = self.wait().material()
        self.assertEqual(restored.tThickness, 42.)
        self.assertEqual(restored.bThickness, 74.)
        self.assertEqual(restored.idThickness, 1.2)
        self.assertEqual(restored.nPairs, 6)

    def test_grating_cff_and_zone_plate(self):
        self.choose('Optical element', 'Grating')
        self.choose('Scan mode', gui.gr.FIXED_CFF)
        original = self.wait()
        self.w.axis.setCurrentText(gui.ANGLE)
        self.w.units.setCurrentText('mrad')
        scan = self.wait()
        np.testing.assert_allclose(scan.normal, np.sin(scan.x*1e-3))
        np.testing.assert_allclose(scan.energy[[0, -1]], original.x[[-1, 0]])
        self.w.axis.setCurrentText(gui.ENERGY)
        self.choose('Optical element', 'Zone plate')
        self.choose('Calculation mode', gui.gr.WHOLE)
        scan = self.wait()
        self.assertTrue(scan.whole)
        self.assertEqual(list(scan.data), ['η'])
        self.assertEqual(scan.material().reducedSolver, 'auto')
        self.w.axis.setCurrentText(gui.RADIUS)
        self.choose('Zone solver', 'Reduced 8+4+4')
        scan = self.wait()
        np.testing.assert_allclose(scan.rho, scan.x/60e-6)
        self.assertEqual(scan.material().reducedSolver, '8+4+4')
        self.choose('Zone solver', 'Fourier slab')
        reference = self.wait()
        self.assertIsNone(reference.material().reducedSolver)
        np.testing.assert_allclose(scan.data['η'], reference.data['η'], atol=1e-11)
        self.choose('Calculation mode', 'Local')
        self.choose('Structure', 'Coated')
        scan = self.wait()
        self.assertEqual(scan.material().substThickness, 1000.)
        self.assertEqual(set(scan.data), {'s', 'p'})

    def test_crystal_rocking_curve_and_offsets(self):
        self.choose('Structure', 'Crystal')
        self.w.axis.setCurrentText(gui.DTHETA)
        scan = self.wait()
        self.assertNotIn('Solver', scan.values)
        crystal = gui.crystals.Si(hkl=(1, 1, 1), geom='Bragg reflected', t=.1)
        theta = crystal.get_Bragg_angle(9000.) + scan.x*1e-6
        s, p = crystal.get_amplitude(9000., -np.sin(theta))
        np.testing.assert_allclose(scan.data['s'][0], s, atol=1e-10)
        np.testing.assert_allclose(scan.data['p'][0], p, atol=1e-10)
        self.choose('Diffraction', 'Laue')
        self.choose('Output beam', 'Transmitted')
        self.w.axis.setCurrentText(gui.DE)
        scan = self.wait()
        self.assertEqual(scan.material().geom, 'Laue transmitted')
        np.testing.assert_allclose(scan.energy, 9000+scan.x)
        self.root.values['Thickness (mm)'].setText('0.01')
        self.root.values['Bending Rm (m)'].setText('10')
        scan = self.wait()
        self.assertTrue(scan.bent)
        self.assertEqual(scan.values['Solver'], 'Reduced')
        self.assertFalse(hasattr(scan, 'params'))
        crystal = gui.crystals.Si(hkl=(1, 1, 1), geom='Laue transmitted', t=.01)
        theta = crystal.get_Bragg_angle(9000.)
        expected = crystal.get_amplitude_pytte_numpy(
            scan.energy, -np.cos(theta), -np.cos(theta), -np.sin(theta),
            Ry=10000., Rx=np.inf, inPlaneRotation=0.)
        for pol, field in zip(('s', 'p'), expected):
            np.testing.assert_allclose(scan.data[pol][0], field, atol=1e-10)
        self.choose('Solver', 'pyTTE')
        numerical = self.wait()
        self.assertTrue(hasattr(numerical, 'params'))
        self.assertTrue(np.all(np.isfinite(numerical.data['s'])))
        self.w.clone_plot()
        clone = self.w.selected_plot()
        self.assertIs(clone.scan, numerical)
        self.assertEqual(self.w.widget(clone, 'Solver').currentText(), 'pyTTE')
        with patch.object(self.w.worker, 'context', return_value=object()), \
                patch.object(gui.crystals.Si, 'get_amplitude_pytte',
                             return_value=expected) as rk:
            self.choose('Backend', 'OpenCL FP32', clone)
            self.assertEqual(self.wait(clone).values['Solver'], 'RK45')
            rk.assert_called_once()
        self.choose('Backend', 'NumPy', clone)
        self.assertEqual(self.wait(clone).values['Solver'], 'pyTTE')
        self.choose('Solver', 'Reduced', clone)
        np.testing.assert_allclose(self.wait(clone).data['p'], scan.data['p'])
        self.assertIs(self.root.scan, numerical)

    def test_bent_crystal_backend_and_transmission(self):
        self.choose('Structure', 'Crystal')
        self.w.axis.setCurrentText(gui.DTHETA)
        for key, value in [('Thickness (mm)', '0.01'), ('Bending Rm (m)', '-2'),
                           ('Bending Rs (m)', '0.25'), ('Rotation (°)', '20'),
                           ('Asymmetry (°)', '3')]:
            self.root.values[key].setText(value)
        cpu = self.wait()
        driver = object()
        result = (np.ones(9, complex), np.zeros(9, complex))
        with patch.object(self.w.worker, 'context', return_value=driver), \
                patch.object(gui.crystals.Si, 'get_amplitude_pytte_opencl',
                             return_value=result) as reduced, \
                patch.object(gui.crystals.Si, 'get_amplitude_pytte',
                             return_value=result) as rk:
            self.choose('Backend', 'OpenCL FP64')
            gpu = self.wait()
            self.assertEqual(gpu.values['Solver'], 'Reduced')
            self.assertNotIn('autoLimits', reduced.call_args.kwargs)
            self.choose('Solver', 'RK45')
            self.assertEqual(self.wait().values['Solver'], 'RK45')
            self.assertFalse(rk.call_args.kwargs['autoLimits'])
            for method in (reduced, rk):
                kwargs = method.call_args.kwargs
                self.assertIs(kwargs['ucl'], driver)
                self.assertEqual(kwargs['Ry'], -2000.)
                self.assertEqual(kwargs['Rx'], 250.)
                self.assertAlmostEqual(kwargs['alphaAsym'], np.radians(3))
                self.assertAlmostEqual(kwargs['inPlaneRotation'], np.radians(20))
            self.choose('Solver', 'Reduced')
            self.wait()
        self.choose('Output beam', 'Transmitted')
        transmission = self.wait()
        self.assertNotIn('Solver', transmission.values)
        self.assertNotIn('Backend', transmission.values)
        self.assertTrue(hasattr(transmission, 'params'))
        with patch.object(self.w.worker, 'context', return_value=driver), \
                patch.object(gui.crystals.Si, 'get_amplitude_pytte_opencl',
                             return_value=result):
            self.choose('Output beam', 'Reflected')
            restored = self.wait()
            self.assertEqual(restored.values['Backend'], 'OpenCL FP64')
            self.assertEqual(restored.values['Solver'], 'Reduced')
        self.choose('Backend', 'NumPy')
        np.testing.assert_allclose(self.wait().data['s'], cpu.data['s'])

    def test_wgpu_reduced_crystal(self):
        backend = self.w.widget(self.root, 'Backend')
        if backend.findText(gui.WGPU) < 0:
            backend.addItem(gui.WGPU)
        self.choose('Structure', 'Crystal')
        self.root.values['Bending Rm (m)'].setText('10')
        self.wait()
        driver = object()
        with patch.object(self.w.worker, 'context', return_value=driver), \
                patch.object(gui.crystals.Si, 'get_amplitude_pytte_wgpu',
                             return_value=(np.ones(9), np.zeros(9))) as reduced:
            self.choose('Backend', gui.WGPU)
            self.assertEqual(self.wait().values['Solver'], 'Reduced')
            self.assertFalse(self.w.widget(self.root, 'Solver').model().item(1).isEnabled())
            self.choose('Diffraction', 'Laue')
            self.choose('Output beam', 'Transmitted')
            scan = self.wait()
            self.assertEqual(scan.values['Backend'], gui.WGPU)
            self.assertIs(reduced.call_args.kwargs['ucl'], driver)
            self.assertEqual(reduced.call_args.kwargs['Ry'], 10000.)
        self.choose('Diffraction', 'Bragg')
        self.assertNotIn('Backend', self.wait().values)
        self.assertEqual(backend.currentText(), 'NumPy')

    def test_startup_compilation_and_reuse(self):
        self.choose('Structure', 'Crystal')
        self.root.values['Bending Rm (m)'].setText('10')
        reference = self.wait()
        programs = {'float32': object(), 'float64': object()}
        release = {p: Event() for p in programs}
        builds = []

        def build(target, precision):
            builds.append((target, precision, current_thread()))
            release[precision].wait(10)
            return programs[precision]

        def waiting():
            return self.root.status.text().startswith('Preparing')

        with patch.dict(gui.gr.mcl.ALL_CL_DEVICES, {'auto': 'auto'}), \
                patch.object(gui.gr, 'materials_context', side_effect=build), \
                patch.object(gui.crystals.Si, 'get_amplitude_pytte_opencl',
                             return_value=(np.ones(9), np.zeros(9))) as solve:
            try:
                self.w.show()
                self.wait_for(lambda: bool(builds))
                self.assertIs(builds[0][2], self.w.worker.compiler_thread)
                self.assertIsNot(builds[0][2], current_thread())
                self.choose('Backend', 'OpenCL FP64')
                self.wait_for(waiting)
                abandoned = self.root.scan
                self.choose('Backend', 'NumPy')
                np.testing.assert_allclose(self.wait().data['s'], reference.data['s'])
                self.assertTrue(abandoned.cancelled.is_set())
                self.choose('Backend', 'OpenCL FP32')
                self.wait_for(waiting)
                release['float32'].set()
                self.wait()
                self.assertIs(solve.call_args.kwargs['ucl'], programs['float32'])
                self.w.hide()
                self.w.show()
                self.choose('Backend', 'OpenCL FP64')
                self.wait_for(waiting)
                release['float64'].set()
                self.wait()
                self.assertIs(solve.call_args.kwargs['ucl'], programs['float64'])
                self.choose('Backend', 'OpenCL FP32')
                self.wait()
                self.assertEqual(solve.call_count, 3)
                self.assertEqual([(t, p) for t, p, _ in builds],
                                 [('auto', 'float32'), ('auto', 'float64')])
            finally:
                for gate in release.values():
                    gate.set()

    def test_failed_build_and_close_during_compilation(self):
        self.choose('Structure', 'Crystal')
        self.root.values['Bending Rm (m)'].setText('10')
        self.wait()
        fp32, fp64 = Event(), Event()

        def build(target, precision):
            (fp32 if precision == 'float32' else fp64).wait(10)
            raise RuntimeError('compiler failed')

        with patch.dict(gui.gr.mcl.ALL_CL_DEVICES, {'auto': 'auto'}), \
                patch.object(gui.gr, 'materials_context', side_effect=build):
            try:
                self.w.show()
                self.wait_for(lambda: self.w.worker.compiler_thread is not None)
                self.choose('Backend', 'OpenCL FP32')
                self.wait_for(lambda: self.root.status.text().startswith('Preparing'))
                fp32.set()
                self.wait_for(lambda: not self.w.running)
                self.assertIn('compiler failed', self.root.error)
                self.choose('Backend', 'NumPy')
                self.wait()
                thread = self.w.worker.compiler_thread
                self.w.close()
                self.assertTrue(thread.is_alive())
            finally:
                fp32.set()
                fp64.set()
            thread.join(2)
            self.assertFalse(thread.is_alive())

    def test_wavelength_and_unpolarized_power(self):
        self.w.axis.setCurrentText(gui.WAVELENGTH)
        self.w.widget(self.root, 'Curves').buttons[-1].click()
        scan = self.wait()
        np.testing.assert_allclose(scan.energy, gui.CH/(10*scan.x))
        np.testing.assert_allclose(scan.curve(0, 'η'),
                                   (scan.curve(0, 's') + scan.curve(0, 'p'))/2)


if __name__ == '__main__':
    unittest.main()

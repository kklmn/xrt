"""Headless comparisons of the bent-crystal calculator's per-curve solvers."""
import os
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
try:
    from xrt.gui.commons import qt
except ImportError:
    qt = None
else:
    from xrt.gui import xrtBentXtal as gui


@unittest.skipIf(qt is None, 'Requires Qt')
class TestBentCrystalCalculator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = qt.QApplication.instance() or qt.QApplication([])

    def window(self, opencl=False):
        with patch.object(gui, 'isOpenCL', opencl):
            self.w = gui.PlotWidget()
        self.addCleanup(self.w.close)
        return self.w.selected_plot()

    def change(self, name, value):
        item = self.w.selected_plot().child(self.w.findIndexFromText(name), 1)
        combo = self.w.tree_view.indexWidget(item.index())
        if combo is None:
            item.setText(value)
        else:
            combo.setCurrentText(value)

    def wait(self):
        deadline = monotonic()+20
        while self.w.running:
            self.app.processEvents()
            self.assertLess(monotonic(), deadline, 'Calculator timed out')
            sleep(0.005)
        self.app.processEvents()
        self.assertIsNotNone(self.w.selected_plot().curves, self.w.progressBar.text())

    def test_numpy_without_opencl(self):
        root = self.window()
        self.assertIn('Reduced NumPy', self.w.allBackends)
        self.assertFalse(any('OpenCL' in key for key in self.w.allBackends))
        self.change('Calc Backend', 'Reduced NumPy')
        self.change('Energy', '20000')
        self.change('hkl', '10, 10, 0')
        self.change('Thickness', '0.1')
        self.change('Scan Points', '31')
        self.change('Bending Rm', '0.25')
        self.wait()
        x, s, p = root.curves
        crystal = gui.rxtl.Si(hkl=(10, 10, 0), t=0.1)
        expected = crystal.get_amplitude_pytte_numpy(
            20000., -np.sin(crystal.get_Bragg_angle(20000.)+x), Ry=250.)
        np.testing.assert_allclose([s, p], expected, atol=1e-11)
        self.assertGreater(root.elapsed, 0)
        self.assertIn('Reduced NumPy', self.w.plot_lines[root.plot_index][0].get_label())
        with patch.object(self.w, 'save_curve') as save:
            self.w.export_curve()
            self.assertIn('Reduced NumPy', save.call_args.args[3])

    def test_clone_and_switch_solvers(self):
        # Simulate both precisions so the GUI routing test also runs on a
        # CPU-only installation. test_pytte_reduced exercises real kernels.
        def runner(filename, precisionOpenCL, **kwargs):
            dtype = np.float32 if precisionOpenCL == 'float32' else np.float64
            return SimpleNamespace(cl_precisionF=dtype, cl_program=[True], useZMQ=False)

        def amplitudes(*args, **kwargs):
            return np.ones_like(args[1], complex), np.ones_like(args[1], complex)

        with patch.object(gui.mcl, 'XRT_CL', side_effect=runner) as build, \
                patch.object(gui.rxtl.Si, 'get_amplitude_pytte', side_effect=amplitudes) as rk, \
                patch.object(gui.rxtl.Si, 'get_amplitude_pytte_opencl',
                             side_effect=amplitudes) as reduced:
            original = self.window(opencl=True)
            self.change('Calc Backend', 'Reduced NumPy')
            self.change('Scan Points', '41')
            self.change('Scan Units', 'eV')
            self.change('Scan Range', '-0.5, 1.2')
            self.change('Bending Rm', '-2')
            self.change('Bending Rs', '0.25')
            self.change('In-plane Rotation', '20')
            self.wait()
            self.w.clone_button.click()
            copy = self.w.selected_plot()
            self.assertIsNot(copy, original)
            self.assertNotEqual(self.w.get_color(copy), self.w.get_color(original))
            self.change('Calc Backend', 'RK45 OpenCL FP64')
            self.wait()
            np.testing.assert_allclose(copy.curves[0], original.curves[0])
            self.assertFalse(rk.call_args.kwargs['autoLimits'])
            self.change('Calc Backend', 'Reduced OpenCL FP64')
            self.wait()
            self.assertIs(reduced.call_args.kwargs['ucl'], rk.call_args.kwargs['ucl'])
            self.assertNotIn('autoLimits', reduced.call_args.kwargs)
            for call in (rk.call_args, reduced.call_args):
                np.testing.assert_allclose(call.args[0], original.curves[0]+9000.)
                self.assertEqual(call.kwargs['Ry'], -2000.)
                self.assertEqual(call.kwargs['Rx'], 250.)
                self.assertAlmostEqual(call.kwargs['inPlaneRotation'], np.radians(20))
            self.change('Calc Backend', 'Reduced OpenCL FP32')
            self.wait()
            self.assertIs(reduced.call_args.kwargs['ucl'].cl_precisionF, np.float32)
            self.assertEqual(build.call_count, 2)
            self.assertEqual(original.backend, 'Reduced NumPy')

    def test_wgpu_without_opencl(self):
        from xrt.backends.raycing import mywgpu
        with patch.object(gui, 'find_spec', return_value=True):
            root = self.window()
        with patch.object(mywgpu, 'XRT_WGPU') as build, \
                patch.object(gui.rxtl.Si, 'get_amplitude_pytte_wgpu',
                             return_value=(np.ones(31), np.ones(31))) as solve:
            self.change('Calc Backend', 'Reduced wgpu FP32')
            self.change('Scan Points', '31')
            self.change('Bending Rm', '0.25')
            self.wait()
            self.assertEqual(root.backend, 'Reduced wgpu FP32')
            self.assertIs(solve.call_args.kwargs['ucl'], build.return_value)
            self.assertNotIn('signal', solve.call_args.kwargs)
            self.assertEqual(solve.call_args.kwargs['Ry'], 250.)

    def test_replaced_and_deleted_scans(self):
        root = self.window()
        self.change('Calc Backend', 'Reduced NumPy')
        self.change('Bending Rs', '0.25')
        first = root.scan
        self.change('Scan Points', '37')
        self.assertTrue(first.cancelled.is_set())
        self.w.clone_button.click()
        clone = self.w.selected_plot()
        self.w.delete_plot(root)
        self.wait()
        self.assertEqual(clone.row(), 0)
        self.assertEqual(len(clone.curves[0]), 37)


if __name__ == '__main__':
    unittest.main()

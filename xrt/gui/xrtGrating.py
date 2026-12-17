#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
xrtGrating -- a GUI for grating efficiency calculations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run ``python xrtGrating.py`` from the checkout or open this file directly
to compare laminar, multilayer and blazed gratings. Choose photon energy
or incident grazing angle as the common horizontal axis. Each configuration
can hold the other variable fixed or follow a fixed cff. In fixed cff mode,
switching axes converts the scan endpoints and resamples the chosen axis
uniformly. One reference order sets the incidence for all plotted orders.
Double-click values in the tree to edit them, or a configuration title to
rename it. Each configuration has its own range, materials, diffraction
orders, solver and backend. The plot fills in as the calculation proceeds.

Clone a configuration to vary one parameter. The color identifies the
configuration, markers distinguish orders and line styles distinguish s, p
and their phase difference. Export saves the selected configuration's
visible curves and parameters as tab-separated text.
"""

import re
import sys
from functools import partial
from pathlib import Path
from threading import Event
from time import perf_counter

import numpy as np

if __name__ == '__main__' and not globals().get('__package__'):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from xrt.backends.raycing import materials as rm, myopencl as mcl
from xrt.backends.raycing.materials import compounds, elemental
from xrt.backends.raycing.materials.grating_reduced import REDUCED_SOLVERS
from xrt.backends.raycing.physconsts import CH
from xrt.gui.commons import qt
from xrt.gui.commons.curveplot import CurvePlotWidget


ENERGY = 'Photon energy (eV)'
ANGLE = 'Grazing angle (°)'
FIXED = {ENERGY: 'Fixed angle', ANGLE: 'Fixed energy'}
FIXED_CFF = 'Fixed cff'
BACKENDS = {'NumPy': None, 'OpenCL FP32': 'float32', 'OpenCL FP64': 'float64'}
CURVES = {'s': '-', 'p': '--', 'Δφ': ':'}

# Match https://github.com/yxrmz/peg/tree/master/materialDatabase while
# keeping xrt's optical tables. Construct only the selected materials.
MATERIALS = {
    'Al': elemental.Al,
    'Au': elemental.Au,
    'C': elemental.C,
    'Cr': elemental.Cr,
    'Ir': elemental.Ir,
    'MgF2': compounds.MagnesiumFluoride,
    'Mo': elemental.Mo,
    'Ni': elemental.Ni,
    # Effective density (g/cm³) inferred from PEG's Ni2O3.idx with Henke data.
    'Ni2O3': partial(rm.Material, name='Ni2O3', elements=['Ni', 'O'],
                     quantities=[2, 3], rho=8.902),
    'NiO': compounds.NickelOxide,
    'Pt': elemental.Pt,
    'Rh': elemental.Rh,
    'Si': elemental.Si,
    'SiO2': compounds.Silica,
}


def parse_stack(text):
    """Read bottom-to-top layer pairs in nm, including explicit vacuum gaps."""
    if text.strip().lower() in ('', 'none'):
        return ()
    layers = []
    for pair in text.split(','):
        try:
            name, width = pair.split()
            medium = None if name.lower() == 'vacuum' else MATERIALS[name]()
            layers.append((medium, 10*float(width)))
        except (KeyError, ValueError):
            raise ValueError('Enter layers from bottom to top, e.g. Cr 5, C 5 (nm).') from None
    return layers


def scan_limits(text):
    try:
        start, stop = map(float, re.split(r'[,\s]+', text.strip()))
    except ValueError:
        raise ValueError('Enter the scan start and end separated by a comma.') from None
    if not -np.inf < start < stop < np.inf:
        raise ValueError('Enter a finite, increasing scan range.')
    return start, stop


def fixed_cff(axis, x, rho, cff, order):
    """Return the complementary coordinate on the forward diffraction branch.

    For incident and exit grazing angles a and b, cff = sin(b)/sin(a)
    and cos(a) - cos(b) = -order * wavelength * line density. Use the
    signed order convention of ProfiledGrating.get_diagnostics.
    """
    if not 0 < cff < np.inf or cff == 1:
        raise ValueError('Use a positive, finite cff different from 1.')
    if not order:
        raise ValueError('Order zero cannot set cff. Enter a nonzero reference order.')
    if (order < 0) != (cff > 1):
        sign = 'negative' if cff > 1 else 'positive'
        raise ValueError(f'Use a {sign} reference order for cff = {cff:g}.')

    # Scale by the larger of the two sines so the same formula works on
    # either side of cff = 1. CH is in eV Å and rho is in lines/mm.
    scale = max(1., cff)
    ratio = min(cff, 1./cff)
    d = (1-ratio)*(1+ratio)
    factor = abs(order)*CH*1e-7*rho
    # Allow rounding of a boundary when converting the 12-digit GUI limits.
    tolerance = 5e-12
    if axis == ENERGY:
        if np.any(x <= 0):
            raise ValueError('Photon energy must be positive.')
        k = factor/x
        if np.any(k > np.sqrt(d)*(1+tolerance)):
            raise ValueError('No forward fixed-cff solution below '
                             f'{factor/np.sqrt(d):.6g} eV for this order.')
        # Rationalize the quadratic root to retain precision at grazing
        # incidence. s2 is the larger of sin(a)^2 and sin(b)^2.
        s2 = k*(4-k*k)/(2*np.hypot(d, ratio*k) + (1+ratio**2)*k)
        return np.rad2deg(np.arcsin(np.sqrt(np.minimum(s2, 1.))/scale))

    s = scale*np.sin(np.deg2rad(x))
    if np.any(x <= 0) or np.any(x > 90) or np.any(s > 1+tolerance):
        maximum = np.rad2deg(np.arcsin(1./scale))
        raise ValueError(f'Fixed cff requires a grazing angle above 0° and '
                         f'at most {maximum:.6g}° for this cff.')
    s = np.minimum(s, 1.)
    # Rationalize cos(a) - cos(b) to avoid subtracting nearly equal cosines.
    return factor*(np.sqrt(1-s*s) + np.sqrt(1-(ratio*s)**2))/(d*s*s)


class Scan:
    """Snapshot of a calculation. Only the GUI writes the result arrays."""

    def __init__(self, values, axis, curves):
        self.values = values
        self.axis = axis
        self.cancelled = Event()
        self.elapsed = None
        self.polarization = tuple(
            pol for pol in ('s', 'p') if pol in curves or 'Δφ' in curves)
        try:
            self.orders = tuple(map(int, re.split(r'[,\s]+', values['Orders'])))
        except ValueError:
            raise ValueError('Enter integer orders separated by commas.') from None
        if len(set(self.orders)) != len(self.orders):
            raise ValueError('Enter each diffraction order only once.')
        n = int(values['Scan points'])
        if n < 2:
            raise ValueError('Use at least two scan points.')
        start, stop = scan_limits(values['Scan range'])
        self.rho = float(values['Lines/mm'])
        if not 0 < self.rho < np.inf:
            raise ValueError('Line density must be positive and finite.')
        self.x = np.linspace(start, stop, n)
        self.other_axis = ANGLE if axis == ENERGY else ENERGY
        self.fixed_cff = values.get('Scan mode') == FIXED_CFF
        if self.fixed_cff:
            try:
                cff, order = float(values['Cff']), int(values['Cff order'])
            except ValueError:
                raise ValueError('Enter a numeric cff and an integer cff order.') from None
            self.other = fixed_cff(axis, self.x, self.rho, cff, order)
        else:
            self.other = np.full_like(self.x, float(values[self.other_axis]))
        self.energy, angle = ((self.x, self.other) if axis == ENERGY else
                              (self.other, self.x))
        if not np.all((self.energy > 0) & np.isfinite(self.energy)):
            raise ValueError('Photon energy must be positive and finite.')
        if not np.all((angle >= 0) & (angle <= 90)):
            raise ValueError('Grazing angle must be between 0 and 90 degrees.')
        self.normal = np.sin(np.deg2rad(angle))
        if values['Geometry'] in ('Laminar', 'Multilayer'):
            self.geometry = dict(depth=float(values.get('Depth (nm)', 0))*1e-6,
                                 aspect=float(values['Land / period']))
        else:
            self.geometry = dict(
                blaze=np.deg2rad(float(values['Blaze (°)'])),
                antiblaze=np.deg2rad(float(values['Antiblaze (°)'])))
        self.done = np.zeros(n, dtype=bool)
        self.data = {pol: np.empty((len(self.orders), n), complex)
                     for pol in self.polarization}

    def converted_range(self, previous):
        """Keep the original limits on a round trip through the other axis."""
        limits = self.other[[-1, 0]]
        try:
            if np.allclose(scan_limits(previous), limits, rtol=1e-10, atol=0):
                return previous
        except ValueError:
            pass  # Replace an invalid range on the previously inactive axis.
        return ', '.join(f'{v:.12g}' for v in limits)

    def material(self):
        v = self.values
        truncation = v['Fourier truncation']
        truncation = None if truncation == 'auto' else int(truncation)
        if v['Geometry'] == 'Multilayer':
            preset = v['Stack preset'].lower()
            counts = tuple(map(int, re.split(r'[,\s]+', v['Repeats'])))
            if len(counts) != 1 and not (preset == 'custom' and len(counts) == 2):
                raise ValueError('Use one repeat count, or two for custom stacks.')
            return rm.MultilayerGrating(
                substrate=MATERIALS[v['Substrate']](), preset=preset,
                ridge=parse_stack(v['Ridge stack (nm)']),
                groove=parse_stack(v['Groove stack (nm)']) if preset == 'custom' else None,
                repeats=counts[0] if len(counts) == 1 else counts,
                truncation=truncation)
        coating = v['Coating']
        roughness = float(v['RMS roughness (nm)'])
        if not 0 <= roughness < np.inf:
            raise ValueError('RMS roughness must be nonnegative and finite.')
        return rm.Grating(
            substrate=MATERIALS[v['Substrate']](),
            coating=MATERIALS[coating]() if coating != 'None' else None,
            cThickness=10*float(v.get('Coating (nm)', 0)),
            surfaceRoughness=10*roughness,
            truncation=truncation,
            reducedSolver=v.get('Basis'),
            integrationTolerance=float(v.get('RK45 tolerance', 1e-5)))

    def amplitudes(self, material, ucl, indices):
        return material.get_amplitude(
            self.energy[indices], self.normal[indices], rho=self.rho,
            order=self.orders, ucl=ucl,
            polarization=self.polarization, **self.geometry)

    def curve(self, i, name):
        if name == 'Δφ':
            s, p = (self.data[pol][i, self.done] for pol in ('s', 'p'))
            return np.angle(s * p.conj())
        return np.abs(self.data[name][i, self.done])**2


class ScanWorker(qt.QObject):
    """Serial scans keep all OpenCL contexts on the same worker thread."""

    progress = qt.Signal(object, object, object)
    failed = qt.Signal(object, str)

    def __init__(self):
        super().__init__()
        self.contexts = {}

    def context(self, values):
        precision = BACKENDS[values['Backend']]
        if precision is None:
            return
        target = values['OpenCL target']
        if target == 'None' or (target not in mcl.ALL_CL_DEVICES and ':' not in target):
            raise ValueError('Choose an OpenCL device or enter host:port.')
        key = target, precision
        if key not in self.contexts:
            ucl = mcl.XRT_CL('materials.cl', targetOpenCL=target,
                             precisionOpenCL=precision)
            if not (ucl.useZMQ or ucl.cl_program):
                raise RuntimeError(ucl.lastOpenCLError or 'OpenCL unavailable')
            self.contexts[key] = ucl
        return self.contexts[key]

    @qt.Slot(object)
    def calculate(self, scan):
        if scan.cancelled.is_set():
            return
        scan_start = perf_counter()
        try:
            material = scan.material()
            if scan.cancelled.is_set():
                return
            ucl = self.context(scan.values)
            # Visit both endpoints, then the interior in bit-reversed order.
            # Each update refines the whole curve and spreads out neighboring
            # points that may require expensive RK45 retries.
            n = scan.x.size
            indices = np.array([0])
            while indices.size < n-1:
                indices = np.concatenate((2*indices, 2*indices+1))
            indices = np.r_[0, n-1, indices[(indices > 0) & (indices < n-1)]]

            # Aim for updates every 0.2 s. run_parallel handles device
            # allocation and work-group sizing within each update.
            size = 1 if scan.values.get('Solver') == 'RK45' else 16
            offset = 0
            seconds_per_point = 0.
            while offset < n and not scan.cancelled.is_set():
                part = indices[offset:offset+size]
                start = perf_counter()
                amplitudes = scan.amplitudes(material, ucl, part)
                elapsed = perf_counter() - start
                if not np.all(np.isfinite(amplitudes)):
                    raise ValueError('The solver returned nonfinite amplitudes.')
                offset += part.size
                if offset == n:
                    scan.elapsed = perf_counter() - scan_start
                self.progress.emit(scan, part, amplitudes)
                seconds_per_point = max(elapsed/part.size, seconds_per_point/2, 1e-6)
                size = max(1, min(size * 4, round(0.2/seconds_per_point)))
        except Exception as error:
            self.failed.emit(scan, str(error) or type(error).__name__)


class PlotWidget(CurvePlotWidget):
    request = qt.Signal(object)
    legend_options = dict(fontsize='small', ncol=2)
    fields = [
        ('Grating',),
        ('Geometry', 'Laminar', ['Laminar', 'Blazed', 'Multilayer']),
        ('Substrate', 'Au', list(MATERIALS)),
        ('Stack preset', 'Coated', ['Coated', 'Etched', 'Checkerboard', 'Custom']),
        ('Ridge stack (nm)', 'Cr 5.25, C 5.25'),
        ('Groove stack (nm)', 'C 5.25, Cr 5.25'),
        ('Repeats', '50'),
        ('Coating', 'None', ['None', *MATERIALS]),
        ('Coating (nm)', '20'),
        ('RMS roughness (nm)', '0'),
        ('Lines/mm', '800'),
        ('Depth (nm)', '85'),
        ('Land / period', '0.6'),
        ('Blaze (°)', '1.5'),
        ('Antiblaze (°)', '6'),
        ('Scan',),
        ('Scan mode', FIXED[ENERGY]),
        (ANGLE, '2'),
        (ENERGY, '500'),
        ('Cff', '2.25'),
        ('Cff order', '-1'),
        ('Scan range', '100, 1000'),
        ('Scan points', '901'),
        ('Orders', '-1'),
        ('Calculation',),
        ('Solver', 'Reduced', ['Reduced', 'RK45']),
        ('Basis', 'auto', list(REDUCED_SOLVERS)),
        ('RK45 tolerance', '1e-5'),
        ('Fourier truncation', 'auto'),
        ('Backend', 'NumPy', list(BACKENDS)),
        ('OpenCL target', 'auto', ['auto'] + [
            name for name in mcl.ALL_CL_DEVICES if name not in ('None', 'auto')]),
        ('Plot',),
        ('Curve Color', 'blue', CurvePlotWidget.allColors),
        ('Curves', ['s', 'p'], CURVES),
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle('xrt Grating efficiency calculator')
        self.axes.set_ylabel('Diffraction efficiency')
        self.axes.set_xlabel(ENERGY)
        self.axes.grid(alpha=0.25)
        self.ax2.set_ylabel('Δφ (rad)', color='b')
        self.figure.subplots_adjust(left=.12, right=.89, bottom=.11, top=.96)

        self.clone_button = qt.QPushButton('Clone')
        self.clone_button.clicked.connect(self.clone_plot)
        self.buttons_layout.insertWidget(1, self.clone_button)
        self.delete_button = qt.QPushButton('Delete')
        self.delete_button.clicked.connect(self.delete_selected)
        self.buttons_layout.insertWidget(2, self.delete_button)
        axis_layout = qt.QHBoxLayout()
        axis_layout.addWidget(qt.QLabel('Scan axis'))
        self.axis = qt.QComboBox()
        self.axis.addItems([ENERGY, ANGLE])
        self.axis.setToolTip(
            'Shared horizontal axis. Fixed cff converts the limits when switching axes. '
            'Other scans remember separate energy and angle ranges.')
        self.axis.currentTextChanged.connect(self.set_axis)
        axis_layout.addWidget(self.axis, 1)
        self.tree_layout.insertLayout(1, axis_layout)
        self.error = qt.QLabel()
        self.error.setWordWrap(True)
        self.error.setTextFormat(qt.Qt.PlainText)
        self.error.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        self.tree_layout.insertWidget(3, self.error)
        self.tree_view.selectionModel().currentChanged.connect(self.update_status)

        self.running = {}
        self.worker_thread = qt.QThread(self)
        self.worker = ScanWorker()
        self.worker.moveToThread(self.worker_thread)
        self.request.connect(self.worker.calculate)
        self.worker.progress.connect(self.receive)
        self.worker.failed.connect(self.failed)
        self.worker_thread.finished.connect(self.worker.deleteLater)

        self.number = 0
        self.add_plot()
        self.worker_thread.start()
        self.resize(1150, 720)
        self.mainSplitter.setSizes([730, 420])
        self.tree_view.resizeColumnToContents(0)

    def about(self):
        qt.QMessageBox.about(self, 'xrtGrating', __doc__.split('\n\n', 1)[1] +
            '\nEnter orders separated by commas. Use inf for a semi-infinite '
            'laminar grating with a reduced solver. The automatic Fourier '
            'truncation is 25 for reduced solvers, 15 for RK45 and 7 for '
            'multilayers. For multilayers enter one repeat from the '
            'substrate to vacuum, e.g. Cr 5, C 5 in nm. '
            'Δφ is the phase of s relative to p, in radians.')

    def add_plot(self, checked=False, source=None):
        self.number += 1
        used = {item.values['Curve Color'].text() for item in self.roots()}
        root = qt.QStandardItem()
        root.status = qt.QStandardItem()
        root.status.setEditable(False)
        self.model.appendRow([root, root.status])
        root.scan = None
        if source is not None and source.scan and source.scan.done.all():
            root.scan = source.scan
            root.status.setText('Ready')
        root.error = ''
        root.ranges = {ENERGY: '100, 1000', ANGLE: '0.1, 5'}
        if source is not None:
            root.ranges.update(source.ranges)
        color = next((c for c in self.allColors if c not in used),
                     self.allColors[root.row() % len(self.allColors)])
        axis = self.axis.currentText()
        values = {}
        for name, *params in self.fields:
            if not params:
                self.add_parameter(root, 'Separator', name, '#dddddd')
                if name == 'Scan':
                    cell = root.child(root.rowCount()-1, 1)
                    root.scan_summary = self.tree_view.indexWidget(cell.index())
                continue
            value, *choices = params
            if name == 'Scan mode':
                value = FIXED[axis]
                choices = [[value, FIXED_CFF]]
            if source is not None:
                value = (self.active(source) if name == 'Curves' else
                         source.values[name].text())
            elif name == 'Scan range':
                value = root.ranges[axis]
            if name == 'Curve Color':
                value = color
            values[name] = self.add_parameter(
                root, name, value, *choices, editable=name == 'OpenCL target')
        target = self.tree_view.indexWidget(values['OpenCL target'].index())
        target.setToolTip('Select a local device or enter a ZMQ host:port.')
        self.tree_view.indexWidget(values['Scan mode'].index()).setToolTip(
            'Fixed cff varies energy and incidence together according to the '
            'grating equation. The Scan header shows the other variable’s range.')
        values['Cff'].setToolTip(
            'Ratio of the sines of the exit and incident grazing angles. '
            'Use a positive value different from 1.')
        values['Cff order'].setToolTip(
            'Reference order for all curves. Use a negative order for cff > 1 '
            'or a positive order for cff < 1. It need not appear in Orders.')
        values['Orders'].setToolTip('Comma-separated integers, e.g. 0, -1, -2, -3')
        values['Depth (nm)'].setToolTip('Enter inf for a semi-infinite grating.')
        values['Fourier truncation'].setToolTip(
            'auto uses 25 for Reduced, 15 for RK45 and ±7 for Multilayer.')
        for side in ('Ridge', 'Groove'):
            values[side+' stack (nm)'].setToolTip(
                'Bottom to top, e.g. Cr 5, C 5. Use None for an empty stack. '
                'Available materials: ' + ', '.join(MATERIALS) + ', vacuum')
        values['Repeats'].setToolTip('Custom accepts separate counts for ridge, groove.')
        self.tree_view.indexWidget(values['Stack preset'].index()).setToolTip(
            'Coated follows the substrate relief. Etched removes the multilayer '
            'between ridges. Checkerboard offsets equal layers by half a period. '
            'Custom uses independent stacks on the ridge and groove.')
        buttons = self.tree_view.indexWidget(values['Curves'].index())
        buttons.layout().setContentsMargins(0, 3, 0, 3)
        for button in buttons.buttons:
            button.setFixedWidth(max(36, button.width()))
        values['Curves'].setSizeHint(buttons.sizeHint())
        root.number = self.number
        root.auto_name = self.default_name(root, values)
        root.setText(source.text() + ' copy' if source is not None and
                     source.text() != source.auto_name else root.auto_name)
        root.values = values
        self.plot_lines[root.number] = []
        self.tree_view.expand(root.index())
        self.tree_view.setCurrentIndex(root.index())
        self.tree_view.scrollTo(root.index(), qt.QAbstractItemView.PositionAtTop)
        self.recalculate(root)

    def default_name(self, root, values):
        return '{} · {} {}'.format(root.number, values['Substrate'].text(),
                                   values['Geometry'].text().lower())

    def active(self, root):
        return self.tree_view.indexWidget(root.values['Curves'].index()).getActive()

    def clone_plot(self):
        source = self.selected_plot()
        if source is not None:
            self.add_plot(source=source)

    def delete_selected(self):
        root = self.selected_plot()
        if root is None:
            return
        self.cancel(root)
        for line in self.plot_lines.pop(root.number):
            line.remove()
        self.model.removeRow(root.row())
        self.update_status()
        self.add_legend()
        self.rescale_axes()
        self.canvas.draw_idle()

    def show_context_menu(self, point):
        index = self.tree_view.indexAt(point)
        if not index.isValid():
            return
        self.tree_view.setCurrentIndex(index)
        menu = qt.QMenu(self.tree_view)
        menu.addAction('Clone configuration', self.clone_plot)
        menu.addAction('Delete configuration', self.delete_selected)
        export = menu.addAction('Export curve', self.export_curve)
        export.setEnabled(self.export_button.isEnabled())
        menu.exec_(self.tree_view.viewport().mapToGlobal(point))

    def roots(self):
        for row in range(self.model.rowCount()):
            yield self.model.item(row)

    def set_axis(self, axis):
        self.axes.set_xlabel(axis)
        for root in self.roots():
            # Change the mode label and limits together before recalculating.
            mode = self.tree_view.indexWidget(root.values['Scan mode'].index())
            limits = root.ranges[axis]
            if root.scan and root.scan.fixed_cff:
                limits = root.scan.converted_range(limits)
            with qt.QSignalBlocker(self.model):
                mode.setItemText(0, FIXED[axis])
                root.values['Scan range'].setText(limits)
            self.recalculate(root)
        self.canvas.draw_idle()

    def on_tree_item_changed(self, item):
        root = item.parent()
        if root is None:
            if hasattr(item, 'values'):
                self.rebuild_lines(item)
            return
        if not hasattr(root, 'values') or item.column() != 1:
            return
        name = root.child(item.row(), 0).text()
        if self.tree_view.indexWidget(item.index()) and root is not self.selected_plot():
            self.tree_view.setCurrentIndex(item.index())
        if name == 'Curve Color':
            root.setIcon(self.allIcons[item.text()])
            return
        if name in ('Geometry', 'Substrate') and root.text() == root.auto_name:
            root.auto_name = self.default_name(root, root.values)
            root.setText(root.auto_name)
        self.recalculate(root)

    def settings(self, root):
        """Use the same active fields for calculation and export."""
        fields = root.values
        multilayer = fields['Geometry'].text() == 'Multilayer'
        preset = fields['Stack preset'].text()
        laminar = fields['Geometry'].text() == 'Laminar'
        reduced = not multilayer and fields['Solver'].text() == 'Reduced'
        buttons = self.tree_view.indexWidget(fields['Curves'].index())
        s_only = reduced and fields['Basis'].text() == '4+4'
        if s_only and buttons.buttons[1].isEnabled():
            root.previous_curves = buttons.getActive()
            buttons.setActive(['s'])
        elif not s_only and not buttons.buttons[1].isEnabled():
            buttons.setActive(root.previous_curves)
        for button in buttons.buttons[1:]:
            button.setEnabled(not s_only)
            button.setToolTip('4+4 supports s only' if s_only else '')
        axis = self.axis.currentText()
        fixed_cff = fields['Scan mode'].text() == FIXED_CFF
        label = root.child(fields['Scan range'].row(), 0)
        label.setText('Energy range (eV)' if axis == ENERGY else 'Grazing range (°)')
        root.ranges[axis] = fields['Scan range'].text()
        visible = {
            'Depth (nm)': laminar or (multilayer and preset in ('Coated', 'Custom')),
            'Land / period': laminar or multilayer,
            'Blaze (°)': not (laminar or multilayer),
            'Antiblaze (°)': not (laminar or multilayer),
            'Stack preset': multilayer, 'Ridge stack (nm)': multilayer,
            'Groove stack (nm)': multilayer and preset == 'Custom',
            'Repeats': multilayer, 'Solver': not multilayer,
            'Coating': not multilayer, 'RMS roughness (nm)': not multilayer,
            'Coating (nm)': not multilayer and fields['Coating'].text() != 'None',
            ANGLE: axis == ENERGY and not fixed_cff,
            ENERGY: axis == ANGLE and not fixed_cff,
            'Cff': fixed_cff, 'Cff order': fixed_cff,
            'Basis': reduced, 'RK45 tolerance': not (reduced or multilayer),
            'OpenCL target': fields['Backend'].text() != 'NumPy',
        }
        for name, show in visible.items():
            self.tree_view.setRowHidden(fields[name].row(), root.index(), not show)
        return {name: item.text().strip() for name, item in fields.items()
                if visible.get(name, True) and name not in ('Curves', 'Curve Color')}

    def cancel(self, root):
        if self.running.pop(root.scan, None) is not None:
            root.scan.cancelled.set()
        root.scan = None

    def recalculate(self, root):
        values = self.settings(root)
        axis = self.axis.currentText()
        curves = self.active(root)
        needed = ('s', 'p') if 'Δφ' in curves else tuple(curves)
        if (root.scan and values == root.scan.values and axis == root.scan.axis
                and (needed == root.scan.polarization or
                     (root.scan.done.all() and set(needed) <= root.scan.data.keys()))):
            self.rebuild_lines(root)
            return

        self.cancel(root)
        root.error = ''
        if not curves:
            root.status.setText('Hidden')
        else:
            try:
                root.scan = Scan(values, axis, curves)
            except (ValueError, OverflowError, MemoryError) as error:
                root.error = str(error)
                root.status.setText('Check inputs')
            else:
                self.running[root.scan] = root
                root.status.setText('Calculating…')
                self.request.emit(root.scan)
        self.rebuild_lines(root)

    @qt.Slot(object, object, object)
    def receive(self, scan, indices, amplitudes):
        root = self.running.get(scan)
        if root is None:  # The scan was replaced or its configuration deleted.
            return
        for pol, values in zip(('s', 'p'), amplitudes):
            if pol in scan.data:
                scan.data[pol][:, indices] = values
        scan.done[indices] = True
        count = np.count_nonzero(scan.done)
        if count == scan.x.size:
            self.running.pop(scan)
            root.status.setText('Ready')
        else:
            root.status.setText(f'{count} / {scan.x.size}')
        self.update_data(root)

    @qt.Slot(object, str)
    def failed(self, scan, message):
        root = self.running.pop(scan, None)
        if root is not None:
            root.scan = None
            root.error = message
            root.status.setText('Calculation failed')
            self.rebuild_lines(root)

    def update_status(self):
        root = self.selected_plot()
        self.clone_button.setEnabled(root is not None)
        self.delete_button.setEnabled(root is not None)
        scan = root.scan if root is not None else None
        visible = root is not None and self.active(root)
        self.export_button.setEnabled(bool(scan and scan.done.all() and visible))
        error = root.error if root is not None else ''
        self.error.setText(error)
        self.error.setVisible(bool(error))
        if root is None:
            self.progressBar.setFormat('Add a curve')
            self.progressBar.setValue(0)
        elif scan is None or not visible:
            self.progressBar.setFormat(root.status.text() if visible else 'Hidden')
            self.progressBar.setValue(0)
        else:
            percent = 100 * np.count_nonzero(scan.done) / scan.x.size
            message = root.status.text()
            if percent == 100:
                message = f'Ready in {scan.elapsed:.3f} s'
            self.statusUpdate.emit((message, percent))

    def rebuild_lines(self, root):
        root.scan_summary.clear()
        if root.scan and root.scan.fixed_cff:
            scan = root.scan
            low, high = scan.other[-1], scan.other[0]
            name, unit = ('Grazing', '°') if scan.other_axis == ANGLE else ('Energy', ' eV')
            root.scan_summary.setText(f'{name} {low:.5g} – {high:.5g}{unit}')
        lines = self.plot_lines[root.number]
        for line in lines:
            line.remove()
        lines.clear()
        if root.scan is not None:
            color = 'tab:' + root.values['Curve Color'].text()
            markers = [None, 'o', '^', 's', 'v', 'D', '+', 'x']
            for i, order in enumerate(root.scan.orders):
                for name in self.active(root):
                    axes = self.ax2 if name == 'Δφ' else self.axes
                    line, = axes.plot(
                        [], [], color=color, linestyle=CURVES[name],
                        marker=markers[i % len(markers)], markersize=4,
                        markevery=max(1, root.scan.x.size // 18),
                        label=f'{root.text()}  m={order}  {name}')
                    lines.append(line)
        self.add_legend()
        self.update_data(root)

    def update_data(self, root):
        scan = root.scan
        if scan is not None:
            x = scan.x[scan.done]
            lines = iter(self.plot_lines[root.number])
            for i in range(len(scan.orders)):
                for name in self.active(root):
                    next(lines).set_data(x, scan.curve(i, name))
        self.rescale_axes()
        self.canvas.draw_idle()
        self.update_status()

    def export_curve(self):
        root = self.selected_plot()
        if root is None or root.scan is None or not root.scan.done.all():
            return
        scan = root.scan
        header = [f'xrtGrating  {root.text()}']
        header.extend(f'{key} = {value}' for key, value in scan.values.items())
        labels, columns = [scan.axis], [scan.x]
        if scan.fixed_cff:
            labels.append(scan.other_axis)
            columns.append(scan.other)
        for i, order in enumerate(scan.orders):
            for name in self.active(root):
                label = 'Δφ (rad)' if name == 'Δφ' else name
                labels.append(f'{label} m={order}')
                columns.append(scan.curve(i, name))
        header.append('\t'.join(labels))
        self.save_curve('xrtGrating', root.text(), columns, '\n'.join(header),
                        fmt='%.12g')

    def closeEvent(self, event):
        for scan in self.running:
            scan.cancelled.set()
        self.running.clear()
        self.worker_thread.quit()
        self.worker_thread.wait()
        super().closeEvent(event)


def main():
    app = qt.QApplication(sys.argv)
    window = PlotWidget()
    window.show()
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())

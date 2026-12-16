#!/usr/bin/env python
# -*- coding: utf-8 -*-
u"""
.. _xrtBentXtal:

xrtBentXtal -- a GUI for bent crystal calculations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. imagezoom:: _images/xrtBentXtal.png
   :align: right
   :alt: &ensp;xrtBentXtal -- a Qt widget for bent crystal calculations in xrt.
       Shown are two reflectivity curves for a flat version of Si (10, 10, 0)
       crystal (blue) and a bent version of it (orange). In going to higher
       order reflexes the difference in the width of the reflection domain
       becomes increasingly pronounced.

In addition to ray tracing applications with perfect and bent crystals, xrt has
a GUI widget xrtBentXtal to calculate reflectivity curves of bent crystals with
utilizing the power of modern GPUs. One can use this widget to conveniently
study the influence of crystal type, bending radius, asymmetry angle, thickness
and other parameters on reflectivity and compare multiple curves side by side.
Choose a solver under **Calc Backend**. Use **Clone** to preserve the crystal,
both bending radii and the scan while comparing the reduced NumPy or OpenCL
solver with OpenCL RK45. Times exclude OpenCL setup. Flat crystals use the
perfect-crystal formula with these backends.

We include the CPU-based PyTTE code [PyTTE1]_ [PyTTE2]_ for reference and
performance comparison. We also add the possibility to calculate transmitted
amplitudes in Bragg geometry, missing in the original PyTTE, though this mode
only works for CPU-based calculations and is not suitable for ray tracing due
to memory constraints.

.. raw:: html

    <div class="clearer"> </div>

"""

__author__ = "Roman Chernikov, Konstantin Klementiev"
__date__ = "14 Feb 2024"
__version__ = "1.0.1"
__license__ = "MIT license"

import os, sys; sys.path.append(os.path.join(*['..']*2))  # analysis:ignore
from dataclasses import dataclass, field
from threading import Event
from types import SimpleNamespace
import uuid
import time
import multiprocessing
import numpy as np
import copy
from functools import partial
from datetime import datetime
#from collections import namedtuple

# from scipy.interpolate import UnivariateSpline
from scipy.interpolate import make_interp_spline, PPoly

from matplotlib.lines import Line2D
from xrt.gui.commons import qt
from xrt.gui.commons.curveplot import CurvePlotWidget

from xrt.backends.raycing import myopencl as mcl
from xrt.backends.raycing.pyTTE_x.elastic_tensors import CRYSTALS
from xrt.backends.raycing.pyTTE_x import TTcrystal, TTscan, Quantity
from xrt.backends.raycing.pyTTE_x.pyTTE_rkpy_qt import TakagiTaupin,\
    CalculateAmplitudes  # , integrate_single_scan_step
from xrt.backends.raycing.materials import crystals as rxtl
from xrt.backends.raycing.materials.crystal import parse_hkl
from xrt.backends.raycing.physconsts import CH
path_to_xrt = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

targetOpenCL = 'auto'
isOpenCL = mcl.isOpenCL or ':' in targetOpenCL

# Keep solver and precision together in the per-curve backend selector.
BACKENDS = {
    'Reduced NumPy': ('get_amplitude_pytte_numpy', None),
    'RK45 OpenCL FP32': ('get_amplitude_pytte', 'float32'),
    'Reduced OpenCL FP32': ('get_amplitude_pytte_opencl', 'float32'),
    'RK45 OpenCL FP64': ('get_amplitude_pytte', 'float64'),
    'Reduced OpenCL FP64': ('get_amplitude_pytte_opencl', 'float64'),
}


@dataclass(eq=False)
class Scan:
    backend: str
    crystal: object
    xaxis: np.ndarray
    args: tuple
    bending: dict
    cancelled: Event = field(default_factory=Event)


def run_calculation(params, progress_queue):
    calculation = CalculateAmplitudes(*params)
    result = calculation.run()
    progress_queue.put((result))


def raise_warning(text, infoText):
    msg = qt.QMessageBox()
    msg.setIcon(qt.QMessageBox.Warning)
    msg.setText(text)
    msg.setInformativeText(infoText)
    msg.setWindowTitle(text)
    proceed_button = msg.addButton('Proceed', qt.QMessageBox.AcceptRole)
    cancel_button = msg.addButton(qt.QMessageBox.Cancel)
    msg.exec_()

    # Check which button was clicked
    if msg.clickedButton() == proceed_button:
        return True
    elif msg.clickedButton() == cancel_button:
        return False


class PlotWidget(CurvePlotWidget):

    allCrystals = []
    for ck in CRYSTALS.keys():
        if ck in rxtl.__all__:
            allCrystals.append(ck)

    allColors = CurvePlotWidget.allColors

    allGeometries = ['Bragg reflected', 'Bragg transmitted',
                     'Laue reflected', 'Laue transmitted']

    allUnits = {'urad': 1e-6,
                'mrad': 1e-3,
                'deg': np.pi/180.,
                'mdeg': 1e-3*np.pi/180.,
                'arcsec': np.pi/180./3600.,
                'eV': 1}

    allUnitsStr = {'urad': r'µrad',
                   'mrad': r'mrad',
                   'deg': r'°',
                   'mdeg': r'm°',
                   'arcsec': r'arcsec',
                   'eV': r'eV'}

    request = qt.Signal(object)
    legend_options = dict(fontsize='small', handlelength=1.4, handletextpad=0.5)

    allCurves = {'σ': '-', 'π': '--', 'σ*σ': '.-', 'π*π': '*--', 'Δφ': ':'}

    initParams = [
        # (param name, param value, copy from previous, param data (optional))
        ("Separator Structure", "Crystal Structure", False, '#dddddd'),  # 0
        ("Crystal", "Si", True, allCrystals),  # 1
        ("Geometry", "Bragg reflected", True, allGeometries),  # 2
        ("hkl", "1, 1, 1", True),  # 3
        ("Thickness (mm)", "1.", True),  # 4
        ("Asymmetry \u2220 (°)", "0.", True),  # 5
        ("In-plane Rotation \u2220 (°)", "0.", True),  # 5a
        ("Bending Rm (m)", "inf", False),  # 6
        ("Bending Rs (m)", "inf", False),  # 7
        ("Separator Scan", "Scan", False, '#dddddd'),  # 8
        ("Energy (eV)", "9000", True),  # 9
        ("Scan Range", "-80, 120", True),  # 10
        ("Scan Units", "urad", True, list(allUnits.keys())),  # 11
        ("Scan Points", "500", True),  # 12
        ("Calc Backend", "auto", False),  # 13
        ("Separator Plot", "Plot", False, '#dddddd'),  # 14
        ("Curve Color", "blue", False, allColors),  # 15
        ("Curves", ['σ', ], True, allCurves)  # 16
        ]

    def __init__(self):
        super().__init__()

        self.tree_view.clicked.connect(self.on_item_clicked)
        self.proc_nr = max(multiprocessing.cpu_count()-2, 1)
        self.poolsDict = {}

        self.xlabel_base_angle = r'$\theta-\theta_B$'
        self.xlabel_base_e = r'$E - E_B$'
        self.axes.set_xlabel('{0} (µrad)'.format(self.xlabel_base_angle))

        self.worker = AmpCalculator()
        self.allBackends = ['auto', 'pyTTE', 'Reduced NumPy']
        self.isFP64 = False
        if isOpenCL:
            try:
                self.isFP64 = (':' in targetOpenCL or
                               self.worker.context('auto').cl_precisionF == np.float64)
            except (ImportError, OSError, RuntimeError) as error:
                print(error)
            else:
                self.allBackends.extend(
                    label for label, (_, precision) in BACKENDS.items()
                    if precision and (precision == 'float32' or self.isFP64))

        self.clone_button = qt.QPushButton("Clone")
        self.clone_button.clicked.connect(self.clone_plot)
        self.buttons_layout.insertWidget(1, self.clone_button)

        self.running = {}
        self.worker_thread = qt.QThread(self)
        self.worker.moveToThread(self.worker_thread)
        self.request.connect(self.worker.calculate)
        self.worker.result.connect(self.receive)
        self.worker.failed.connect(self.failed)
        self.worker.progress.connect(self.scan_progress)
        self.worker_thread.finished.connect(self.worker.deleteLater)
        self.worker_thread.start()

        self.add_plot()
        self.resize(1100, 700)
        self.mainSplitter.setSizes([700, 400])
        self.tree_view.resizeColumnToContents(0)

    def about(self):
        # https://stackoverflow.com/a/69325836/2696065
        def isWin11():
            return True if sys.getwindowsversion().build > 22000 else False

        import platform
        locos = platform.platform(terse=True)
        if 'Linux' in locos:
            try:
                locos = " ".join(platform.linux_distribution())
            except AttributeError:  # no platform.linux_distribution in py3.8
                try:
                    import distro
                    locos = " ".join(distro.linux_distribution())
                except ImportError:
                    print("do 'pip install distro' for a better view of Linux"
                          " distro string")
        elif 'Windows' in locos:
            if isWin11():
                locos = 'Windows 11'
        from xrt.version import __version__ as xrtversion  # analysis:ignore
        strXrt = 'xrt {0} in {1}'.format(xrtversion, path_to_xrt)

        title = "About xrt xrtBentXtal"
        txt = """<b>xrtBentXtal(Qt)</b> v {0}
            <ul>
            <li>{1[0]}
            <li>{1[1]}
            </ul>
            <p>Open source, {2}
            <p>Available on PyPI and GitHub as part of xrt<p>
            <p>Your system:
            <ul>
            <li>{3}
            <li>Python {4}
            <li>Qt {5}, {6} {7}
            <li>{8}
            </ul>""".format(
                __version__, __author__.split(','), __license__,
                locos, platform.python_version(),
                qt.QT_VERSION_STR, qt.QtName, qt.PYQT_VERSION_STR,
                strXrt)

        msg = qt.QMessageBox()
        msg.setStyleSheet("QLabel{min-width: 300px;}")
        msg.setWindowIcon(self.windowIcon())
        msg.setIconPixmap(qt.QPixmap(os.path.join(
            'xrtQook', '_icons', 'xbcc.png')).scaledToHeight(
                256, qt.Qt.SmoothTransformation))
        msg.setText(txt)
        msg.setWindowTitle(title)
        msg.exec_()

    def clone_plot(self):
        source = self.selected_plot()
        if source is not None:
            self.add_plot(source=source)

    def add_plot(self, checked=False, source=None):
        plot_uuid = uuid.uuid4()
        plots = []
        for k, v in self.allCurves.items():
            if v[0] in Line2D.markers:
                kw = dict(linestyle=v[1:], marker=v[0])
            else:
                kw = dict(linestyle=v)
            line = Line2D([], [], label=k, **kw)
            plots.append(line)
            if k == 'Δφ':
                self.ax2.add_line(line)
            else:
                self.axes.add_line(line)
        self.plot_lines[plot_uuid] = plots

        previousPlot = source
        plot_item = qt.QStandardItem()
        plot_item.curves = None
        plot_item.scan = None
        plot_item.backend = ''
        plot_item.elapsed = None
        plot_item.setFlags(plot_item.flags() | qt.Qt.ItemIsEditable)
        plot_item.plot_index = plot_uuid
        plot_item.skipRecalculation = False
        plot_item.prevUnits = "angle"
        plot_item.fwhms = [None for label in self.allCurves]

        plot_item.status = qt.QStandardItem()
        plot_item.status.setEditable(False)
        self.model.appendRow([plot_item, plot_item.status])
        plot_number = plot_item.row()

        if plot_number > 0 and source is None:
            previousPlot = self.model.item(plot_number-1)

        for ii, params in enumerate(self.initParams):
            iname, ival, copyFromPrev = params[0:3]
            idata = params[3] if len(params) > 3 else None
            if iname == "Calc Backend":
                idata = self.allBackends
            if previousPlot is not None:
                if copyFromPrev or (source is not None and
                                    iname.startswith(("Bending", "Calc"))):
                    if iname == "Curves":
                        modelIndex = self.model.indexFromItem(
                            previousPlot.child(ii, 1))
                        w = self.tree_view.indexWidget(modelIndex)
                        ival = w.getActive()
                    else:
                        ival = previousPlot.child(ii, 1).text()
                elif iname == "Curve Color":
                    used = {self.get_color(self.model.item(i))
                            for i in range(plot_number)}
                    ival = next((c for c in self.allColors if c not in used),
                                self.allColors[plot_number % len(self.allColors)])

            item_value = self.add_parameter(plot_item, iname, ival, idata)

            if iname == "Crystal":
                plot_name = ival
            elif iname == "hkl":
                nameList = [str(ind) for ind in parse_hkl(ival)]
                plot_name += "[{0}] flat".format(''.join(nameList))
                item_value.prevList = nameList
            elif iname == "Scan Units":
                if ival == 'eV' or source is not None:
                    plot_item.prevUnits = "energy" if ival == 'eV' else "angle"
                    self.get_range_item(plot_item).limRads = copy.copy(
                        self.get_range_item(previousPlot).limRads)
                else:
                    lims = self.parse_limits(
                        self.get_range_item(plot_item).text())
                    convFactor = self.allUnits[ival]
                    self.get_range_item(plot_item).limRads = lims*convFactor

            if iname == "Curve Color":
                color = "tab:" + ival
                for line in plots:
                    line.set_color(color)

        plot_item.setText(source.text() if source is not None else plot_name)
        self.add_legend()

        plot_index = self.model.indexFromItem(plot_item)
        self.tree_view.expand(plot_index)
        self.tree_view.setCurrentIndex(plot_index)
        self.tree_view.scrollTo(plot_index, qt.QAbstractItemView.PositionAtTop)

        if (source is not None and source.curves is not None and
                source.scan is None and source.plot_index not in self.poolsDict):
            plot_item.thetaB = source.thetaB
            plot_item.d = source.d
            plot_item.backend = source.backend
            plot_item.elapsed = source.elapsed
            plot_item.status.setText(source.status.text())
            self.on_calculation_result((*source.curves, plot_number))
        else:
            self.calculate_amps_in_thread(plot_item)

    def findIndexFromText(self, text):
        for i, initParam in enumerate(self.initParams):
            if initParam[0].startswith(text):
                return i
        print(f'Could not find index of "{text}"!')

    def setItemData(self, iname, item, txt):
        if iname == "Crystal":
            parent = item.parent()
            if item.text() in parent.text():
                newText = parent.text().replace(item.text(), txt)
                parent.setText(newText)
        item.setText(txt)

    def get_fwhm(self, x, y):
        # simple implementation, quantized by dx:
        def simple():
            topHalf = np.where(y >= 0.5*np.max(y))[0]
            if len(topHalf) == 0:
                return 0
            return np.abs(x[topHalf[0]] - x[topHalf[-1]])

        # a better implementation, weakly dependent on dx size
        try:
            # spline = UnivariateSpline(x, y - y.max()*0.5, s=0)
            # roots = spline.roots()
            spline = make_interp_spline(x, y - y.max()*0.5)
            roots = PPoly.from_spline(spline, False).roots()
            return max(roots) - min(roots)
        except ValueError:
            return simple()

    def get_energy(self, item):
        ind = self.findIndexFromText("Energy")
        try:
            return float(item.child(ind, 1).text())
        except ValueError:
            return float(self.initParams[ind][1])

#    def get_ipr(self, item):
#        ind = self.findIndexFromText("In-plane Rotation")
#        try:
#            return float(item.child(ind, 1).text())
#        except ValueError:
#            return float(self.initParams[ind][1])

    def get_range_item(self, item):
        ind = self.findIndexFromText("Scan Range")
        return item.child(ind, 1)

    def get_scan_range(self, item):
        return self.get_range_item(item).limRads

    def get_scan_points(self, item):
        ind = self.findIndexFromText("Scan Points")
        try:
            return int(item.child(ind, 1).text())
        except ValueError:
            return int(self.initParams[ind][1])

    def get_units_item(self, item):
        ind = self.findIndexFromText("Scan Units")
        return item.child(ind, 1)

    def get_units(self, item):
        return self.get_units_item(item).text()

    def get_backend(self, item):
        ind = self.findIndexFromText("Calc")
        return item.child(ind, 1).text()

    def get_color(self, item):
        ind = self.findIndexFromText("Curve Color")
        return item.child(ind, 1).text()

    def get_curve_types(self, item):
        ind = self.findIndexFromText("Curves")
        modelIndex = self.model.indexFromItem(item.child(ind, 1))
        w = self.tree_view.indexWidget(modelIndex)
        layout = w.layout()
        return [layout.itemAt(i).widget().isChecked()
                if layout.itemAt(i).widget() is not None else False
                for i in range(layout.count())]

    def on_tree_item_changed(self, item):
        if item.index().column() == 0:
            plot_index = item.plot_index
            if plot_index is not None:
                self.update_legend(item)
                self.canvas.draw()
        else:
            parent = item.parent()
            if parent:
                plot_index = parent.plot_index
                lines = self.plot_lines[plot_index]
                param_name = parent.child(item.index().row(), 0).text()
                param_value = item.text()
                convFactor = self.allUnits[self.get_units(parent)]

                if param_name == "hkl":
                    hkl = parse_hkl(param_value)
                    if not hkl or hkl == (0, 0, 0):
                        item.setText(', '.join(item.prevList))
                        return
                    hklList = list(map(str, hkl))
                    normalized = ', '.join(hklList)
                    if param_value != normalized:
                        item.setText(normalized)
                        return
                    prevName = ''.join(item.prevList)
                    if prevName in parent.text():
                        parent.setText(parent.text().replace(prevName, ''.join(hklList)))
                    item.prevList = hklList

                elif (param_name.startswith("Thick") or
                      param_name.startswith("Asymm") or
                      param_name.startswith("Energy")):
                    try:
                        test = float(param_value)  # analysis:ignore
                        if (param_name.startswith("Thick") or
                                param_name.startswith("Energy")):
                            legit = test > 0
                        else:
                            legit = True
                    except Exception:
                        legit = False
                    if legit:
                        item.prevValue = param_value
                    else:
                        item.setText(item.prevValue)
                        return
                elif param_name.startswith("Scan Range"):
                    try:
                        test = [float(i) for i in param_value.split(',')]
                        legit = True
                    except Exception:
                        legit = False
                    if legit:
                        item.prevValue = param_value
                    else:
                        item.setText(item.prevValue)
                        return
                elif param_name.startswith("Scan Points"):
                    try:
                        test = int(param_value)  # analysis:ignore
                        legit = test > 0
                    except Exception:
                        legit = False
                    if legit:
                        item.prevValue = param_value
                    else:
                        item.setText(item.prevValue)
                        return
                elif param_name.startswith("Bending"):
                    try:
                        radius = float(param_value)
                    except ValueError:
                        radius = 0.
                    if not radius or np.isnan(radius):
                        item.setText(item.prevValue)
                        return
                    item.prevValue = param_value
                    radii = (parent.child(self.findIndexFromText(name), 1).text()
                             for name in ("Bending Rm", "Bending Rs"))
                    if all(np.isinf(float(r)) for r in radii):
                        parent.setText(parent.text().replace('bent', 'flat'))
                    else:
                        parent.setText(parent.text().replace('flat', 'bent'))

                if param_name not in ["Scan Range", "Scan Units",
                                      "Curve Color", "Curves"]:
                    self.calculate_amps_in_thread(parent)

                elif param_name.endswith("Range"):
                    if parent.skipRecalculation:
                        parent.skipRecalculation = False
                    else:
                        rItem = self.get_range_item(parent)
                        units = self.get_units(parent)
                        convFactor = self.allUnits[units]
                        limits = self.parse_limits(param_value)
                        if units == "eV":
                            rItem.limRads = self.e2theta(limits, parent)
                        else:
                            rItem.limRads = limits*convFactor
                        self.calculate_amps_in_thread(parent)

                elif param_name.endswith("Units"):
                    convFactor = self.allUnits[param_value]
                    limRads = self.get_range_item(parent).limRads
                    if param_value == "eV":
                        xlabel_base = self.xlabel_base_e
                        newLims = self.theta2e(limRads, parent)
                        newUnits = "energy"
                    else:
                        xlabel_base = self.xlabel_base_angle
                        newLims = limRads/convFactor
                        newUnits = "angle"
                    if parent.prevUnits == newUnits:
                        parent.skipRecalculation = True
                    parent.prevUnits = newUnits
                    xLimMin, xLimMax = min(newLims), max(newLims)
                    self.axes.set_xlabel('{0} ({1})'.format(
                            xlabel_base, self.allUnitsStr[param_value]))
                    self.get_range_item(parent).setText(
                        "{0:.4g}, {1:.4g}".format(xLimMin, xLimMax))

                    xaxis = np.linspace(xLimMin, xLimMax,
                                        self.get_scan_points(parent))
                    if parent.curves is not None:
                        for line in lines:
                            line.set_xdata(xaxis)
                    self.axes.set_xlim(xLimMin, xLimMax)
                    self.rescale_axes()

                    self.update_all_units(param_value)
                    self.update_legend(parent)
                    self.update_thetaB(parent)
                    self.canvas.draw()

                elif param_name.endswith("Color"):
                    for line in lines:
                        line.set_color("tab:"+param_value)
                    parent.setIcon(self.allIcons[param_value])
                    self.add_legend()
                    self.canvas.draw()

                elif parent.curves is not None:
                    self.on_calculation_result((*parent.curves, parent.row()))

    def theta2e(self, theta, plot_item):
        thetaIn = plot_item.thetaB + theta
        E0 = self.get_energy(plot_item)
        d = plot_item.d
        return 0.5*CH/d/np.sin(thetaIn) - E0

    def e2theta(self, energy, plot_item):
        E0 = self.get_energy(plot_item)
        eIn = E0 + energy
        d = plot_item.d
        return np.arcsin(0.5*CH/d/eIn) - plot_item.thetaB

    def show_context_menu(self, point):
        index = self.tree_view.indexAt(point)
        if not index.isValid():
            return

        item = self.model.itemFromIndex(index)
        if item.parent() is not None:  # Ignore child items
            return

        context_menu = qt.QMenu(self.tree_view)
        delete_action = context_menu.addAction("Delete plot")
        delete_action.triggered.connect(partial(self.delete_plot, item))
        context_menu.exec_(self.tree_view.viewport().mapToGlobal(point))

    def delete_plot(self, item):
        self.cancel(item)
        plot_index = item.plot_index
        lines = self.plot_lines[plot_index]

        # self.axes.lines has become immutable in matplotlib >= 3.7
        # self.axes.lines.remove(lines[0])
        # self.axes.lines.remove(lines[1])
        # self.ax2.lines.remove(lines[2])
        for line in lines:
            line.remove()

        self.plot_lines.pop(plot_index)

        row = item.row()
        self.model.removeRow(row)
        self.add_legend()

        self.canvas.draw()

    def export_curve(self):
        root_item = self.selected_plot()
        if root_item is None:
            qt.QMessageBox.warning(
                self, "Warning", "No plot selected for export")
            return

        if root_item.curves is None or root_item.plot_index in self.poolsDict:
            self.statusUpdate.emit(("No completed curve to export", 100))
            return
        ind = self.findIndexFromText("Crystal")
        crystal = root_item.child(ind, 1).text()
        ind = self.findIndexFromText("Geometry")
        geometry = root_item.child(ind, 1).text()
        ind = self.findIndexFromText("hkl")
        hkl = root_item.child(ind, 1).text()
        ind = self.findIndexFromText("Thickness")
        thck = float(root_item.child(ind, 1).text())
        ind = self.findIndexFromText("Asymmetry")
        asymmetry = float(root_item.child(ind, 1).text())
        ind = self.findIndexFromText("In-plane Rotation")
        ipr = float(root_item.child(ind, 1).text())
        ind = self.findIndexFromText("Bending Rm")
        Rm = root_item.child(ind, 1).text()
        RmStr = Rm if Rm == "inf" else Rm + "m"
        ind = self.findIndexFromText("Bending Rs")
        Rs = root_item.child(ind, 1).text()
        RsStr = Rs if Rs == "inf" else Rs + "m"
        energy = self.get_energy(root_item)
        thetaB = np.degrees(float(root_item.thetaB))

        units = self.get_units(root_item)
        convFactor = self.allUnits[units]
        xaxis = "dE" if units == 'eV' else "dtheta"

        theta = root_item.curves[0]

        lines = self.plot_lines[root_item.plot_index]
        names = self.allCurves.keys()
        outLines, outNames = [theta/convFactor], [f"{xaxis}({units})"]
        for line, name in zip(lines, names):
            if line.get_visible():
                outLines.append(line.get_ydata())
                outNames.append(name)
        what = "Transmittivity" if geometry.endswith("mitted") else \
            "Reflectivity"
        now = datetime.now()
        nowStr = now.strftime("%d/%m/%Y %H:%M:%S")
        header = \
            f"{what} calculated by xrtBentXtal on {nowStr}\n"\
            f"Crystal: {crystal}[{hkl}]\tThickness: {thck:.8g}mm\n"\
            f"Asymmetry: {asymmetry:.8g}°\tIn-plane rotation: {ipr:.8g}°\n"\
            f"Rm: {RmStr}\tRs: {RsStr}\n"\
            f"Energy: {energy}eV\tθ_B: {thetaB:.8g}°\n"\
            f"Geometry: {geometry}\n"\
            f"Backend: {root_item.backend}\n"
        header += "\t".join(outNames)
        title = f'{root_item.text()} {root_item.backend}'
        self.save_curve('xrtBentXtal', title, outLines, header, fmt='%#.12g')

    def resolve_backend(self, requested, geometry, rm, rs):
        if requested == 'pyTTE':
            return requested
        if np.isinf(rm) and np.isinf(rs):
            return 'Perfect crystal'
        if requested != 'auto':
            return requested
        if (geometry == 'Bragg transmitted' or
                'RK45 OpenCL FP32' not in self.allBackends):
            return 'pyTTE'
        if geometry.startswith('Laue') and self.isFP64:
            return 'RK45 OpenCL FP64'
        return 'RK45 OpenCL FP32'

    def calculate_amplitudes(self, crystal, geometry, hkl, thickness,
                             asymmetry, radius, energy, npoints, limits,
                             backendStr):
        """Synchronous angular scan for debugging."""
        if backendStr.startswith('xrtCL '):
            backendStr = backendStr.replace('xrtCL ', 'RK45 OpenCL ')
        backend = self.resolve_backend(backendStr, geometry, float(radius), np.inf)
        instance = getattr(rxtl, crystal)(hkl=parse_hkl(hkl), t=float(thickness),
                                         geom=geometry, useTT=backend in BACKENDS)
        if limits is None:
            limits = (-100e-6, 100e-6)
        offsets = np.linspace(limits[0], limits[-1], npoints)
        theta = offsets + instance.get_Bragg_angle(energy)
        alpha = np.radians(float(asymmetry))
        args = self.incidence(geometry, energy, theta, alpha)
        if backend in BACKENDS:
            scan = Scan(backend, instance, offsets, args,
                        dict(alphaAsym=alpha, Ry=float(radius)*1000.))
            amplitudes, _ = AmpCalculator().solve(scan)
        else:
            amplitudes = instance.get_amplitude(*args)
        return offsets, *amplitudes

    @staticmethod
    def incidence(geometry, energy, theta, phi):
        if geometry.startswith("B"):
            gamma0 = -np.sin(theta+phi)
            gammah = np.sin(theta-phi)
        else:
            gamma0 = -np.cos(theta+phi)
            gammah = -np.cos(theta-phi)
        return energy, gamma0, gammah, -np.sin(theta)

    def calculate_amps_in_thread(self, plot_item):
        ind = self.findIndexFromText("Crystal")
        crystal = plot_item.child(ind, 1).text()
        ind = self.findIndexFromText("Geometry")
        geometry = plot_item.child(ind, 1).text()
        ind = self.findIndexFromText("hkl")
        hkl = plot_item.child(ind, 1).text()
        ind = self.findIndexFromText("Thickness")
        thickness = plot_item.child(ind, 1).text()
        ind = self.findIndexFromText("Asymmetry")
        asymmetry = plot_item.child(ind, 1).text()
        ind = self.findIndexFromText("In-plane Rotation")
        ipr = plot_item.child(ind, 1).text()
        ind = self.findIndexFromText("Bending Rm")
        Rm = plot_item.child(ind, 1).text()
        ind = self.findIndexFromText("Bending Rs")
        Rs = plot_item.child(ind, 1).text()

        energy = self.get_energy(plot_item)

        npoints = self.get_scan_points(plot_item)
        units = self.get_units(plot_item)

        backendStr = self.get_backend(plot_item)
        plot_nr = plot_item.row()

        self.cancel(plot_item)
        Rm = float(Rm) or np.inf
        Rs = float(Rs) or np.inf
        backend = self.resolve_backend(backendStr, geometry, Rm, Rs)
        plot_item.backend = backend
        plot_item.elapsed = None
        plot_item.curves = None
        plot_item.fwhms = [None for _ in self.allCurves]
        for line in self.plot_lines[plot_item.plot_index]:
            line.set_data([], [])
            line.set_visible(False)
        self.add_legend()
        self.canvas.draw_idle()

        if backend in BACKENDS and geometry == 'Bragg transmitted':
            plot_item.status.setText('Requires pyTTE')
            self.statusUpdate.emit(('Select pyTTE for bent Bragg transmission', 100))
            return
        if backendStr == 'pyTTE':
            if not raise_warning(
                    "Long Processing Time",
                    "The selected calculation mode may take a significant "
                    "amount of time to complete."):
                plot_item.status.setText("Cancelled")
                self.statusUpdate.emit(("Calculation cancelled", 100))
                return
        elif (backendStr != 'auto' and backend.endswith('FP32') and
              geometry.startswith('Laue')):
            if not raise_warning("Limited precision",
                                 "Laue calculations can lose accuracy in FP32. "
                                 "Use FP64 when available."):
                plot_item.status.setText("Cancelled")
                self.statusUpdate.emit(("Calculation cancelled", 100))
                return

        hklList = parse_hkl(hkl)
        crystalClass = getattr(rxtl, crystal)
        crystalInstance = crystalClass(hkl=hklList, t=float(thickness),
                                       geom=geometry,
                                       useTT=backend in BACKENDS)

        theta0 = crystalInstance.get_Bragg_angle(energy)
        plot_item.thetaB = theta0
        plot_item.d = getattr(crystalInstance, 'd')
        phi = np.radians(float(asymmetry))
        ipr_rad = np.radians(float(ipr))

        if units == "eV":
            tLimits = self.get_scan_range(plot_item)
            limits = self.theta2e(tLimits, plot_item)
            xenergy = np.linspace(
                    min(limits), max(limits), npoints) + energy
            theta = theta0 * np.ones_like(xenergy)
            xaxis = xenergy - energy
        else:
            limits = self.get_scan_range(plot_item)
            xenergy = energy
            theta = np.linspace(
                    min(limits), max(limits), npoints) + theta0
            xaxis = theta - theta0

        args = self.incidence(geometry, xenergy, theta, phi)
        if backend in BACKENDS:
            bending = dict(alphaAsym=phi, inPlaneRotation=ipr_rad,
                           Ry=Rm*1000., Rx=Rs*1000.)
            scan = Scan(backend, crystalInstance, xaxis, args, bending)
            self.running[scan] = plot_item
            plot_item.scan = scan
            plot_item.status.setText('Calculating…')
            self.statusUpdate.emit((f'Calculating with {backend}', 0))
            self.request.emit(scan)
        elif backend == "pyTTE":
            plot_item.started = time.perf_counter()
            plot_item.status.setText('Calculating…')
            self.statusUpdate.emit(("Calculating on CPU", 0))
            plot_item.curves = copy.copy((xaxis,
                                         np.zeros(len(theta),
                                                  dtype=np.complex128),
                                         np.zeros(len(theta),
                                                  dtype=np.complex128)))
            plot_item.curProgress = 0
            geotag = 0 if geometry.startswith('B') else np.pi*0.5
            ttx = TTcrystal(crystal=crystal, hkl=crystalInstance.hkl,
                            thickness=Quantity(float(thickness), 'mm'),
                            debye_waller=1, xrt_crystal=crystalInstance,
                            Rx=Quantity(float(Rm), 'm'),
                            Ry=Quantity(float(Rs), 'm'),
                            asymmetry=Quantity(phi+geotag, 'rad'),
                            in_plane_rotation=Quantity(ipr_rad, 'rad'))
            if units == 'eV':
                tts = TTscan(constant=Quantity(theta0, 'rad'),
                             scan=Quantity(xaxis, 'eV'),
                             polarization='sigma')
            else:
                tts = TTscan(constant=Quantity(energy, 'eV'),
                             scan=Quantity(xaxis, 'rad'),
                             polarization='sigma')
            isRefl = geometry.endswith("flected")
            amps_calculator = TakagiTaupin(ttx, tts)
            integrationParams = amps_calculator.prepare_arrays()

            progress_queue = multiprocessing.Manager().Queue()
            pool = multiprocessing.Pool(processes=self.proc_nr)
            timer = qt.QTimer(self)
            self.poolsDict[plot_item.plot_index] = pool, timer
            a0i = 8 if units == 'eV' else 6
            for step in range(npoints):
                args = integrationParams[:a0i]
                args += [vec_arg[step] for vec_arg in integrationParams[a0i:]]
                args += [isRefl, step, plot_nr]

                pool.apply_async(run_calculation, args=(args, progress_queue))
            timer.timeout.connect(
                partial(self.check_progress, plot_item, progress_queue))
            timer.start(200)
        else:
            try:
                ampS, ampP = crystalInstance.get_amplitude(*args)
            except ValueError as e:
                print(e)
                ampS = np.zeros_like(theta)
                ampP = ampS
            plot_item.status.setText(backend)
            self.statusUpdate.emit(("Ready", 100))
            self.on_calculation_result(
                    (xaxis, ampS, ampP, plot_nr))

    def cancel(self, item):
        if item.scan is not None:
            item.scan.cancelled.set()
            self.running.pop(item.scan, None)
            item.scan = None
        cpu = self.poolsDict.pop(item.plot_index, None)
        if cpu:
            pool, timer = cpu
            timer.stop()
            timer.deleteLater()
            pool.terminate()

    def completed(self, item, elapsed):
        item.elapsed = elapsed
        item.status.setText(f'{elapsed:.3f} s · {item.backend.replace(" OpenCL", "")}')
        self.statusUpdate.emit((f'{item.backend} completed in {elapsed:.3f} s', 100))

    @qt.Slot(object, tuple)
    def scan_progress(self, scan, status):
        if scan in self.running:
            self.statusUpdate.emit(status)

    @qt.Slot(object, object, float)
    def receive(self, scan, amplitudes, elapsed):
        item = self.running.pop(scan, None)
        if item is not None:
            item.scan = None
            self.on_calculation_result((scan.xaxis, *amplitudes, item.row()))
            self.completed(item, elapsed)

    @qt.Slot(object, str)
    def failed(self, scan, error):
        item = self.running.pop(scan, None)
        if item is not None:
            item.scan = None
            item.status.setText('Calculation failed')
            self.statusUpdate.emit((error, 100))

    def check_progress(self, plot_item, progress_queue):
        if progress_queue.empty():
            return
        theta, curS, curP = plot_item.curves
        while not progress_queue.empty():
            xp, aS, aP, _ = progress_queue.get()
            plot_item.curProgress += 1
            curS[xp] = aS
            curP[xp] = aP
        self.on_calculation_result((theta, curS, curP, plot_item.row()))
        if plot_item.curProgress >= len(theta):
            pool, timer = self.poolsDict.pop(plot_item.plot_index)
            timer.stop()
            timer.deleteLater()
            pool.close()
            self.completed(plot_item, time.perf_counter()-plot_item.started)
        else:
            self.statusUpdate.emit(("Calculating on CPU",
                                    100*plot_item.curProgress/len(theta)))

    def closeEvent(self, event):
        for row in range(self.model.rowCount()):
            self.cancel(self.model.item(row))
        self.worker_thread.quit()
        self.worker_thread.wait()
        super().closeEvent(event)

    def parse_limits(self, limstr):
        return np.array([float(pp) for pp in limstr.split(',')])

    def on_calculation_result(self, res_tuple):
        theta, curS, curP, plot_nr = res_tuple
        curS2 = abs(curS)**2
        curP2 = abs(curP)**2

        plot_item = self.model.item(plot_nr)
        plot_item.curves = copy.copy((theta, curS, curP))
        convFactor = self.allUnits[self.get_units(plot_item)]
        curveTypes = self.get_curve_types(plot_item)
        lines = self.plot_lines[plot_item.plot_index]

        fwhms = []
        for curveType, line, label in zip(curveTypes, lines, self.allCurves):
            line.set_xdata(theta/convFactor)
            if label == 'σ':
                ydata = curS2
            elif label == 'π':
                ydata = curP2
            elif label == 'σ*σ':
                ydata = np.convolve(curS2, curS2, 'same') / curS2.sum()
            elif label == 'π*π':
                ydata = np.convolve(curP2, curP2, 'same') / curP2.sum()
            elif label == 'Δφ':
                ydata = np.angle(curS * curP.conj())

            if label != 'Δφ':
                fwhm = self.get_fwhm(theta, ydata)
            else:
                fwhm = None
            fwhms.append(fwhm)

            line.set_ydata(ydata)
            line.set_visible(curveType)
        plot_item.fwhms = fwhms
        self.axes.set_xlim(min(theta)/convFactor, max(theta)/convFactor)

        self.rescale_axes()
        self.update_thetaB(plot_item)
        self.update_legend(plot_item)
        self.canvas.draw()

    def on_item_clicked(self, index):
        while index.parent().isValid():
            index = index.parent()  # of plot_item
        plot_item = self.model.item(index.row())
        if hasattr(plot_item, 'thetaB'):
            self.update_thetaB(plot_item)
        self.canvas.draw()

    def update_all_units(self, new_units):
        for index in range(self.model.rowCount()):
            plot_item = self.model.item(index)
            units_item = self.get_units_item(plot_item)
            units_combo = self.tree_view.indexWidget(units_item.index())

            if units_combo.currentText() != new_units:
                units_combo.setCurrentText(new_units)

    def update_legend(self, item):
        units = self.get_units(item)
        unit = self.allUnitsStr[units]
        space = '' if unit == '°' else ' '
        title = item.text()
        if item.backend and item.backend != 'Perfect crystal':
            title += f' · {item.backend}'
        for line, label, fwhm in zip(self.plot_lines[item.plot_index],
                                     self.allCurves, item.fwhms):
            width = '' if fwhm is None else (
                f': {fwhm/self.allUnits[units]:#.3g}{space}{unit}')
            line.set_label(f'{title} {label}{width}')
        self.add_legend()

    def update_thetaB(self, item):
        ind = self.findIndexFromText("Separator Plot")
        modelIndex = self.model.indexFromItem(item.child(ind, 1))
        self.tree_view.indexWidget(modelIndex).setText(
            '&nbsp;θ<sub>B</sub> = {0:.3f}°'.format(np.degrees(item.thetaB)))


class AmpCalculator(qt.QObject):
    """Run array solvers serially and reuse each precision's OpenCL runner."""
    progress = qt.Signal(object, tuple)
    result = qt.Signal(object, object, float)
    failed = qt.Signal(object, str)

    def __init__(self):
        super().__init__()
        self.contexts = {}

    def context(self, precision):
        if precision in self.contexts:
            return self.contexts[precision]
        ucl = mcl.XRT_CL('materials.cl', precisionOpenCL=precision,
                         targetOpenCL=targetOpenCL)
        if not (ucl.useZMQ or ucl.cl_program):
            raise RuntimeError(ucl.lastOpenCLError or 'OpenCL unavailable')
        self.contexts[np.dtype(ucl.cl_precisionF).name] = ucl
        return ucl

    def solve(self, scan):
        method, precision = BACKENDS[scan.backend]
        kwargs = dict(scan.bending)
        if precision:
            kwargs['ucl'] = self.context(precision)
            kwargs['signal'] = SimpleNamespace(emit=partial(self.progress.emit, scan))
        if method == 'get_amplitude_pytte':
            kwargs['autoLimits'] = False
        solver = getattr(scan.crystal, method)
        start = time.perf_counter()
        amplitudes = solver(*scan.args, **kwargs)
        return amplitudes, time.perf_counter()-start

    @qt.Slot(object)
    def calculate(self, scan):
        if scan.cancelled.is_set():
            return
        try:
            amplitudes, elapsed = self.solve(scan)
            if not np.isfinite(amplitudes).all():
                raise ValueError('The solver returned nonfinite amplitudes.')
        except Exception as error:
            self.failed.emit(scan, str(error))
        else:
            self.result.emit(scan, amplitudes, elapsed)


#class StateButtons(qt.QFrame):
#    statesActive = qt.Signal(list)
#
#    def __init__(self, parent, names, active=None):
#        """
#        *names*: a list of any objects that will be displayed as str(object),
#
#        *active*: a subset of names that will be displayed as checked,
#
#        The signal *statesActive* is emitted on pressing a button. It sends a
#        list of selected names, as a subset of *names*.
#        """
#
#        super().__init__(parent)
#        self.names = names
#        self.buttons = []
#        layout = qt.QHBoxLayout()
#        styleSheet = """
#        QPushButton {
#            border-style: outset;
#            border-width: 2px;
#            border-radius: 5px;
#            border-color: lightsalmon;}
#        QPushButton:checked {
#            border-style: inset;
#            border-width: 2px;
#            border-radius: 5px;
#            border-color: lightgreen;}
#        QPushButton:hover {
#            border-style: solid;
#            border-width: 2px;
#            border-radius: 5px;
#            border-color: lightblue;}
#        """
#        for name in names:
#            strName = str(name)
#            but = qt.QPushButton(strName)
#            but.setCheckable(True)
#
#            bbox = but.fontMetrics().boundingRect(strName)
#            but.setFixedSize(bbox.width()+12, bbox.height()+4)
#            # but.setToolTip("go to the key frame")
#            but.clicked.connect(self.buttonClicked)
#            but.setStyleSheet(styleSheet)
#
#            self.buttons.append(but)
#            layout.addWidget(but)
#        self.setLayout(layout)
#
#        self.setActive(active)
#
#    def getActive(self):
#        return [name for (button, name) in
#                zip(self.buttons, self.names) if button.isChecked()]
#
#    def setActive(self, active):
#        if not isinstance(active, (list, tuple)):
#            return
#        for button, name in zip(self.buttons, self.names):
#            button.setChecked(name in active)
#
#    def buttonClicked(self, checked):
#        self.statesActive.emit(self.getActive())


if __name__ == '__main__':
    app = qt.QApplication(sys.argv)
    main_widget = PlotWidget()
    main_widget.setWindowTitle("xrt Crystal reflectivity calculator")
    main_widget.show()
    sys.exit(app.exec_())

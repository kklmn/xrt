#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""xrtReflectivity — compare reflected and transmitted beams.

Each configuration calculates one output beam. Clone it to compare another
beam, material or solver on the same axes. Only edits that affect a calculation
restart it. Edit values in the tree and double-click a title to rename it.

Enter an element, a preset name or a formula such as Ca(OH)2. Check the
density in g/cm³ for deposited films. A plate transmits through both faces
with absorption and no return from the rear face. Reflection uses the front
surface or stack. A mirror has no rear face.

Multilayers share the same top and bottom layers, thicknesses and pair count
across mirrors, plates and grating ridges. The bottom layer touches the
substrate. Gratings use sharp interfaces and the selected groove preset.
With the optional wgpu package installed, bulk, coated and multilayer mirrors
and plates can run Fresnel calculations on the default WebGPU adapter.
Reduced laminar and blazed reflection also support wgpu on an infinite base.
Zone plates and multilayer gratings support wgpu for both output beams.

Angles are measured from the surface. Bragg offsets refer to the lattice
planes at the reference energy. Whole zone plates use the illuminated
annulus at normal incidence. The radius scan uses r/R on the plate.

Set a finite bending radius to compare the reduced crystal solver on
NumPy, OpenCL or wgpu with pyTTE or RK45. Bent Bragg transmission uses pyTTE.
Flat crystals use the perfect-crystal solution.
"""
import sys
from copy import copy
from pathlib import Path
from threading import Event

import numpy as np

if __name__ == '__main__' and not globals().get('__package__'):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from xrt.backends.raycing import materials as rm
from xrt.backends.raycing.materials import crystals
from xrt.backends.raycing.physconsts import CH
from xrt.gui import xrtGrating as gr
from xrt.gui.commons import qt
from xrt.gui.commons.crystalscan import direction_cosines, parse_hkl, prepare_tt
from xrt.gui.commons.opticalmaterials import (
    CATALOGUE, DENSITY, density, medium, plate_transmission)


ENERGY = 'Photon energy'
ANGLE = 'Grazing angle'
WAVELENGTH = 'Wavelength'
DTHETA = 'Bragg angle offset'
DE = 'Bragg energy offset'
RADIUS = gr.RADIUS
ANGLE_UNITS = {'°': np.pi/180, 'mrad': 1e-3, 'µrad': 1e-6, 'arcsec': np.pi/648000}
UNITS = {
    ENERGY: {'eV': 1., 'keV': 1e3},
    ANGLE: ANGLE_UNITS,
    WAVELENGTH: {'nm': 10., 'Å': 1.},
    DTHETA: {'µrad': 1e-6, **ANGLE_UNITS},
    DE: {'eV': 1., 'meV': 1e-3},
    RADIUS: {'': 1.},
}
LIMITS = {ENERGY: '100, 1000', ANGLE: '0.1, 5', WAVELENGTH: '1, 10',
          DTHETA: '-80, 120', DE: '-2, 2', RADIUS: '0, 1'}
TABLES = ['Chantler total', 'Chantler', 'Henke', 'BrCo']
DIFFRACTIVE = ('Grating', 'Zone plate')


def convert_limits(text, factor):
    if factor == 1:
        return text
    try:
        limits = gr.scan_limits(text)
    except ValueError:
        return text
    return ', '.join(f'{value*factor:.12g}' for value in limits)


def positive(values, key, zero=False):
    x = float(values[key])
    if not np.isfinite(x) or x < 0 or (not zero and not x):
        raise ValueError(f'{key} must be finite and ' +
                         ('nonnegative.' if zero else 'positive.'))
    return x


class Scan(gr.Scan):
    """One immutable set of inputs. The shared scan worker owns the material."""

    def __init__(self, values, axis, curves):
        self.optic = values['Optical element']
        self.structure = values['Structure']
        limits = gr.scan_limits(values['Scan range'])
        count = int(values['Scan points'])
        if count < 2:
            raise ValueError('Use at least two scan points.')
        scale = UNITS[axis][values['Units']]
        x = np.linspace(*limits, count)
        physical = x*scale
        if axis == WAVELENGTH:
            if physical[0] <= 0:
                raise ValueError('Wavelength must be positive.')
            physical = CH/physical
        pols = ('s', 'p') if 'η' in curves or 'Δφ' in curves else tuple(curves)
        if self.optic in DIFFRACTIVE:
            if self.optic == 'Zone plate' and self.structure == 'Multilayer':
                raise ValueError('Choose Bulk or Coated for a zone plate.')
            # Let the grating calculator prepare orders, cutoff geometry,
            # quadrature and the polarization-dependent result buffers.
            native = {ANGLE: gr.ANGLE, RADIUS: RADIUS}.get(axis, gr.ENERGY)
            coords = np.degrees(physical) if axis == ANGLE else physical
            v = dict(values)
            v['Scan range'] = ', '.join(str(float(i)) for i in sorted(coords[[0, -1]]))
            super().__init__(v, native, pols)
            if axis == WAVELENGTH:
                self.energy = physical
        else:
            self.orders = (None,)
            self.fixed_cff = self.whole = False
            self.cancelled = Event()
            self.elapsed = None
            self.polarization = pols
            self.done = np.zeros(count, bool)
            self.data = {pol: np.empty((1, count), complex) for pol in pols}
            if axis in (ENERGY, WAVELENGTH):
                self.energy = physical
            else:
                self.energy = np.full_like(x, positive(values, gr.ENERGY))
                if axis == DE:
                    self.energy += physical
            if not np.all(self.energy > 0):
                raise ValueError('Energy must be positive.')
            if axis == ANGLE:
                self.grazing = physical
            elif self.optic != 'Crystal':
                self.grazing = np.full_like(x, np.deg2rad(float(values[gr.ANGLE])))
            if hasattr(self, 'grazing'):
                if not np.all((self.grazing > 0) & (self.grazing <= np.pi/2)):
                    raise ValueError('Grazing angle must be above 0° and at most 90°.')
                self.normal = np.sin(self.grazing)
            if self.optic == 'Plate' and values['Output beam'] == 'Transmitted':
                self.thickness = positive(values, 'Thickness (mm)')
        self.axis, self.x, self.values = axis, x, values
        self.scale = scale

    def medium(self, field, kind='mirror'):
        v = self.values
        return medium(v[field], v[DENSITY[field]], v['Table'], kind)

    def stack(self, field):
        return gr.parse_stack(self.values[field],
                              lambda name: medium(name, table=self.values['Table']))

    def material(self):
        v = self.values
        if self.optic in DIFFRACTIVE:
            return super().material()
        if self.optic == 'Crystal':
            return self.crystal()
        geom = v['Output beam'].lower()
        if self.structure == 'Bulk':
            return self.medium('Substrate', 'plate' if geom == 'transmitted' else 'mirror')
        common = dict(substrate=self.medium('Substrate'), geom=geom,
                      substThickness=self.thickness*1e7 if geom == 'transmitted' else np.inf)
        if self.structure == 'Coated':
            return rm.Coated(
                coating=self.medium('Coating'), cThickness=10*positive(v, 'Coating (nm)'),
                surfaceRoughness=10*positive(v, 'RMS roughness (nm)', True),
                substRoughness=10*positive(v, 'Substrate RMS (nm)', True), **common)
        return self.multilayer(**common)

    def multilayer(self, **common):
        v = self.values
        layers = self.bilayer(int(v['Pairs']))
        if self.optic != 'Grating':
            return rm.Multilayer(idThickness=10*positive(v, 'Interface RMS (nm)', True),
                                 **layers, **common)
        preset = v['Stack preset'].lower()
        if preset == 'custom':
            common['groove'] = self.stack('Groove stack (nm)')
            if v['Groove repeats'].lower() != 'auto':
                common['grooveRepeats'] = int(v['Groove repeats'])
        return rm.MultilayerGrating(preset=preset, **layers, **common)

    def crystal(self):
        v = self.values
        hkl = parse_hkl(v['hkl'])
        if not any(hkl):
            raise ValueError('Enter three Miller indices, e.g. 1, 1, 1.')
        geom = v['Diffraction'] + ' ' + v['Output beam'].lower()
        self.phi = np.deg2rad(float(v['Asymmetry (°)']))
        self.rotation = np.deg2rad(float(v.get('Rotation (°)', 0)))
        self.rm, self.rs = (float(v[key]) for key in ('Bending Rm (m)', 'Bending Rs (m)'))
        if any(np.isnan(r) or r == 0 for r in (self.rm, self.rs)):
            raise ValueError('Enter nonzero radii or inf for a flat direction.')
        self.bent = np.isfinite(self.rm) or np.isfinite(self.rs)
        device = v.get('Backend', 'NumPy') != 'NumPy'
        crystal = getattr(crystals, v['Crystal'])(
            hkl=hkl, geom=geom, t=positive(v, 'Thickness (mm)'),
            table=v['Table'], useTT=self.bent)
        if self.axis in (DE, DTHETA):
            reference = float(v[gr.ENERGY])
            if reference < crystal.get_backscattering_energy():
                raise ValueError('Reference energy is below the backscattering limit.')
            theta = np.full_like(self.x, crystal.get_Bragg_angle(reference))
            if self.axis == DTHETA:
                theta += self.x*self.scale
        else:
            if self.axis == ANGLE:
                grazing = self.grazing
            elif v[gr.ANGLE].lower() == 'auto':
                middle = (self.energy[0]+self.energy[-1])/2
                if middle < crystal.get_backscattering_energy():
                    raise ValueError('Scan center is below the backscattering limit.')
                grazing = crystal.get_Bragg_angle(middle) + self.phi
                if geom.startswith('Laue'):
                    grazing = np.pi/2 - grazing
            else:
                grazing = np.deg2rad(float(v[gr.ANGLE]))
            theta = np.broadcast_to(
                (grazing if geom.startswith('Bragg') else np.pi/2-grazing)-self.phi,
                self.x.shape)
        self.directions = direction_cosines(geom, theta, self.phi)
        if (not np.all((theta > 0) & (theta <= np.pi/2))
                or not np.all(self.directions[0] < 0)):
            raise ValueError('Check incidence and asymmetry for this crystal geometry.')
        self.reduced = v.get('Solver') == 'Reduced'
        if self.bent and (self.reduced or device):
            if geom == 'Bragg transmitted':
                raise ValueError('Bent Bragg transmission requires pyTTE.')
            # The material API takes meridional Ry and sagittal Rx in mm.
            self.bending = dict(alphaAsym=self.phi, inPlaneRotation=self.rotation,
                                Ry=self.rm*1e3, Rx=self.rs*1e3)
        elif self.bent:
            # pyTTE takes a scan relative to the Bragg condition.
            self.by_energy = self.axis in (ENERGY, WAVELENGTH, DE)
            if self.by_energy:
                constant, unit = float(theta[0]), 'eV'
                offsets = self.energy - CH/(2*crystal.d*np.sin(constant))
            else:
                constant, unit = float(self.energy[0]), 'rad'
                offsets = theta - crystal.get_Bragg_angle(constant)
            self.params = prepare_tt(v['Crystal'], crystal, self.phi, self.rotation,
                                     self.rm, self.rs, constant, offsets, unit)
        return crystal

    def crystal_fields(self, crystal, ucl, indices):
        args = [self.energy[indices]] + [a[indices] for a in self.directions]
        if not self.bent:
            return crystal.get_amplitude(*args)
        if self.reduced:
            if ucl is None:
                return crystal.get_amplitude_pytte_numpy(*args, **self.bending)
            if self.values['Backend'] == WGPU:
                return crystal.get_amplitude_pytte_wgpu(*args, ucl=ucl, **self.bending)
            return crystal.get_amplitude_pytte_opencl(*args, ucl=ucl, **self.bending)
        if ucl is not None:
            return crystal.get_amplitude_pytte(
                *args, autoLimits=False, ucl=ucl, **self.bending)
        from xrt.backends.raycing.pyTTE_x.pyTTE_rkpy_qt import CalculateAmplitudes
        split = 8 if self.by_energy else 6
        reflected = crystal.geom.endswith('reflected')
        result = np.empty((2, len(indices)), complex)
        for j, i in enumerate(indices):
            if self.cancelled.is_set():
                return np.zeros_like(result)
            params = self.params[:split] + [arg[i] for arg in self.params[split:]]
            _, s, p, _ = CalculateAmplitudes(*params, reflected, i, 0).run()
            result[:, j] = np.asarray(s).item(), np.asarray(p).item()
        return result

    def evaluate(self, material, ucl, indices):
        if self.optic in DIFFRACTIVE:
            return super().evaluate(material, ucl, indices)
        if self.optic == 'Crystal':
            fields = self.crystal_fields(material, ucl, indices)
        else:
            energy, normal = self.energy[indices], self.normal[indices]
            if self.structure != 'Bulk':
                fields = material.get_amplitude(energy, normal, ucl=ucl, singlePass=True)
            elif self.values['Output beam'] == 'Transmitted':
                fields = plate_transmission(material, energy, normal, self.thickness,
                                            ucl=ucl)
            else:
                fields = material.get_amplitude(energy, normal, ucl=ucl)[:2]
        return {pol: field[None, :] for pol, field in zip(('s', 'p'), fields)
                if pol in self.polarization}

    def curve(self, i, name):
        if name == 'η' and not self.whole:
            return sum(abs(self.data[p][i, self.done])**2 for p in ('s', 'p'))/2
        return super().curve(i, name)


# Keep the diffraction controls and defaults in sync with xrtGrating.
_GRATING = {field[0]: field for field in gr.PlotWidget.fields}
_MEDIA = sorted(set(CATALOGUE) | {'Ni2O3'}, key=str.casefold)
WGPU = gr.WGPU


def material_fields(key, name):
    return [(key, name, _MEDIA), (DENSITY[key], density(name))]


class PlotWidget(gr.PlotWidget):
    app_name = 'xrtReflectivity'
    scan_class = Scan
    fields = [
        ('Material',),
        ('Structure', 'Bulk', ['Bulk', 'Coated', 'Multilayer', 'Crystal']),
        *material_fields('Substrate', 'Si'),
        *material_fields('Coating', 'Au'),
        _GRATING['Coating (nm)'],
        _GRATING['RMS roughness (nm)'],
        ('Substrate RMS (nm)', '0'),
        *material_fields('Top layer', _GRATING['Top layer'][1]),
        _GRATING['Top thickness (nm)'],
        *material_fields('Bottom layer', _GRATING['Bottom layer'][1]),
        _GRATING['Bottom thickness (nm)'], ('Pairs', '50'),
        ('Interface RMS (nm)', '0'),
        *material_fields('Zone material', 'Au'),
        *material_fields('Support', 'Si'),
        ('Crystal', 'Si', list(crystals.__all__)),
        ('hkl', '1, 1, 1'),
        ('Table', 'Chantler total', TABLES),
        ('Optic',),
        ('Optical element', 'Mirror', ['Mirror', 'Plate', 'Grating', 'Zone plate', 'Crystal']),
        ('Profile', 'Laminar', ['Laminar', 'Blazed']),
        _GRATING['Stack preset'], _GRATING['Groove stack (nm)'],
        ('Groove repeats', 'auto'),
        _GRATING['Calculation mode'],
        ('Diffraction', 'Bragg', ['Bragg', 'Laue']),
        _GRATING['Output beam'],
        ('Thickness (mm)', '0.1'),
        ('Asymmetry (°)', '0'), ('Rotation (°)', '0'),
        ('Bending Rm (m)', 'inf'), ('Bending Rs (m)', 'inf'),
        *[_GRATING[key] for key in (
            'Base (nm)', 'Lines/mm', 'Depth (nm)', 'Land / period',
            'Blaze (°)', 'Antiblaze (°)', 'Zone height (nm)', 'Local period (nm)',
            'Outer zone width (nm)', 'Zone / period', 'Central stop / diameter',
            'Support (nm)')],
        ('Scan',),
        ('Scan mode', 'Fixed angle', ['Fixed angle', gr.FIXED_CFF]),
        (gr.ANGLE, '2'), (gr.ENERGY, '9000'),
        _GRATING['Cff'], _GRATING['Cff order'],
        ('Scan range', LIMITS[ENERGY]), _GRATING['Scan points'], _GRATING['Orders'],
        ('Calculation',),
        *[_GRATING[key] for key in ('Solver', 'Basis', 'Zone solver', 'RK45 tolerance',
                                    'Fourier truncation', 'Radial points')],
        _GRATING['Backend'],
        _GRATING['OpenCL target'],
        ('Plot',),
        _GRATING['Curve Color'], ('Curves', ['s', 'p'], gr.CURVES),
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle('xrt Reflectivity calculator')
        self.resize(1240, 810)
        self.mainSplitter.setSizes([785, 455])
        # Include names of fields hidden in the initial mirror configuration.
        metrics = self.tree_view.fontMetrics()
        width = max(metrics.boundingRect(key).width() for key, *_ in self.fields)
        self.tree_view.setColumnWidth(0, width + 2*self.tree_view.indentation() + 14)

    def about(self):
        qt.QMessageBox.about(self, self.app_name, __doc__)

    def setup_axis(self, layout):
        self.axis.addItems(list(UNITS))
        self.units = qt.QComboBox()
        self.units.addItems(list(UNITS[ENERGY]))
        self.saved_units = {name: next(iter(scales)) for name, scales in UNITS.items()}
        self.axis.currentTextChanged.connect(self.set_axis)
        self.units.currentTextChanged.connect(self.set_units)
        layout.addWidget(self.axis, 1)
        layout.addWidget(self.units)
        self.axes.set_xlabel(gr.ENERGY)

    def widget(self, root, key):
        return self.tree_view.indexWidget(root.values[key].index())

    def limits(self, axis, text):
        scales = UNITS[axis]
        return convert_limits(text, next(iter(scales.values()))/scales[self.saved_units[axis]])

    def add_plot(self, checked=False, source=None):
        self.number += 1
        used = {r.values['Curve Color'].text() for r in self.roots()}
        color = next((c for c in self.allColors if c not in used),
                     self.allColors[(self.number-1) % len(self.allColors)])
        root = qt.QStandardItem()
        root.number = self.number
        root.cloned = source is not None
        root.status = qt.QStandardItem()
        root.status.setEditable(False)
        self.model.appendRow([root, root.status])
        root.averaging = source.averaging if source is not None else False
        if root.averaging:
            root.local_curves = source.local_curves.copy()
        root.error = ''
        root.scan = None
        root.ranges = (source.ranges.copy() if source is not None else
                       {k: self.limits(k, v) for k, v in LIMITS.items()})
        root.defaults = dict(source.defaults) if source is not None else {}
        axis = self.axis.currentText()
        if source is not None and source.scan and source.scan.done.all():
            root.scan = source.scan
            root.status.setText('Ready')
        values = {}
        root.headers = {}
        for key, *spec in self.fields:
            if not spec:
                self.add_parameter(root, 'Separator', key, '#dddddd')
                cell = root.child(root.rowCount()-1, 1)
                root.headers[key] = self.tree_view.indexWidget(cell.index())
                continue
            value, *choices = spec
            if key == 'Scan mode':
                value = 'Fixed energy' if axis == ANGLE else 'Fixed angle'
                choices = [[value, gr.FIXED_CFF]]
            if source is not None:
                value = (self.widget(source, key).getActive() if key == 'Curves'
                         else source.values[key].text())
                if key == 'Solver':
                    menu = self.widget(source, key)
                    choices = [[menu.itemText(i) for i in range(menu.count())]]
            elif key == 'Scan range':
                value = root.ranges[axis]
            if key == 'Curve Color':
                value = color
            values[key] = self.add_parameter(
                root, key, value, *choices, editable=key in DENSITY or key == 'OpenCL target')
        root.scan_summary = root.headers['Scan']
        root.optic = values['Optical element'].text()
        root.zone_plate = root.optic == 'Zone plate'
        root.auto_name = self.default_name(root, values)
        root.setText(source.text() + ' copy' if source is not None and
                     source.text() != source.auto_name else root.auto_name)
        root.values = values
        self.plot_lines[self.number] = []
        for key in DENSITY:
            menu = self.widget(root, key)
            menu.setInsertPolicy(qt.QComboBox.NoInsert)
            menu.completer().setCaseSensitivity(qt.Qt.CaseSensitive)
            menu.currentIndexChanged.connect(
                lambda index, m=menu, item=values[key]:
                item.setText(m.itemText(index)) if index >= 0 else None)
            menu.setToolTip('Select a preset or enter a formula. Check the density below.')
        self.widget(root, 'OpenCL target').setToolTip('Local device or ZMQ host:port.')
        self.widget(root, 'Zone solver').setToolTip(gr.ZONE_SOLVER_TIP)
        self.widget(root, 'Output beam').setToolTip(
            'One beam per curve. Clone the configuration to compare both beams. '
            'Transmission through a mirror changes the optic to a finite plate.')
        for key, tip in {
                'Thickness (mm)': 'Normal thickness. A plate includes both interfaces and absorption.',
                'Base (nm)': 'Substrate below the grooves. Auto means inf in reflection or 0 in transmission.',
                'Outer zone width (nm)': 'Half the rim period.',
                'Central stop / diameter': 'Stop diameter divided by full plate diameter.',
                'Local period (nm)': 'Width of a material zone plus a gap.',
                'Radial points': 'Gauss–Legendre points in squared radius.',
                'Pairs': 'Number of top/bottom layer pairs, including on grating ridges.',
                'Groove stack (nm)': 'Bottom to top. Use vacuum for gaps or None for an empty stack.',
                'Groove repeats': 'Auto follows the number of pairs on the ridge.',
                'Orders': 'Comma-separated integers, e.g. 0, -1, -2.',
                'Cff order': 'Reference order for fixed cff. Use a negative order for cff > 1.',
                gr.ANGLE: 'Measured from the surface. For crystals, auto centers the Bragg condition.',
                'Bending Rm (m)': 'Meridional radius, inf for flat.',
                'Bending Rs (m)': 'Sagittal radius, inf for flat.',
        }.items():
            values[key].setToolTip(tip)
        buttons = self.widget(root, 'Curves')
        buttons.layout().setContentsMargins(0, 3, 0, 3)
        for button in buttons.buttons:
            button.setFixedWidth(max(36, button.width()))
        buttons.buttons[-1].setToolTip('Mean efficiency for unpolarized incident light')
        values['Curves'].setSizeHint(buttons.sizeHint())
        self.tree_view.expand(root.index())
        self.tree_view.setCurrentIndex(root.index())
        self.tree_view.scrollTo(root.index(), qt.QAbstractItemView.PositionAtTop)
        if source is None and axis in (RADIUS, DE, DTHETA):
            self.widget(root, 'Optical element').setCurrentText(
                'Zone plate' if axis == RADIUS else 'Crystal')
        else:
            self.recalculate(root)

    def default_name(self, root, values):
        v = {k: item.text() for k, item in values.items()}
        name = v['Substrate']
        if root.optic == 'Crystal':
            name = v['Crystal'] + '(' + v['hkl'].replace(', ', '') + ')'
        elif root.optic == 'Zone plate':
            name = v['Zone material']
        elif v['Structure'] == 'Coated':
            name = v['Coating'] + '/' + name
        elif v['Structure'] == 'Multilayer':
            name = v['Top layer'] + '/' + v['Bottom layer']
        optic = v['Diffraction'] if root.optic == 'Crystal' else root.optic.lower()
        return '{} · {} · {} {}'.format(root.number, v['Output beam'][0], name, optic)

    def update_radius_axis(self):
        # On a specialized axis, Add curve creates the corresponding optic.
        pass

    def inactive_reason(self, root, axis):
        if axis == RADIUS and not root.zone_plate:
            return 'Zone plates only'
        if axis in (DE, DTHETA) and root.optic != 'Crystal':
            return 'Crystals only'

    def set_axis(self, axis):
        with qt.QSignalBlocker(self.units):
            self.units.clear()
            self.units.addItems(list(UNITS[axis]))
            self.units.setCurrentText(self.saved_units[axis])
            self.units.setVisible(axis != RADIUS)
        self.set_units(self.saved_units[axis])

    def set_units(self, unit):
        axis = self.axis.currentText()
        factor = UNITS[axis][self.saved_units[axis]]/UNITS[axis][unit]
        self.saved_units[axis] = unit
        self.axes.set_xlabel(f'{axis} ({unit})' if unit else axis)
        for root in self.roots():
            if factor != 1:
                root.ranges[axis] = convert_limits(root.ranges[axis], factor)
                if axis in (ENERGY, ANGLE):
                    for key, defaults in root.defaults.items():
                        updated = list(defaults)
                        index = -2 if axis == ENERGY else -1
                        updated[index] = convert_limits(updated[index], factor)
                        root.defaults[key] = tuple(updated)
            elif root.scan and root.scan.fixed_cff:
                other = ANGLE if root.scan.other_axis == gr.ANGLE else ENERGY
                root.ranges[other] = self.limits(other, root.scan.converted_range(''))
            with qt.QSignalBlocker(self.model):
                self.widget(root, 'Scan mode').setItemText(
                    0, 'Fixed energy' if axis == ANGLE else 'Fixed angle')
                root.values['Scan range'].setText(root.ranges[axis])
            if factor != 1 and root.scan and root.scan.done.all():
                # Clones share immutable results. Rescale only the display coordinate.
                root.scan = copy(root.scan)
                root.scan.x = root.scan.x * factor
                root.scan.scale = UNITS[axis][unit]
                root.scan.values = self.settings(root)
            self.recalculate(root)
        self.canvas.draw_idle()

    def switch_optic(self, root, name):
        f = root.values
        optic = self.widget(root, 'Optical element')
        structure = self.widget(root, 'Structure')
        beam = self.widget(root, 'Output beam')
        if name == 'Structure':
            if structure.currentText() == 'Crystal':
                optic.setCurrentText('Crystal')
            elif root.optic == 'Crystal':
                optic.setCurrentText('Mirror')
        elif name == 'Optical element':
            if optic.currentText() == 'Crystal':
                structure.setCurrentText('Crystal')
            elif structure.currentText() == 'Crystal':
                structure.setCurrentText('Bulk')
        elif name == 'Output beam' and root.optic == 'Mirror' and beam.currentText() == 'Transmitted':
            optic.setCurrentText('Plate')
        current = optic.currentText()
        if root.optic == current:
            return
        if (structure.currentText() == 'Multilayer' and
                {root.optic, current} == {'Mirror', 'Grating'}):
            # Compare the same stack under the same illumination.
            root.optic = current
            beam.setCurrentText('Reflected')
            return
        if {root.optic, current} == {'Mirror', 'Plate'} and (
                name == 'Output beam' or root.cloned):
            # Keep the incident beam when comparing the two outputs.
            root.optic = current
            beam.setCurrentText('Transmitted' if current == 'Plate' else 'Reflected')
            return
        axis = self.axis.currentText()
        root.defaults[root.optic] = (
            f[gr.ANGLE].text(), f[gr.ENERGY].text(), f['Orders'].text(),
            root.ranges[ENERGY], root.ranges[ANGLE])
        root.optic = current
        root.zone_plate = current == 'Zone plate'
        angle = {'Plate': '90', 'Zone plate': '90', 'Crystal': 'auto'}.get(current, '2')
        energy = '9000' if current == 'Crystal' else '500'
        erange = '8998, 9002' if current == 'Crystal' else LIMITS[ENERGY]
        arange = {'Crystal': '12.68, 12.70', 'Zone plate': '85, 90',
                  'Plate': '85, 90'}.get(current, LIMITS[ANGLE])
        defaults = root.defaults.get(current, (
            angle, energy, '1' if root.zone_plate else '-1',
            self.limits(ENERGY, erange), self.limits(ANGLE, arange)))
        for key, value in zip((gr.ANGLE, gr.ENERGY, 'Orders'), defaults):
            f[key].setText(value)
        root.ranges[ENERGY], root.ranges[ANGLE] = defaults[-2:]
        f['Scan range'].setText(root.ranges[axis])
        beam.setCurrentText('Transmitted' if current in ('Plate', 'Zone plate') else 'Reflected')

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
        with qt.QSignalBlocker(self.model):
            if name in DENSITY:
                root.values[DENSITY[name]].setText(density(item.text().strip()))
            if name in ('Structure', 'Optical element', 'Output beam'):
                self.switch_optic(root, name)
            if name in ('Structure', 'Optical element', 'Backend'):
                # Keep the selected method when switching the numerical backend.
                cpu_crystal = (root.optic == 'Crystal' and
                               root.values['Backend'].text() == 'NumPy')
                self.widget(root, 'Solver').setItemText(
                    1, 'pyTTE' if cpu_crystal else 'RK45')
            auto = root.text() == root.auto_name
            root.auto_name = self.default_name(root, root.values)
            if auto:
                root.setText(root.auto_name)
        self.recalculate(root)

    def settings(self, root):
        """Expose and export only inputs used by this optic and beam."""
        fields = root.values
        v = {key: item.text().strip() for key, item in fields.items()}
        axis = self.axis.currentText()
        unit = self.units.currentText()
        optic, structure = root.optic, v['Structure']
        crystal = optic == 'Crystal'
        grating = optic == 'Grating'
        zone = root.zone_plate
        planar = optic in ('Plate', 'Mirror')
        coated = structure == 'Coated'
        multilayer = structure == 'Multilayer'
        transmitted = v['Output beam'] == 'Transmitted'
        self.widget(root, 'Structure').model().item(2).setEnabled(not zone)
        self.widget(root, 'Optical element').model().item(3).setEnabled(not multilayer)
        root.ranges[axis] = v['Scan range']
        root.child(fields['Scan range'].row(), 0).setText(
            f'Range ({unit})' if unit else 'Radius range (r/R)')
        active = {'Structure', 'Table', 'Optical element', 'Output beam',
                  'Scan range', 'Scan points', 'Curve Color', 'Curves'}
        summary = ''
        solver = 'Fresnel'
        device = False
        reduced = False
        whole = zone and axis != ANGLE and v['Calculation mode'] == gr.WHOLE
        if crystal:
            active.update(('Crystal', 'hkl', 'Diffraction', 'Thickness (mm)', 'Asymmetry (°)',
                           'Bending Rm (m)', 'Bending Rs (m)'))
            bent = any(v[key].lower().lstrip('+-') not in ('inf', 'infinity')
                       for key in ('Bending Rm (m)', 'Bending Rs (m)'))
            solver = 'Perfect crystal'
            if bent:
                active.add('Rotation (°)')
                device = not (v['Diffraction'] == 'Bragg' and transmitted)
                if device:
                    active.add('Solver')
                solver = 'Takagi–Taupin' if device else 'pyTTE'
        elif zone:
            active.update(('Zone material', 'Zone / period', 'Zone height (nm)', 'Zone solver'))
            if coated:
                active.update(('Support', 'Support (nm)'))
            if axis != ANGLE:
                active.add('Calculation mode')
            active.add('Outer zone width (nm)' if whole or axis == RADIUS else 'Local period (nm)')
            if whole:
                active.add('Central stop / diameter')
                if axis != RADIUS:
                    active.add('Radial points')
            summary = ('Ring mean' if axis == RADIUS else 'Area mean') if whole else 'Local'
        else:
            active.add('Substrate')
            if multilayer:
                active.update(('Top layer', 'Top thickness (nm)', 'Bottom layer',
                               'Bottom thickness (nm)', 'Pairs'))
            if coated:
                active.update(('Coating', 'Coating (nm)'))
                if planar:
                    active.update(('RMS roughness (nm)', 'Substrate RMS (nm)'))
            if planar:
                if transmitted:
                    active.add('Thickness (mm)')
                    summary = 'Single pass'
                if multilayer:
                    active.add('Interface RMS (nm)')
                if multilayer or coated:
                    device = True
                    solver = 'Layer recursion'
            if grating:
                active.update(('Lines/mm', 'Base (nm)'))
                if v['Base (nm)'].lower() == 'auto':
                    v['Base (nm)'] = '0' if transmitted else 'inf'
                    summary = 'No base' if transmitted else 'Semi-infinite base'
                if multilayer:
                    active.update(('Stack preset', 'Land / period'))
                    if v['Stack preset'] == 'Custom':
                        active.update(('Groove stack (nm)', 'Groove repeats'))
                    if v['Stack preset'] in ('Custom', 'Coated'):
                        active.add('Depth (nm)')
                else:
                    active.add('Profile')
                    blazed = v['Profile'] == 'Blazed'
                    if blazed:
                        active.update(('Blaze (°)', 'Antiblaze (°)'))
                    else:
                        active.update(('Depth (nm)', 'Land / period'))
                    if not transmitted and v['Base (nm)'].lower() in ('inf', '+inf', 'infinity'):
                        active.add('Solver')
                        reduced = v['Solver'] == 'Reduced'
                    if not transmitted and (blazed or 'Solver' in active):
                        active.add('RMS roughness (nm)')
                    if reduced:
                        active.add('Basis')
                    elif blazed or 'Solver' in active:
                        active.add('RK45 tolerance')
        if grating or zone:
            active.update(('Orders', 'Fourier truncation'))
            solver = '' if 'Solver' in active or 'Zone solver' in active else (
                'RK45' if 'RK45 tolerance' in active else 'Fourier slab')
            device = True
        supported = (planar or
                     (crystal and device and v['Solver'] == 'Reduced') or
                     (grating and (reduced or multilayer)) or zone)
        self.enable_wgpu(root, v, supported)
        backend = self.widget(root, 'Backend')
        bulk = planar and structure == 'Bulk'
        for i in range(backend.count()):
            if backend.itemText(i).startswith('OpenCL'):
                backend.model().item(i).setEnabled(not bulk)
        if bulk:
            device = backend.findText(WGPU) >= 0
            if v['Backend'] not in ('NumPy', WGPU):
                with qt.QSignalBlocker(self.model):
                    backend.setCurrentText('NumPy')
                v['Backend'] = 'NumPy'
        if crystal and v['Backend'] == 'NumPy':
            with qt.QSignalBlocker(self.model):
                self.widget(root, 'Solver').setItemText(1, 'pyTTE')
        self.widget(root, 'Solver').model().item(1).setEnabled(
            not (crystal and v['Backend'] == WGPU))
        if device:
            active.add('Backend')
            if v['Backend'] not in ('NumPy', WGPU):
                active.add('OpenCL target')
        if grating and axis in (ANGLE, ENERGY):
            active.add('Scan mode')
        if 'Scan mode' in active and v['Scan mode'] == gr.FIXED_CFF:
            active.update(('Cff', 'Cff order'))
        elif axis in (ENERGY, WAVELENGTH):
            if not whole:
                active.add(gr.ANGLE)
        else:
            active.add(gr.ENERGY)

        root.headers['Optic'].setText(summary)
        root.headers['Calculation'].setText(solver)
        buttons = self.widget(root, 'Curves')
        s_only = reduced and v['Basis'] == '4+4'
        if not whole and root.averaging:
            buttons.setActive(root.local_curves)
        if s_only and buttons.buttons[1].isEnabled():
            root.previous_curves = buttons.getActive()
            buttons.setActive(['s'])
        elif not s_only and not buttons.buttons[1].isEnabled():
            buttons.setActive(root.previous_curves)
        if whole and not root.averaging:
            root.local_curves = buttons.getActive()
            buttons.setActive(['η'])
        root.averaging = whole
        for name, button in zip(buttons.names, buttons.buttons):
            button.setVisible(not whole or name == 'η')
            button.setEnabled(not s_only or name == 's')
            if name in ('s', 'p'):
                button.setText({'s': 'σ', 'p': 'π'}[name] if crystal else name)
        active.update(DENSITY[k] for k in DENSITY if k in active)
        for key, item in fields.items():
            self.tree_view.setRowHidden(item.row(), root.index(), key not in active)
        values = {key: value for key, value in v.items()
                  if key in active and key not in ('Curve Color', 'Curves')}
        values['Units'] = unit
        if grating:
            values['Geometry'] = 'Multilayer' if multilayer else v['Profile']
        elif zone:
            values['Geometry'] = 'Zone plate'
            if not coated:
                values['Support'] = 'None'
        return values

    @staticmethod
    def curve_label(scan, name):
        if name == 'η' and not scan.whole:
            return 'Mean'
        if scan.optic == 'Crystal':
            return {'s': 'σ', 'p': 'π'}.get(name, name)
        return gr.PlotWidget.curve_label(scan, name)


def main():
    app = qt.QApplication(sys.argv)
    window = PlotWidget()
    window.show()
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())

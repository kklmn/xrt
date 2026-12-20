#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
xrtGrating -- a GUI for grating efficiency calculations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run ``python xrtGrating.py`` from the checkout or open this file directly
to compare laminar, multilayer and blazed gratings and zone plates in
reflection or transmission. Choose photon energy or incident grazing angle
as the common horizontal axis. Hold the other variable fixed or, for
gratings, follow a fixed cff. In fixed cff mode,
switching axes converts the scan endpoints and resamples the chosen axis
uniformly. One reference order sets the incidence for all plotted orders.

For zone plates, Local uses one period (a material zone and a gap).
Whole plate averages diffracted power over a uniformly illuminated
annulus at normal incidence. The central stop is excluded from the area.
The paraxial model uses twice the outer zone width as the rim period
and scales line density with r/R. Scan normalized radius at fixed energy
to see local s and p or the mean of each ring. Angle scans are local.
At normal incidence s is along the zone and p across it.
The reduced solver pairs opposite orders at normal incidence. For tilted
rays it keeps the two signs separate and can compress the higher orders.
Select Fourier slab for a full reference at the same truncation.

For gratings, the base is the substrate below the
groove bottoms. Auto means a semi-infinite base in reflection and no
base in transmission. Enter a finite thickness to compare both beams
of the same structure.

The optional wgpu FP32 backend supports reduced laminar and blazed
reflection on a semi-infinite base, including conformal coatings.
Zone plates and multilayer gratings support both reflection and transmission on wgpu.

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
from importlib.util import find_spec
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np
from scipy.special import roots_legendre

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
RADIUS = 'Normalized radius (r/R)'
FIXED = {ENERGY: 'Fixed angle', ANGLE: 'Fixed energy', RADIUS: 'Fixed energy'}
RANGES = {ENERGY: 'Energy range (eV)', ANGLE: 'Grazing range (°)',
          RADIUS: 'Radius range (r/R)'}
FIXED_CFF = 'Fixed cff'
WHOLE = 'Whole plate'
ZONE_SOLVERS = {'Reduced (auto)': 'auto', 'Reduced 4+4+4': '4+4+4',
                'Reduced 8+4+4': '8+4+4', 'Reduced 16+4+4': '16+4+4',
                'Fourier slab': None}
ZONE_SOLVER_TIP = (
    'Reduced pairs opposite orders at normal incidence. At a tilt it keeps '
    'both signs and can approximate higher orders with four fields per side. '
    'The first number counts explicit order magnitudes starting at zero. '
    'Rays outside the approximation use the full Fourier slab. Select '
    'Fourier slab to use it for every ray.')
BACKENDS = {'NumPy': None, 'OpenCL FP32': 'float32', 'OpenCL FP64': 'float64'}
WGPU = 'wgpu FP32'
CURVES = {'s': '-', 'p': '--', 'Δφ': ':', 'η': '-'}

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


def parse_stack(text, medium_for=None):
    """Read bottom-to-top layer pairs in nm, including explicit vacuum gaps."""
    if text.strip().lower() in ('', 'none'):
        return ()
    layers = []
    for pair in text.split(','):
        try:
            name, width = pair.split()
            width = 10*float(width)
        except ValueError:
            raise ValueError('Enter layers from bottom to top, e.g. Cr 5, C 5 (nm).') from None
        if name.lower() == 'vacuum':
            medium = None
        elif medium_for is not None:
            medium = medium_for(name)
        elif name in MATERIALS:
            medium = MATERIALS[name]()
        else:
            raise ValueError(f'Unknown layer material {name}.')
        layers.append((medium, width))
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
        self.whole = values.get('Calculation mode') == WHOLE
        self.polarization = tuple(
            pol for pol in ('s', 'p') if self.whole or pol in curves or 'Δφ' in curves)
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
        self.x = np.linspace(start, stop, n)
        self.weights = None
        if self.whole or axis == RADIUS:
            if values['Geometry'] != 'Zone plate' or axis == ANGLE:
                raise ValueError('Use a zone plate at normal incidence for radial calculations.')
            self.set_radii(values)
        elif values['Geometry'] == 'Zone plate':
            period = float(values['Local period (nm)'])
            if not 0 < period < np.inf:
                raise ValueError('Local period must be positive and finite.')
            self.rho = 1e6 / period  # complete zone pairs per mm
        else:
            self.rho = float(values['Lines/mm'])
            if not 0 < self.rho < np.inf:
                raise ValueError('Line density must be positive and finite.')
        self.other_axis = ANGLE if axis == ENERGY else ENERGY
        self.fixed_cff = values.get('Scan mode') == FIXED_CFF
        if self.fixed_cff:
            try:
                cff, order = float(values['Cff']), int(values['Cff order'])
            except ValueError:
                raise ValueError('Enter a numeric cff and an integer cff order.') from None
            self.other = fixed_cff(axis, self.x, self.rho, cff, order)
        elif self.whole and axis == ENERGY:
            self.other = np.full_like(self.x, 90.)
        else:
            self.other = np.full_like(self.x, float(values[self.other_axis]))
        self.energy, angle = ((self.x, self.other) if axis == ENERGY else
                              (self.other, self.x))
        if axis == RADIUS:
            angle = np.full_like(self.x, 90.)
        if not np.all((self.energy > 0) & np.isfinite(self.energy)):
            raise ValueError('Photon energy must be positive and finite.')
        if not np.all((angle >= 0) & (angle <= 90)):
            raise ValueError('Grazing angle must be between 0 and 90 degrees.')
        self.normal = np.sin(np.deg2rad(angle))
        if values['Geometry'] in ('Laminar', 'Multilayer'):
            self.geometry = dict(depth=float(values.get('Depth (nm)', 0))*1e-6,
                                 aspect=float(values['Land / period']))
        elif values['Geometry'] == 'Blazed':
            self.geometry = dict(
                blaze=np.deg2rad(float(values['Blaze (°)'])),
                antiblaze=np.deg2rad(float(values['Antiblaze (°)'])))
        else:
            self.geometry = {}  # ZonePlate stores the height and fill fraction.
        self.done = np.zeros(n, dtype=bool)
        shape = len(self.orders), n
        if self.whole:
            self.data = {'η': np.empty(shape)}
        else:
            self.data = {pol: np.empty(shape, complex) for pol in self.polarization}

    def set_radii(self, values):
        """Map normalized radius to zone pairs/mm in the paraxial limit."""
        width = float(values['Outer zone width (nm)'])
        if not 0 < width < np.inf:
            raise ValueError('Outer zone width must be positive and finite.')
        rim = 1e6 / (2*width)
        if self.whole:
            self.stop = float(values['Central stop / diameter'])
            if not 0 <= self.stop < 1:
                raise ValueError('Central stop / diameter must be at least 0 and below 1.')
        if self.axis == RADIUS:
            if self.x[0] < 0 or self.x[-1] > 1:
                raise ValueError('Normalized radius must be between 0 and 1.')
            self.rho = rim*self.x
            return

        count = int(values['Radial points'])
        if count < 1:
            raise ValueError('Use at least one radial integration point.')
        # Area is uniform in u = (r/R)^2. Map [-1, 1] to [stop^2, 1]
        # and normalize by the illuminated area, so the weights sum to one.
        nodes, weights = roots_legendre(count)
        u = self.stop**2 + (1-self.stop**2)*(nodes+1)/2
        self.rho = rim*np.sqrt(u)
        self.weights = weights/2

    def converted_range(self, previous):
        """Keep the original limits on a round trip through the other axis."""
        limits = self.other[[-1, 0]]
        try:
            if np.allclose(scan_limits(previous), limits, rtol=1e-10, atol=0):
                return previous
        except ValueError:
            pass  # Replace an invalid range on the previously inactive axis.
        return ', '.join(f'{v:.12g}' for v in limits)

    def medium(self, field):
        return MATERIALS[self.values[field]]()

    def stack(self, field):
        return parse_stack(self.values[field])

    def bilayer(self, pairs):
        """Shared mirror and ridge parameters. The material API uses Å."""
        top = 10*float(self.values['Top thickness (nm)'])
        bottom = 10*float(self.values['Bottom thickness (nm)'])
        if not (0 < top < np.inf and 0 < bottom < np.inf):
            raise ValueError('Both layer thicknesses must be positive and finite.')
        if pairs < 1:
            raise ValueError('Use at least one layer pair.')
        return dict(tLayer=self.medium('Top layer'), tThickness=top,
                    bLayer=self.medium('Bottom layer'), bThickness=bottom,
                    nPairs=pairs)

    def multilayer(self, **common):
        v = self.values
        preset = v['Stack preset'].lower()
        if preset != 'custom':
            return rm.MultilayerGrating(
                preset=preset, **self.bilayer(int(v['Repeats'])), **common)
        counts = tuple(map(int, re.split(r'[,\s]+', v['Repeats'])))
        if len(counts) not in (1, 2):
            raise ValueError('Use one repeat count, or two for custom stacks.')
        return rm.MultilayerGrating(
            preset=preset, ridge=self.stack('Ridge stack (nm)'),
            groove=self.stack('Groove stack (nm)'),
            repeats=counts[0] if len(counts) == 1 else counts, **common)

    def material(self):
        v = self.values
        truncation = v['Fourier truncation']
        truncation = None if truncation == 'auto' else int(truncation)
        geom = v['Output beam'].lower()
        if v['Geometry'] == 'Zone plate':
            support = v['Support']
            thickness = None
            if support != 'None':
                thickness = 10*float(v['Support (nm)'])
                if not thickness > 0 or (geom == 'transmitted' and np.isinf(thickness)):
                    raise ValueError('Use a positive support thickness, finite for transmission.')
            height = float(v['Zone height (nm)'])
            fraction = float(v['Zone / period'])
            if not 0 <= height < np.inf:
                raise ValueError('Zone height must be nonnegative and finite.')
            if not 0 < fraction < 1:
                raise ValueError('Zone / period must be between 0 and 1, exclusive.')
            return rm.ZonePlate(
                coating=self.medium('Zone material'), cThickness=10*height,
                substrate=self.medium('Support') if support != 'None' else None,
                substThickness=thickness, aspect=fraction, geom=geom,
                reducedSolver=ZONE_SOLVERS[v.get('Zone solver', 'Reduced (auto)')],
                truncation=7 if truncation is None else truncation)

        base = float(v['Base (nm)'])
        if not base >= 0 or (geom == 'transmitted' and np.isinf(base)):
            raise ValueError('Use a nonnegative base thickness, finite for transmission.')
        common = dict(substrate=self.medium('Substrate'), geom=geom,
                      substThickness=10*base, truncation=truncation)
        if v['Geometry'] == 'Multilayer':
            return self.multilayer(**common)
        coating = v.get('Coating', 'None')
        roughness = float(v.get('RMS roughness (nm)', 0))
        if not 0 <= roughness < np.inf:
            raise ValueError('RMS roughness must be nonnegative and finite.')
        return rm.Grating(
            coating=self.medium('Coating') if coating != 'None' else None,
            cThickness=10*float(v.get('Coating (nm)', 0)),
            surfaceRoughness=10*roughness,
            reducedSolver=v.get('Basis'),
            integrationTolerance=float(v.get('RK45 tolerance', 1e-5)), **common)

    def evaluate(self, material, ucl, indices):
        energy, normal, rho = self.energy[indices], self.normal[indices], self.rho
        if self.weights is not None:
            # Broadcast the energy batch against every quadrature radius.
            energy, normal = energy[:, None], normal[:, None]
        elif self.axis == RADIUS:
            rho = rho[indices]
        s, p = material.get_amplitude(
            energy, normal, rho=rho, order=self.orders, ucl=ucl,
            polarization=self.polarization, calculator=self.axis == RADIUS,
            **self.geometry)
        if not self.whole:
            return {pol: field for pol, field in (('s', s), ('p', p))
                    if pol in self.polarization}

        # The local polarization axes rotate around a ring. Integrate power
        # after averaging the two projections over azimuth.
        power = (np.abs(s)**2 + np.abs(p)**2)/2
        if self.weights is not None:
            power = power @ self.weights
        else:
            power[:, self.x[indices] < self.stop] = 0.
        return {'η': power}

    def curve(self, i, name):
        if name == 'η':
            return self.data[name][i, self.done]
        if name == 'Δφ':
            s, p = (self.data[pol][i, self.done] for pol in ('s', 'p'))
            return np.angle(s * p.conj())
        return np.abs(self.data[name][i, self.done])**2


def materials_context(target, precision):
    ucl = mcl.XRT_CL('materials.cl', targetOpenCL=target,
                     precisionOpenCL=precision)
    if not (ucl.useZMQ or ucl.cl_program):
        raise RuntimeError(ucl.lastOpenCLError or 'OpenCL unavailable')
    return ucl


class MaterialCompiler(qt.QObject):
    """Hand off each local program as soon as its precision is ready."""

    ready = qt.Signal(object, object, str)

    def __init__(self):
        super().__init__()
        self.stopped = Event()

    def run(self, keys):
        for key in keys:
            if self.stopped.is_set():
                return
            try:
                context = materials_context(*key)
                error = ''
            except Exception as exc:
                context, error = None, str(exc) or type(exc).__name__
            if not self.stopped.is_set():
                self.ready.emit(key, context, error)


class ScanWorker(qt.QObject):
    """Run scans serially and reuse programs by target and precision."""

    progress = qt.Signal(object, object, object)
    failed = qt.Signal(object, str)
    stage = qt.Signal(object, str)

    def __init__(self):
        super().__init__()
        self.contexts = {}
        self.pending = {}
        self.compiler_thread = None
        self.compiler = MaterialCompiler()
        self.compiler.ready.connect(self.compiled)

    @qt.Slot()
    def precompile(self):
        # Only prebuild the local default. ZMQ sockets belong to the scan
        # thread and are opened only when a remote target is requested.
        if self.compiler_thread is not None or 'auto' not in mcl.ALL_CL_DEVICES:
            return
        keys = [('auto', p) for p in BACKENDS.values()
                if p and ('auto', p) not in self.contexts]
        if keys:
            self.pending = {key: [] for key in keys}
            self.compiler_thread = Thread(
                target=self.compiler.run, args=(keys,),
                name='xrt-materials-compiler', daemon=True)
            self.compiler_thread.start()

    @qt.Slot(object, object, str)
    def compiled(self, key, context, error):
        if context is not None:
            self.contexts[key] = context
        for scan in self.pending.pop(key):
            if scan.cancelled.is_set():
                continue
            if error:
                self.failed.emit(scan, error)
            else:
                self.calculate(scan)

    @staticmethod
    def context_key(values):
        if values.get('Backend') == WGPU:
            return 'auto', WGPU
        return values.get('OpenCL target'), BACKENDS[values.get('Backend', 'NumPy')]

    def context(self, values):
        key = self.context_key(values)
        target, precision = key
        if precision is None:
            return
        if precision == WGPU:
            # Initialize on first use in the scan thread, independently of OpenCL.
            from xrt.backends.raycing.mywgpu import XRT_WGPU
            if key not in self.contexts:
                self.contexts[key] = XRT_WGPU()
            return self.contexts[key]
        if (not target or target == 'None' or
                (target not in mcl.ALL_CL_DEVICES and ':' not in target)):
            raise ValueError('Choose an OpenCL device or enter host:port.')
        if key not in self.contexts:
            self.contexts[key] = materials_context(*key)
        return self.contexts[key]

    @qt.Slot(object)
    def calculate(self, scan):
        if scan.cancelled.is_set():
            return
        try:
            key = self.context_key(scan.values)
            if key[1] and key not in self.contexts:
                self.stage.emit(scan, f"Preparing {scan.values['Backend']}…")
                if key in self.pending:
                    # Leave the worker free for NumPy and already compiled scans.
                    waiting = self.pending[key]
                    waiting[:] = [s for s in waiting if not s.cancelled.is_set()]
                    waiting.append(scan)
                    return
            ucl = self.context(scan.values)
            if scan.cancelled.is_set():
                return
            if ucl is not None:
                self.stage.emit(scan, 'Calculating…')
            scan_start = perf_counter()
            material = scan.material()
            if scan.cancelled.is_set():
                return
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
            size = 1 if 'RK45 tolerance' in scan.values else 16
            if scan.values.get('Backend') == WGPU:
                size = 256 if 'Fourier truncation' in scan.values else 4096
                if 'Radial points' in scan.values:
                    size = max(1, size // int(scan.values['Radial points']))
            offset = 0
            seconds_per_point = 0.
            while offset < n and not scan.cancelled.is_set():
                part = indices[offset:offset+size]
                start = perf_counter()
                results = scan.evaluate(material, ucl, part)
                elapsed = perf_counter() - start
                if not all(np.all(np.isfinite(v)) for v in results.values()):
                    raise ValueError('The solver returned nonfinite values.')
                offset += part.size
                if offset == n:
                    scan.elapsed = perf_counter() - scan_start
                self.progress.emit(scan, part, results)
                seconds_per_point = max(elapsed/part.size, seconds_per_point/2, 1e-6)
                size = max(1, min(size * 4, round(0.2/seconds_per_point)))
        except Exception as error:
            self.failed.emit(scan, str(error) or type(error).__name__)


class PlotWidget(CurvePlotWidget):
    request = qt.Signal(object)
    warmup = qt.Signal()
    scan_class = Scan
    app_name = 'xrtGrating'
    legend_options = dict(fontsize='small', ncol=2)
    fields = [
        ('Optic',),
        ('Geometry', 'Laminar', ['Laminar', 'Blazed', 'Multilayer', 'Zone plate']),
        ('Output beam', 'Reflected', ['Reflected', 'Transmitted']),
        ('Calculation mode', 'Local', ['Local', WHOLE]),
        ('Zone material', 'Au', list(MATERIALS)),
        ('Zone height (nm)', '100'),
        ('Local period (nm)', '60'),
        ('Outer zone width (nm)', '30'),
        ('Zone / period', '0.5'),
        ('Central stop / diameter', '0'),
        ('Support', 'None', ['None', *MATERIALS]),
        ('Support (nm)', '100'),
        ('Substrate', 'Au', list(MATERIALS)),
        ('Base (nm)', 'auto'),
        ('Stack preset', 'Coated', ['Coated', 'Etched', 'Checkerboard', 'Custom']),
        ('Top layer', 'C', list(MATERIALS)),
        ('Top thickness (nm)', '5.25'),
        ('Bottom layer', 'Cr', list(MATERIALS)),
        ('Bottom thickness (nm)', '5.25'),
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
        ('Zone solver', 'Reduced (auto)', list(ZONE_SOLVERS)),
        ('RK45 tolerance', '1e-5'),
        ('Fourier truncation', 'auto'),
        ('Radial points', '32'),
        ('Backend', 'NumPy', list(BACKENDS) + ([WGPU] if find_spec('wgpu') else [])),
        ('OpenCL target', 'auto', ['auto'] + [
            name for name in mcl.ALL_CL_DEVICES if name not in ('None', 'auto')]),
        ('Plot',),
        ('Curve Color', 'blue', CurvePlotWidget.allColors),
        ('Curves', ['s', 'p', 'η'], CURVES),
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle('xrt Grating and zone plate efficiency calculator')
        self.amplitude_label = self.axes.get_ylabel()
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
        self.setup_axis(axis_layout)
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
        self.warmup.connect(self.worker.precompile)
        self.first_draw = self.canvas.mpl_connect('draw_event', self.start_compiler)
        self.worker.stage.connect(self.scan_stage)
        self.worker.progress.connect(self.receive)
        self.worker.failed.connect(self.failed)
        self.worker_thread.finished.connect(self.worker.deleteLater)

        self.number = 0
        self.add_plot()
        self.worker_thread.start()
        self.resize(1150, 720)
        self.mainSplitter.setSizes([730, 420])

    def showEvent(self, event):
        super().showEvent(event)
        if self.first_draw is not None:
            self.canvas.draw_idle()

    def start_compiler(self, event):
        # Some drivers hold the GIL while creating their first command queue.
        # Paint the initial curve before starting that work.
        if not self.isVisible():
            return
        root = self.selected_plot()
        if root is not None and root.scan and not root.scan.done.any():
            return
        self.canvas.mpl_disconnect(self.first_draw)
        self.first_draw = None
        qt.QTimer.singleShot(0, self.warmup.emit)

    def setup_axis(self, axis_layout):
        self.axis.addItems([ENERGY, ANGLE, RADIUS])
        self.axis.model().item(2).setEnabled(False)
        self.axis.setToolTip(
            'Shared horizontal axis. Fixed cff converts the limits when switching axes. '
            'Normalized radius is available for zone plates at fixed energy and '
            'normal incidence. Gratings are hidden on this axis.')
        self.axis.currentTextChanged.connect(self.set_axis)
        axis_layout.addWidget(self.axis, 1)

    def about(self):
        qt.QMessageBox.about(self, 'xrtGrating', __doc__.split('\n\n', 1)[1] +
            '\nEnter orders separated by commas. Use inf for a semi-infinite '
            'laminar grating with a reduced solver. The automatic Fourier '
            'truncation is 25 for reduced solvers, 15 for RK45 and finite-base '
            'laminar gratings, and 7 for multilayers and zone plates. '
            'For multilayers enter one repeat from the '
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
        root.ranges = {ENERGY: '100, 1000', ANGLE: '0.1, 5', RADIUS: '0, 1'}
        # Remember incidence, order and output separately for plates and gratings.
        root.alternate = {ANGLE: '90', 'Angle range': '85, 90',
                          'Orders': '1', 'Output beam': 'Transmitted'}
        if source is not None:
            root.ranges.update(source.ranges)
            root.alternate = source.alternate.copy()
        color = next((c for c in self.allColors if c not in used),
                     self.allColors[root.row() % len(self.allColors)])
        axis = self.axis.currentText()
        values = {}
        for name, *params in self.fields:
            if not params:
                self.add_parameter(root, 'Separator', name, '#dddddd')
                cell = root.child(root.rowCount()-1, 1)
                summary = self.tree_view.indexWidget(cell.index())
                if name == 'Scan':
                    root.scan_summary = summary
                elif name == 'Calculation':
                    root.calculation_summary = summary
                elif name == 'Optic':
                    root.optic_summary = summary
                continue
            value, *choices = params
            if name == 'Scan mode':
                value = FIXED[axis]
                choices = [[value, FIXED_CFF]]
            if source is not None:
                if name == 'Curves':
                    value = self.tree_view.indexWidget(source.values[name].index()).getActive()
                else:
                    value = source.values[name].text()
            elif name == 'Scan range':
                value = root.ranges[axis]
            if name == 'Curve Color':
                value = color
            values[name] = self.add_parameter(
                root, name, value, *choices, editable=name == 'OpenCL target')
        target = self.tree_view.indexWidget(values['OpenCL target'].index())
        target.setToolTip('Select a local device or enter a ZMQ host:port.')
        self.tree_view.indexWidget(values['Zone solver'].index()).setToolTip(ZONE_SOLVER_TIP)
        self.tree_view.indexWidget(values['Output beam'].index()).setToolTip(
            'Select reflected or transmitted diffraction orders in vacuum.')
        self.tree_view.indexWidget(values['Calculation mode'].index()).setToolTip(
            'Local shows the two polarizations. Whole plate averages power over '
            'the illuminated annulus at normal incidence. On the radius axis '
            'it shows the azimuthal mean of each ring.')
        values['Base (nm)'].setToolTip(
            'Substrate thickness below the grooves, excluding the relief and layers. '
            'Auto uses inf for reflection and 0 for transmission. Enter the same '
            'finite value for both beams to compare them on one optic.')
        values['Local period (nm)'].setToolTip(
            'Width of one material zone plus one gap at the radius of interest. '
            'For equal 30 nm zones and gaps, enter 60. Efficiency is local.')
        values['Outer zone width (nm)'].setToolTip(
            'Half the outermost period. A width of 30 nm gives a 60 nm rim '
            'period. Line density increases linearly with normalized radius.')
        values['Central stop / diameter'].setToolTip(
            'Stop diameter divided by plate diameter, from 0 to less than 1. '
            'Whole-plate efficiency is relative to power incident outside the stop.')
        values['Radial points'].setToolTip(
            'Number of Gauss–Legendre points in squared radius for each energy.')
        values['Zone / period'].setToolTip(
            'Fraction of the local period occupied by the zone material.')
        values['Support (nm)'].setToolTip(
            'Uniform membrane thickness under the zones. For reflection, '
            'enter inf for a semi-infinite support.')
        values[ANGLE].setToolTip('Measured from the surface. Use 90° for normal incidence.')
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
            'Auto uses 25 for Reduced, 15 for RK45 and finite-base laminar '
            'gratings, and 7 for multilayers and zone plates.')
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
        buttons.buttons[-1].setToolTip('Azimuthally averaged diffraction efficiency')
        buttons.buttons[-1].hide()
        for button in buttons.buttons:
            button.setFixedWidth(max(36, button.width()))
        values['Curves'].setSizeHint(buttons.sizeHint())
        root.number = self.number
        root.zone_plate = values['Geometry'].text() == 'Zone plate'
        root.auto_name = self.default_name(root, values)
        root.setText(source.text() + ' copy' if source is not None and
                     source.text() != source.auto_name else root.auto_name)
        root.values = values
        self.plot_lines[root.number] = []
        self.tree_view.expand(root.index())
        if self.number == 1:
            # Include labels that the initial laminar configuration hides.
            self.tree_view.resizeColumnToContents(0)
        self.tree_view.setCurrentIndex(root.index())
        self.tree_view.scrollTo(root.index(), qt.QAbstractItemView.PositionAtTop)
        if source is None and axis == RADIUS:
            self.tree_view.indexWidget(values['Geometry'].index()).setCurrentText('Zone plate')
        else:
            self.recalculate(root)

    def default_name(self, root, values):
        medium = 'Zone material' if root.zone_plate else 'Substrate'
        return '{} · {} · {} {}'.format(
            root.number, values['Output beam'].text()[0], values[medium].text(),
            values['Geometry'].text().lower())

    def active(self, root):
        buttons = self.tree_view.indexWidget(root.values['Curves'].index())
        return [name for name, button in zip(buttons.names, buttons.buttons)
                if button.isChecked() and not button.isHidden()]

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
        self.update_radius_axis()
        self.update_status()
        self.update_plot_labels()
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

    def update_radius_axis(self):
        available = any(root.zone_plate for root in self.roots())
        if not available and self.axis.currentText() == RADIUS:
            self.axis.setCurrentText(ENERGY)
        self.axis.model().item(2).setEnabled(available)

    def set_axis(self, axis):
        self.axes.set_xlabel(axis)
        for root in self.roots():
            # Change the mode label and limits together before recalculating.
            mode = self.tree_view.indexWidget(root.values['Scan mode'].index())
            if root.scan and root.scan.fixed_cff:
                other = root.scan.other_axis
                root.ranges[other] = root.scan.converted_range(root.ranges[other])
            with qt.QSignalBlocker(self.model):
                mode.setItemText(0, FIXED[axis])
                root.values['Scan range'].setText(root.ranges[axis])
            self.recalculate(root)
        self.canvas.draw_idle()

    def switch_profile(self, root):
        fields = root.values
        plate = fields['Geometry'].text() == 'Zone plate'
        if plate == root.zone_plate:
            return
        root.zone_plate = plate
        # Swap the profile-specific defaults in one edit, without starting
        # intermediate calculations. Energy and its scan range stay shared.
        saved = root.alternate
        root.alternate = {key: fields[key].text() for key in
                          (ANGLE, 'Orders', 'Output beam')}
        root.alternate['Angle range'] = root.ranges[ANGLE]
        root.ranges[ANGLE] = saved['Angle range']
        with qt.QSignalBlocker(self.model):
            for key in (ANGLE, 'Orders'):
                fields[key].setText(saved[key])
            beam = self.tree_view.indexWidget(fields['Output beam'].index())
            beam.setCurrentText(saved['Output beam'])
            if self.axis.currentText() == ANGLE:
                fields['Scan range'].setText(root.ranges[ANGLE])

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
        if name == 'Geometry':
            self.switch_profile(root)
            self.update_radius_axis()
        if name in ('Geometry', 'Substrate', 'Zone material', 'Output beam') and \
                root.text() == root.auto_name:
            root.auto_name = self.default_name(root, root.values)
            root.setText(root.auto_name)
        self.recalculate(root)

    def enable_wgpu(self, root, values, supported):
        backend = self.tree_view.indexWidget(root.values['Backend'].index())
        index = backend.findText(WGPU)
        if index < 0:
            return
        backend.model().item(index).setEnabled(supported)
        if not supported and values['Backend'] == WGPU:
            with qt.QSignalBlocker(self.model):
                backend.setCurrentText('NumPy')
            values['Backend'] = 'NumPy'

    def settings(self, root):
        """Use the same active fields for calculation and export."""
        fields = root.values
        values = {name: item.text().strip() for name, item in fields.items()}
        axis = self.axis.currentText()
        radial = axis == RADIUS
        plate = root.zone_plate
        whole = plate and axis != ANGLE and values['Calculation mode'] == WHOLE
        multilayer = values['Geometry'] == 'Multilayer'
        preset = values['Stack preset']
        bilayer = multilayer and preset != 'Custom'
        laminar = values['Geometry'] == 'Laminar'
        blazed = values['Geometry'] == 'Blazed'
        reflected = values['Output beam'] == 'Reflected'
        auto_base = values['Base (nm)'].lower() == 'auto'
        if auto_base:
            values['Base (nm)'] = 'inf' if reflected else '0'
        try:
            finite = np.isfinite(float(values['Base (nm)']))
        except ValueError:
            finite = False  # Scan.material will report the invalid input.
        if plate:
            if whole:
                root.optic_summary.setText('Ring mean' if radial else 'Area mean')
            else:
                root.optic_summary.setText('Local efficiency')
        elif auto_base:
            root.optic_summary.setText('Semi-infinite base' if reflected else 'No base')
        else:
            root.optic_summary.clear()

        selectable = (laminar or blazed) and reflected and not finite
        reduced = selectable and values['Solver'] == 'Reduced'
        self.enable_wgpu(root, values, reduced or plate or multilayer)
        rk45 = (blazed or selectable) and not reduced
        root.calculation_summary.setText(
            '' if selectable or plate else 'RK45' if rk45 else 'Fourier slab')
        buttons = self.tree_view.indexWidget(fields['Curves'].index())
        s_only = reduced and values['Basis'] == '4+4'
        if s_only and buttons.buttons[1].isEnabled():
            root.previous_curves = buttons.getActive()
            buttons.setActive(['s', 'η'])
        elif not s_only and not buttons.buttons[1].isEnabled():
            buttons.setActive(root.previous_curves)
        for button in buttons.buttons[1:3]:
            button.setEnabled(not s_only)
            button.setToolTip('4+4 supports s only' if s_only else '')
        for name, button in zip(buttons.names, buttons.buttons):
            button.setVisible((name == 'η') == whole)
        fixed_cff = not plate and not radial and values['Scan mode'] == FIXED_CFF
        label = root.child(fields['Scan range'].row(), 0)
        label.setText(RANGES[axis])
        root.ranges[axis] = fields['Scan range'].text()
        visible = {
            'Calculation mode': plate and axis != ANGLE,
            'Zone material': plate, 'Zone height (nm)': plate,
            'Local period (nm)': plate and not (whole or radial),
            'Outer zone width (nm)': plate and (whole or radial),
            'Zone / period': plate, 'Central stop / diameter': whole,
            'Radial points': whole and axis == ENERGY,
            'Support': plate, 'Support (nm)': plate and values['Support'] != 'None',
            'Substrate': not plate, 'Base (nm)': not plate, 'Lines/mm': not plate,
            'Depth (nm)': laminar or (multilayer and preset in ('Coated', 'Custom')),
            'Land / period': laminar or multilayer,
            'Blaze (°)': blazed, 'Antiblaze (°)': blazed,
            'Stack preset': multilayer,
            'Top layer': bilayer, 'Top thickness (nm)': bilayer,
            'Bottom layer': bilayer, 'Bottom thickness (nm)': bilayer,
            'Ridge stack (nm)': multilayer and preset == 'Custom',
            'Groove stack (nm)': multilayer and preset == 'Custom',
            'Repeats': multilayer, 'Solver': selectable,
            'Zone solver': plate,
            'Coating': laminar or blazed,
            'RMS roughness (nm)': reflected and (selectable or blazed),
            'Coating (nm)': (laminar or blazed) and values['Coating'] != 'None',
            'Scan mode': not plate and not radial,
            'Scan range': not radial or plate,
            ANGLE: axis == ENERGY and not (fixed_cff or whole),
            ENERGY: (axis == ANGLE and not fixed_cff) or (radial and plate),
            'Cff': fixed_cff, 'Cff order': fixed_cff,
            'Basis': reduced, 'RK45 tolerance': rk45,
            'OpenCL target': values['Backend'] not in ('NumPy', WGPU),
        }
        for name, show in visible.items():
            self.tree_view.setRowHidden(fields[name].row(), root.index(), not show)
        return {name: value for name, value in values.items()
                if visible.get(name, True) and name not in ('Curves', 'Curve Color')}

    def cancel(self, root):
        if self.running.pop(root.scan, None) is not None:
            root.scan.cancelled.set()
        root.scan = None

    def inactive_reason(self, root, axis):
        if axis == RADIUS and not root.zone_plate:
            return 'Energy / angle only'

    def recalculate(self, root):
        values = self.settings(root)
        axis = self.axis.currentText()
        curves = self.active(root)
        needed = ('s', 'p') if 'Δφ' in curves or 'η' in curves else tuple(curves)
        if (root.scan and values == root.scan.values and axis == root.scan.axis
                and (needed == root.scan.polarization or
                     (root.scan.done.all() and set(needed) <= root.scan.data.keys()))):
            self.rebuild_lines(root)
            return

        self.cancel(root)
        root.error = ''
        reason = self.inactive_reason(root, axis)
        if reason:
            root.status.setText(reason)
        elif not curves:
            root.status.setText('Hidden')
        else:
            try:
                root.scan = self.scan_class(values, axis, curves)
            except (ValueError, OverflowError, MemoryError) as error:
                root.error = str(error)
                root.status.setText('Check inputs')
            else:
                self.running[root.scan] = root
                root.status.setText('Calculating…')
                self.request.emit(root.scan)
        self.rebuild_lines(root)

    @qt.Slot(object, str)
    def scan_stage(self, scan, message):
        if scan.cancelled.is_set():
            return
        root = self.running.get(scan)
        if root is not None:
            root.status.setText(message)
            self.update_status()

    @qt.Slot(object, object, object)
    def receive(self, scan, indices, results):
        # A queued update can outlive the window that cancelled its scan.
        if scan.cancelled.is_set():
            return
        root = self.running.get(scan)
        if root is None:  # The scan was replaced or its configuration deleted.
            return
        for name, values in results.items():
            scan.data[name][:, indices] = values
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
        if scan.cancelled.is_set():
            return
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
        elif root.scan and (root.scan.whole or root.scan.axis == RADIUS):
            root.scan_summary.setText('Normal incidence')
        lines = self.plot_lines[root.number]
        for line in lines:
            line.remove()
        lines.clear()
        if root.scan is not None:
            color = 'tab:' + root.values['Curve Color'].text()
            markers = [None, 'o', '^', 's', 'v', 'D', '+', 'x']
            for i, order in enumerate(root.scan.orders):
                order_label = '' if order is None else f'  m={order}'
                for name in self.active(root):
                    axes = self.ax2 if name == 'Δφ' else self.axes
                    line, = axes.plot(
                        [], [], color=color, linestyle=CURVES[name],
                        marker=markers[i % len(markers)], markersize=4,
                        markevery=max(1, root.scan.x.size // 18),
                        label=f'{root.text()}{order_label}  {self.curve_label(root.scan, name)}')
                    lines.append(line)
        self.update_plot_labels()
        self.update_data(root)

    def update_plot_labels(self):
        # Plate and ring means average power. There is no single amplitude
        # for them, even when plotted alongside local s and p curves.
        averaged = any(root.scan and 'η' in self.active(root)
                       for root in self.roots())
        self.axes.set_ylabel('Diffraction efficiency' if averaged else self.amplitude_label)
        self.add_legend()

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

    @staticmethod
    def curve_label(scan, name):
        if name == 'η':
            return 'Ring mean' if scan.axis == RADIUS else 'Plate mean'
        return name

    def export_curve(self):
        root = self.selected_plot()
        if root is None or root.scan is None or not root.scan.done.all():
            return
        scan = root.scan
        header = [f'{self.app_name}  {root.text()}']
        header.extend(f'{key} = {value}' for key, value in scan.values.items())
        if scan.whole or scan.axis == RADIUS:
            header.append('Normal incidence, paraxial zones, outer width = half the rim period')
        if scan.whole:
            header.append('Azimuthal mean of s and p efficiencies' if scan.axis == RADIUS
                          else 'Mean efficiency over the illuminated annulus')
        labels, columns = [self.axes.get_xlabel()], [scan.x]
        if scan.fixed_cff:
            labels.append(scan.other_axis)
            columns.append(scan.other)
        for i, order in enumerate(scan.orders):
            for name in self.active(root):
                label = 'Δφ (rad)' if name == 'Δφ' else self.curve_label(scan, name)
                labels.append(label if order is None else f'{label} m={order}')
                columns.append(scan.curve(i, name))
        header.append('\t'.join(labels))
        self.save_curve(self.app_name, root.text(), columns, '\n'.join(header),
                        fmt='%.12g')

    def closeEvent(self, event):
        self.worker.compiler.stopped.set()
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

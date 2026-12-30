# -*- coding: utf-8 -*-
"""
Coordinate systems
------------------

.. imagezoom:: _images/axes.png
   :align: right

The following coordinate systems are considered (always right-handed):

1) *The global coordinate system*. It is arbitrary (user-defined) with one
   requirement driven by code simplification: Z-axis is vertical. For example,
   the system origin of Alba synchrotron is in the center of the ring at the
   ground level with Y-axis northward, Z upright and the units in mm.

   .. note::
       The positions of all optical elements, sources, screens etc. are given
       in the global coordinate system. This feature simplifies the beamline
       alignment when 3D CAD models are available.

2) *The local systems*.

   a) *of the beamline*. The local Y direction (the direction of the source)
      is determined by *azimuth* parameter of
      :class:`~xrt.backends.raycing.BeamLine` -- the angle measured cw from the
      global Y axis. The local beamline Z is also vertical and upward. The
      local beamline X is to the right. At *azimuth* = 0 the global system and
      the local beamline system are parallel to each other. In most of the
      supplied examples the global system and the local beamline system
      coincide.

   b) *of an optical element*. The origin is on the optical surface. Z is
      out-of-surface. At pitch, roll and yaw all zeros the local oe system
      and the local beamline system are parallel to each other.

      .. note::
          Pitch, roll and yaw rotations (correspondingly: Rx, Ry and Rz) are
          defined relative to the local axes of the optical element. The local
          axes rotate together with the optical element!

      .. note::
          The rotations are done in the following default sequence: yaw, roll,
          pitch. It can be changed by the user for any particular optical
          element. Sometimes it is necessary to define misalignment angles in
          addition to the positional angles. Because rotations do not commute,
          an extra set of angles may become unavoidable, which are applied
          after the positional rotations.
          See :class:`~xrt.backends.raycing.oes.OE`.

      The user-supplied functions for the surface height (z) and the normal as
      functions of (x, y) are defined in the local oe system.

   c) *of other beamline elements: sources, apertures, screens*. Z is upward
      and Y is along the beam line. The origin is given by the user. Usually it
      is on the original beam line.

xrt sequentially transforms beams (instances of
:class:`~xrt.backends.raycing.sources.Beam`) -- containers of arrays which hold
beam properties for each ray. Geometrical beam properties such as *x, y, z*
(ray origins) and *a, b, c* (directional cosines) as well as polarization
characteristics depend on the above coordinate systems. Therefore, beams are
usually represented by two different objects: one in the global and one in a
local system.

Units
-----

For the internal calculations, lengths are assumed to be in mm, although for
reflection geometries and simple Bragg cases (thick crystals) this convention
is not used. Angles are unitless (radians). Energy is in eV.

For plotting, the user may select units and conversion factors. The latter are
usually automatically deduced from the units.

.. _raycing-beam-categories:

Beam categories
---------------

Each ray in the beam carries an integer ``state`` defined by its propagation
status:

**0**: ``undefined``
    No valid propagation state is assigned. This is used for newly created
    beams.

**1**: ``good``
    Intersected the element within its working optical area.

**2**: ``out``
    Intersected the physical surface outside the working optical area,
    i.e. outside of a metal stripe on a mirror.

**3**: ``over``
    Propagated past the element without intersection.

**-NN**: ``dead``
    Lost (absorbed) at the beamline element with ``lostNum=-NN``. Dead rays
    remain in the beam arrays but are excluded from further
    propagation.

This distinction simplifies the adjustment of entrance and exit slits. The
user supplies `physical` and `optical` limits, where the latter is used to
define the ``out`` category (for rays between `physical` and `optical` limits).
An alarm is triggered if the fraction of dead rays exceeds a specified level.

.. _scriptingRaycing:

Scripting in python
-------------------

The user of :mod:`~xrt.backends.raycing` must do the following:

1) Instantiate class :class:`~xrt.backends.raycing.BeamLine` and fill it with
   sources, optical elements, screens etc.
2) Create a module-level function that returns a dictionary of beams -- the
   instances of :class:`~xrt.backends.raycing.sources.Beam`. Assign this
   function to the module variable `xrt.backends.raycing.run.run_process`.
   The beams should be obtained by the methods shine() of a source, expose() of
   a screen, reflect() or multiple_reflect() of an optical element, propagate()
   of an aperture.
3) Use the keys in this dictionary for creating the plots (instances of
   :class:`~xrt.plotter.XYCPlot`). Note that at the time of instantiation the
   plots are just empty placeholders for the future 2D and 1D histograms.
4) Run :func:`~xrt.runner.run_ray_tracing()` function for the created plots.

Additionally, the user may define a generator that will run a loop of ray
tracing jobs for changing geometry settings (mimics a real scan) or for
different material properties etc. The generator should modify the beamline
elements and output file names of the plots before *yield*. After the *yield*
the plots are ready and the generator may use their fields, e.g. *intensity* or
*dE* or *dy* or others to prepare a scan plot. Typically, this sequence is
contained within a loop; after the loop the user may prepare the final scan
plot using matplotlib functionality. The generator is passed to
:func:`~xrt.runner.run_ray_tracing()` as a parameter.

Consider an example of a generator::

    def energy_scan(beamLine, plots, energies):
        flux = np.zeros_like(energies)
        try:
            trapz = np.trapezoid
        except AttributeError:
            trapz = np.trapz
        for ie, e in enumerate(energies):
            print(f'energy {e:.1f} eV, {ie+1} of {len(energies)}')
            beamLine.fixedEnergy = e
            beamLine.source.eMin = e - 0.5  # defines 1 eV energy band
            beamLine.source.eMax = e + 0.5
            for plot in plots:
                plot.saveName = [plot.baseName + f'-{ie}-{e:.1f}eV.png']

            yield
            # now all plots for this scan point are ready
            flux[ie] = plot.flux

        # now the whole scan is complete
        integratedFlux = trapz(flux, energies)
        print(f'total flux = {integratedFlux:.3g} ph/s')

        with open("ray_tracing_c.pickle", 'wb') as f:
            pickle.dump([energies, flux, integratedFlux], f)

        plt.plot(energies, flux)
        plt.show()

... and an example of passing this generator to
:func:`~xrt.runner.run_ray_tracing()`::

    def ray_study(nrays, repeats):
        beamLine = build_beamline(nrays)
        plots = define_plots(beamLine)
        energies = np.linspace(11800, 12600, 401)
        xrtr.run_ray_tracing(
            plots, repeats=repeats, beamLine=beamLine,
            generator=energy_scan, generatorArgs=[beamLine, plots, energies])

Find more generators in the supplied examples.
"""

from __future__ import print_function
import sys
# import os
import numpy as np
# from itertools import compress
from itertools import islice
from collections import OrderedDict
import re
import copy
import inspect
import uuid
import importlib
import json
import xml.etree.ElementTree as ET
import time

from .singletons import colorPrint, basestring, is_sequence, _VERBOSITY_
from .physconsts import SIE0, CH  # analysis:ignore

from ._flow_utils import (
    get_params, create_paramdict_oe, is_valid_uuid, parametrize,
    create_paramdict_mat, get_init_val, get_init_kwargs, get_obj_str,
    create_paramdict_fe, is_auto_align_value, get_auto_align_energy,
    normalize_string_input, normalize_ref, auto_units_angle,
    limited_source_rays, beam_input_ids)
from ._rotate import rotate_z, rotate_beam
from ._named_arrays import Center

_DEBUG_ = True  # If False, exceptions inside the module are ignored

LAYOUT_GLOW_KEY = 'xrtGlow'
LAYOUT_SCAN_KEY = 'scanDescription'
LAYOUT_METADATA_KEYS = {
    'Beams', 'Materials', 'FigureErrors', 'Stages', 'flow', 'plots',
    'run_ray_tracing', 'description', LAYOUT_GLOW_KEY}


def distance_xy(p1, p2):
    """Calculates 2D distance between p1 and p2. p1 and p2 are vectors of
    length >= 2."""
    return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)**0.5


def distance_xyz(p1, p2):
    """Calculates 2D distance between p1 and p2. p1 and p2 are vectors of
    length >= 3."""
    return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)**0.5


def global_to_virgin_local(bl, beam, lo, center=None, part=None):
    """Transforms *beam* from the global to the virgin (i.e. with pitch, roll
    and yaw all zeros) local system. The resulting local beam is *lo*. If
    *center* is provided, the rotation Rz is about it, otherwise is about the
    origin of *beam*. The beam arrays can be sliced by *part* indexing array.
    *bl* is an instance of :class:`BeamLine`"""
    if part is None:
        part = np.ones(beam.x.shape, dtype=bool)
    if center is None:
        center = [0, 0, 0]
    lo.x[part] = beam.x[part] - center[0]
    lo.y[part] = beam.y[part] - center[1]
    lo.z[part] = beam.z[part] - center[2]
    if isinstance(bl, BeamLine):
        a0, b0 = bl.sinAzimuth, bl.cosAzimuth
        if a0 == 0:
            lo.a[part] = beam.a[part]
            lo.b[part] = beam.b[part]
        else:
            lo.x[part], lo.y[part] = rotate_z(lo.x[part], lo.y[part], b0, a0)
            lo.a[part], lo.b[part] = \
                rotate_z(beam.a[part], beam.b[part], b0, a0)
        lo.c[part] = beam.c[part]  # unchanged
    elif isinstance(bl, (list, tuple)):
        lx, ly, lz = bl
        xyz = lo.x[part], lo.y[part], lo.z[part]
        lo.x[part], lo.y[part], lo.z[part] = (
            sum(c*b for c, b in zip(lx, xyz)),
            sum(c*b for c, b in zip(ly, xyz)),
            sum(c*b for c, b in zip(lz, xyz)))
        abc = beam.a[part], beam.b[part], beam.c[part]
        lo.a[part], lo.b[part], lo.c[part] = (
            sum(c*b for c, b in zip(lx, abc)),
            sum(c*b for c, b in zip(ly, abc)),
            sum(c*b for c, b in zip(lz, abc)))


def virgin_local_to_global(bl, vlb, center=None, part=None,
                           skip_xyz=False, skip_abc=False, is2ndXtal=False):
    """Transforms *vlb* from the virgin (i.e. with pitch, roll and yaw all
    zeros) local to the global system and overwrites the result to *vlb*. If
    *center* is provided, the rotation Rz is about it, otherwise is about the
    origin of *beam*. The beam arrays can be sliced by *part* indexing array.
    *bl* is an instance of :class:`BeamLine`"""
    if part is None:
        part = np.ones(vlb.x.shape, dtype=bool)
    a0, b0 = bl.sinAzimuth, bl.cosAzimuth
    if a0 != 0:
        if not skip_abc:
            vlb.a[part], vlb.b[part] = rotate_z(
                vlb.a[part], vlb.b[part], b0, -a0)
        if not skip_xyz:
            vlb.x[part], vlb.y[part] = rotate_z(
                vlb.x[part], vlb.y[part], b0, -a0)
    if (center is not None) and (not skip_xyz):
        vlb.x[part] += center[0]
        vlb.y[part] += center[1]
        vlb.z[part] += center[2]


def xyz_from_xz(obj, x=None, z=None):
    if isinstance(x, basestring) and isinstance(z, basestring):
        return 'auto'
    bl = obj.bl
    if isinstance(x, (list, tuple, np.ndarray)):
        norm = sum([xc**2 for xc in x])**0.5
        retx = [xc/norm for xc in x]
    else:
        if bl is None:
            retx = 1, 0, 0.
        else:
            retx = bl.cosAzimuth, -bl.sinAzimuth, 0.

    if isinstance(z, (list, tuple, np.ndarray)):
        norm = sum([zc**2 for zc in z])**0.5
        retz = [zc/norm for zc in z]
    else:
        retz = 0., 0., 1.

    xdotz = np.dot(retx, retz)
    if abs(xdotz) > 1e-8:
        try:
            objName = obj.name
        except AttributeError:
            objName = obj.__class__.__name__
        colorPrint('x and z must be orthogonal, got xz={0:.4e} for {1}'
                   .format(xdotz, objName), 'RED')
    rety = np.cross(retz, retx)
    return [retx, rety, retz]


def is_auto_align_required(oe):
    is_mounted = getattr(oe, 'mount', None) is not None
    if (not is_mounted and getattr(oe, '_pitch', None) == 'auto' and
            len(getattr(oe, 'targetE', ()) or ()) == 3 and
            hasattr(oe, 'get_diagnostics')):
        return True

    for name, foci in (('pAxis', ('f1',)),
                       ('parabolaAxis', ('f1', 'f2'))):
        value = getattr(oe, name, None)
        if (isinstance(value, str) and value == 'auto' and
                getattr(oe, '_' + name + 'Val', None) is None and
                all(getattr(oe, focus, None) is None for focus in foci)):
            return True

    needAutoAlign = False
    autoParams = ("_bragg",) if is_mounted else ("_center", "_pitch", "_bragg")
    for autoParam in autoParams:
        naParam = autoParam.strip("_")
        if hasattr(oe, autoParam) and hasattr(oe, naParam):
            if str(getattr(oe, autoParam)) == str(getattr(oe, naParam)):
                if _VERBOSITY_ > 20:
                    print(autoParam, str(getattr(oe, autoParam)),
                          naParam, str(getattr(oe, naParam)))
                needAutoAlign = True
                if _VERBOSITY_ > 10:
                    try:
                        objName = oe.name
                    except AttributeError:
                        objName = oe.__class__.__name__
                    print("{0}.{1} requires auto-calculation".format(
                        objName, naParam))
    return needAutoAlign


def _layout_project(layout):
    if isinstance(layout, dict) and 'Project' in layout:
        return layout['Project']
    return layout


def _decode_layout_scan_description(scanDescription):
    if scanDescription is None:
        return None
    if isinstance(scanDescription, str):
        scanDescription = scanDescription.strip()
        if not scanDescription:
            return None
        return json.loads(scanDescription)
    return copy.deepcopy(scanDescription)


def get_layout_scan_description(layout):
    project = _layout_project(layout)
    if not isinstance(project, dict):
        return None

    glowMeta = project.get(LAYOUT_GLOW_KEY)
    if not isinstance(glowMeta, dict):
        return None
    return _decode_layout_scan_description(glowMeta.get(LAYOUT_SCAN_KEY))


def set_layout_scan_description(layout, scanDescription):
    project = _layout_project(layout)
    if not isinstance(project, dict):
        return
    scanDescription = _decode_layout_scan_description(scanDescription)
    if scanDescription is None:
        project.pop(LAYOUT_GLOW_KEY, None)
        return
    glowMeta = project.get(LAYOUT_GLOW_KEY)
    if not isinstance(glowMeta, dict):
        glowMeta = OrderedDict()
    glowMeta[LAYOUT_SCAN_KEY] = scanDescription
    project[LAYOUT_GLOW_KEY] = glowMeta


def get_layout_beamline_name(project):
    project = _layout_project(project)
    if not isinstance(project, dict):
        return None
    for key, value in project.items():
        if key in LAYOUT_METADATA_KEYS or not isinstance(value, dict):
            continue
        objName = value.get('_object')
        if str(objName).endswith('.BeamLine'):
            return key
    for key, value in project.items():
        if key not in LAYOUT_METADATA_KEYS and isinstance(value, dict) and\
                'properties' in value:
            return key
    return next(islice(project.keys(), 2, 3), None)


class AlignmentBeam(object):
    def __init__(self):
        for prop in ['a', 'b', 'c', 'x', 'y', 'z', 'E']:
            setattr(self, prop, np.zeros(2))


class BeamLine(object):
    u"""
    Container class for beamline components. It also defines the beam line
    direction and height."""

    hiddenParams = {'serializationRays', 'fileName'}

    def __init__(self, azimuth=0., height=0., alignE='auto', fileName=None,
                 name='beamLine', description='', **kwargs):
        u"""
        *azimuth*: float
            Is counted in cw direction from the global Y axis. At
            *azimuth* = 0 the local Y coincides with the global Y.

        *height*: float
            Beamline height in the global system.

        *alignE*: float or 'auto'
            Energy for automatic alignment in [eV]. If 'auto', alignment energy
            is defined as the middle of the Source energy range.
            Plays a role if the *pitch* or *bragg* parameters of the energy
            dispersive optical elements were set to 'auto'.

        *fileName*: str, path-like or None
            Path to an XML or JSON beamline layout. The format is selected
            by the filename extension. Both formats restore beamline
            parameters, materials, figure errors, elements and the saved
            propagation flow using the same initialization logic.

            The loaded beamline is ready for propagation with
            :func:`~xrt.backends.raycing.run_process_from_file`.
            :meth:`glow` uses the loaded flow automatically. Loading itself
            does not trace rays; plots and the ray-tracing runner require
            separate setup.

            Relative paths are resolved against the current working directory.

            .. note::
                *fileName* is for scripted beamline construction only. In
                xrtQook, use **Load Beamline Layout** (Ctrl+L) to load a layout.


        """

        self.serializationRays = kwargs.pop('serializationRays', 5000)

        self.azimuth = azimuth
#        self.sinAzimuth = np.sin(azimuth)  # a0
#        self.cosAzimuth = np.cos(azimuth)  # b0
        self.height = height
        self.alignE = alignE
        self.sources = []
        self.oes = []
        self.slits = []
        self.screens = []
        self.alarms = []
        self.name = name
        self.description = description
        self.oesDict = OrderedDict()
        self.oenamesToUUIDs = {}  # Reverse lookup for oe names
        self.matnamesToUUIDs = {}  # Reverse lookup for mat names
        self.fenamesToUUIDs = {}
        self.stagenamesToUUIDs = {}
        self.stagesDict = OrderedDict()
        self.flow = []
        self.materialsDict = OrderedDict()
        self.beamsDict = OrderedDict()
        self.fesDict = OrderedDict()
        self.flowSource = 'legacy'
        self.forceAlign = False
        self.autoAlignEnabled = True
        self.beamsDictU = OrderedDict()
        self.flowU = OrderedDict()
        self.beamNamesDict = {}  # Used in run_process_from_file
        self.beamsRevDict = OrderedDict()
        self.beamsRevDictUsed = {}
        self.blViewer = None
        self.blExplorer = None
        self.statusSignal = None
        self.layoutStr = None
        self._layoutLoaded = False
        self.scanDescription = None
        if fileName:
            if str(fileName).lower().endswith("xml"):
                self.load_from_xml(fileName)
            elif str(fileName).lower().endswith("json"):
                self.load_from_json(fileName)

    @property
    def azimuth(self):
        return self._azimuth

    @azimuth.setter
    def azimuth(self, value):
        self._azimuth = auto_units_angle(value)
        self._azimuthInit = copy.deepcopy(value)
        self.sinAzimuth = float(np.sin(self._azimuth))
        self.cosAzimuth = float(np.cos(self._azimuth))

    def orient_along_global_Y(self, center='auto'):
        if center == 'auto':
            center0 = self.sources[0].center
        a0, b0 = self.sinAzimuth, self.cosAzimuth
        for oe in self.sources + self.oes + self.slits + self.screens:
            newC = [c-c0 for c, c0 in zip(oe.center, center0)]
            newC[0], newC[1] = rotate_z(newC[0], newC[1], b0, a0)
            oe.center = newC
            if hasattr(oe, 'jack1'):
                oe.jack1 = [c-c0 for c, c0 in zip(oe.jack1, center0)]
                oe.jack1[0], oe.jack1[1] = \
                    rotate_z(oe.jack1[0], oe.jack1[1], b0, a0)
            if hasattr(oe, 'jack2'):
                oe.jack2 = [c-c0 for c, c0 in zip(oe.jack2, center0)]
                oe.jack2[0], oe.jack2[1] = \
                    rotate_z(oe.jack2[0], oe.jack2[1], b0, a0)
            if hasattr(oe, 'jack3'):
                oe.jack3 = [c-c0 for c, c0 in zip(oe.jack3, center0)]
                oe.jack3[0], oe.jack3[1] = \
                    rotate_z(oe.jack3[0], oe.jack3[1], b0, a0)

        self.azimuth = 0

    def prepare_flow(self):
        def _warning(v1=None, v2=None):
            if v1 is None or v2 is None:
                addw = ""
            else:
                addw = "\nThis beam has been used for {0} and is attempted"\
                    " for {1}.".format(v1, v2)
            print("Warning: the flow seems corrupt. Make sure each propagation"
                  " method assigns returned beams to local variables." + addw)
        if self.flowSource != 'legacy':
            return
        frame = inspect.currentframe()
        localsDict = frame.f_back.f_locals
        globalsDict = frame.f_back.f_globals
        for objectName, memObject in globalsDict.items():
            if len(re.findall('raycing.materials', str(type(memObject)))) > 0:
                self.materialsDict[objectName] = memObject

        for objectName, memObject in localsDict.items():
            if len(re.findall('beams.Beam', str(type(memObject)))) > 0:
                self.beamsDict[objectName] = memObject
                self.beamsRevDict[id(memObject)] = objectName
            if objectName == 'outDict':
                for odObjectName, odMemObject in memObject.items():
                    self.beamsDict[odObjectName] = odMemObject
                    self.beamsRevDict[id(odMemObject)] = odObjectName
        if self.flow is not None and len(self.beamsRevDict) > 0:
            for segment in self.flow:
                for iseg in [2, 3]:
                    for argName, argVal in segment[iseg].items():
                        if len(re.findall('beam', str(argName))) > 0:
                            if iseg == 3:
                                if argVal in self.beamsRevDictUsed:
                                    _warning(self.beamsRevDictUsed[argVal],
                                             segment[0])
                                self.beamsRevDictUsed[argVal] = segment[0]
                            try:
                                segment[iseg][argName] =\
                                    self.beamsRevDict[argVal]
                            except KeyError:
                                segment[iseg][argName] = 'beamTmp'
                                _warning()
        self.flowSource = 'prepared_to_run'

    def auto_align(self, oe, beam):
        if not self.autoAlignEnabled:
            return
        if self.flowSource == 'Qook':
            self.forceAlign = True

        autoAxis = None
        for name, foci in (('pAxis', ('f1',)),
                           ('parabolaAxis', ('f1', 'f2'))):
            value = getattr(oe, name, None)
            if isinstance(value, str) and value == 'auto' and all(
                    getattr(oe, focus, None) is None for focus in foci):
                autoAxis = name
                break

        if not (self.forceAlign or is_auto_align_required(oe)):
            return

        autoCenter = [False] * 3
        autoPitch = autoBragg = False
        alignE = self._alignE if hasattr(self, '_alignE') else self.alignE

        is_mounted = getattr(oe, 'mount', None) is not None
        if not is_mounted and isinstance(getattr(oe, '_center', None), list):
            autoCenter = [isinstance(x, str) for x in oe._center]
#            autoCenter = ['auto' in str(x) for x in oe._center]

        if not is_mounted and hasattr(oe, '_pitch'):
            try:
                if is_auto_align_value(oe._pitch):
                    pitchAlignE = get_auto_align_energy(oe._pitch)
                    if pitchAlignE is not None:
                        alignE = pitchAlignE
                    autoPitch = True
            except Exception:
                print("Automatic Bragg angle calculation failed.")
                raise

        if hasattr(oe, '_bragg'):
            try:
                if is_auto_align_value(oe._bragg):
                    braggAlignE = get_auto_align_energy(oe._bragg)
                    if braggAlignE is not None:
                        alignE = braggAlignE
                    autoBragg = True
            except Exception:
                print("Automatic Bragg angle calculation failed.")
                raise

        if any(autoCenter) or autoPitch or autoBragg:
            good = (beam.state == 1) | (beam.state == 2)
            useCenterRay = (self.flowSource == 'Qook' and
                            len(beam.state) > 0 and beam.state[0] > 0)
            if useCenterRay:
                beam.state[0] = 1
            intensity = beam.Jss[good] + beam.Jpp[good]
            totalI = np.sum(intensity)
            inBeam = AlignmentBeam()
            for fieldName in ['x', 'y', 'z', 'a', 'b', 'c']:
                field = getattr(beam, fieldName)
                if totalI == 0:
                    fNorm = 1.
                else:
                    fNorm = np.sum(field[good] * intensity) / totalI
                try:
                    setattr(inBeam, fieldName,
                            np.ones(2) * fNorm)
                    if useCenterRay:
                        field[0] = fNorm
                        setattr(inBeam, fieldName, field)
                except Exception:
                    print("Cannot find direction for automatic alignment.")
                    raise

            dirNorm = np.sqrt(inBeam.a[0]**2 + inBeam.b[0]**2 + inBeam.c[0]**2)
            inBeam.a[0] /= dirNorm
            inBeam.b[0] /= dirNorm
            inBeam.c[0] /= dirNorm

            if useCenterRay:
                beam.a[0] /= dirNorm
                beam.b[0] /= dirNorm
                beam.c[0] /= dirNorm

        if any(autoCenter):
            centerList = copy.deepcopy(oe.center)
            bStartC = np.array([inBeam.x[0], inBeam.y[0], inBeam.z[0]])
            bStartDir = np.array([inBeam.a[0], inBeam.b[0], inBeam.c[0]])
            fixedCoord = np.where(np.invert(np.array(autoCenter)))[0]
            autoCoord = np.where(autoCenter)[0]
            for dim in fixedCoord:
                if np.abs(bStartDir[dim]) > 1e-3:
                    plNorm = np.squeeze(np.identity(3)[dim, :])
                    newCenter = bStartC - (np.dot(
                        bStartC, plNorm) - oe.center[dim]) /\
                        np.dot(bStartDir, plNorm) * bStartDir
                    if np.linalg.norm(newCenter - bStartC) > 0:
                        break
            for dim in autoCoord:
                centerList[dim] = newCenter[dim]
            oe._centerVal = Center(centerList)
            if _VERBOSITY_ > 0:
                print(oe.name, "center:", oe.center)

        if autoAxis is not None and (
                self.forceAlign or
                getattr(oe, '_' + autoAxis + 'Val', None) is None):
            axis = None
            try:
                upstream = self.oesDict[beam.parentId][0]
                axis = (np.asarray(oe.center, dtype=float) -
                        np.asarray(upstream.center, dtype=float))
            except (KeyError, TypeError, ValueError):
                pass

            valueName = '_' + autoAxis + 'Val'
            if axis is None or axis.shape != (3,) or \
                    not np.all(np.isfinite(axis)) or not np.linalg.norm(axis):
                axis = None

            # An unresolved axis uses the conic's existing flat fallback.
            setattr(oe, valueName, None if axis is None else axis.tolist())

        if (autoPitch and getattr(oe, '_pitch', None) == 'auto' and
                len(getattr(oe, 'targetE', ()) or ()) == 3 and
                hasattr(oe, 'get_diagnostics')):
            oe.get_diagnostics()
            if oe.includedAngle is not None:
                loBeam = copy.deepcopy(inBeam)
                global_to_virgin_local(self, inBeam, loBeam, center=oe.center)
                rotate_beam(loBeam, roll=-(oe.positionRoll + oe.roll),
                            yaw=-oe.yaw, pitch=0)
                alpha = np.radians(oe.includedAngle + oe.diffractionAngle)
                q = np.hypot(loBeam.b[0], loBeam.c[0])
                s = np.cos(alpha) / q if q else np.inf
                if np.isfinite(s) and abs(s) <= 1:
                    theta0 = np.arctan2(-loBeam.c[0], loBeam.b[0])
                    oe._pitchVal = np.arcsin(s) - theta0
                    if _VERBOSITY_ > 0:
                        print(oe.name, 'pitch:', oe.pitch)
                    if hasattr(oe, '_reset_pq'):
                        oe._reset_pq()
                    return
            oe._pitchVal = 0.
            print('{}: no grating pitch solution for targetE {}; using 0'.format(
                oe.name, oe.targetE))
            if hasattr(oe, '_reset_pq'):
                oe._reset_pq()
            return

        if autoBragg or autoPitch:
            if self.flowSource == 'Qook':
                inBeam.E[0] = alignE
            try:
                if is_sequence(oe.material):
                    mat = oe.material[oe.curSurface]
                else:
                    mat = oe.material
                if not hasattr(mat, 'get_Bragg_angle'):
                    if autoPitch:
                        oe._pitchVal = 0
                    elif autoBragg:
                        oe._braggVal = 0
                    if hasattr(oe, '_reset_pq'):
                        oe._reset_pq()
                    return
                braggT = mat.get_Bragg_angle(alignE)
                alphaT = 0.
                lauePitch = 0.
                if mat.kind == 'multilayer':
                    braggT += -mat.get_dtheta(alignE)
                else:
                    alphaT = 0 if oe.alpha is None else oe.alpha
                    if mat.geom.startswith('Laue'):
                        lauePitch = 0.5 * np.pi
                    else:
                        braggT += -mat.get_dtheta(alignE, alphaT)

                loBeam = copy.deepcopy(inBeam)  # Beam(copyFrom=inBeam)
                global_to_virgin_local(self, inBeam, loBeam, center=oe.center)
                rotate_beam(loBeam, roll=-(oe.positionRoll + oe.roll),
                            yaw=-oe.yaw, pitch=0)
                theta0 = np.arctan2(-loBeam.c[0], loBeam.b[0])
                th2pitch = np.sqrt(1. - loBeam.a[0]**2)
                targetPitch = np.arcsin(np.sin(braggT) / th2pitch) - theta0
                targetPitch += alphaT + lauePitch
                if autoBragg:
                    if autoPitch:
                        pitchInit = copy.deepcopy(
                            getattr(oe, '_pitchInit', oe._pitch))
                        oe.pitch = 0
                        oe._pitchInit = pitchInit
                    oe._braggVal = targetPitch - oe.pitch
                    oe.get_orientation()
                    if _VERBOSITY_ > 0:
                        print("{0}: Bragg={1} at E={2}".format(
                                oe.name, oe.bragg, alignE))
                else:  # autoPitch
                    oe._pitchVal = targetPitch
                    if _VERBOSITY_ > 0:
                        print(oe.name, "pitch:", oe.pitch)
            except Exception as e:
                if _DEBUG_:
                    raise e
                else:
                    pass

        if hasattr(oe, '_reset_pq'):
            oe._reset_pq()

    def propagate_flow(self, startFrom=0, signal=None):
        if self.oesDict is None or self.flow is None:
            return
        totalStages = len(self.flow[startFrom:])
        for iseg, segment in enumerate(self.flow[startFrom:]):
            segOE = self.oesDict[segment[0]][0]
            fArgs = OrderedDict()
            for inArg in segment[2].items():
                if inArg[0].startswith('beam'):
                    if inArg[1] is None:
                        inBeam = None
                        break
                    fArgs[inArg[0]] = self.beamsDict[inArg[1]]
                    inBeam = fArgs['beam']
                else:
                    fArgs[inArg[0]] = inArg[1]
            try:
                if inBeam is None:
                    continue
            except NameError:
                pass

            try:  # protection againt incorrect propagation parameters
                if signal is not None:
                    signalStr = "Propagation: {0} {1}(), %p% done.".format(
                        str(segment[0]),
                        str(segment[1]).split(".")[-1].strip(">").split(
                                " ")[0])
                    signal.emit((float(iseg+1)/float(totalStages), signalStr))
                    self.statusSignal =\
                        [signal, iseg+1, totalStages, signalStr]
            except Exception:
                pass

            try:
                outBeams = segment[1](segOE, **fArgs)
            except Exception:
                if _DEBUG_:
                    raise
                else:
                    continue

            if isinstance(outBeams, tuple):
                for outBeam, beamName in zip(list(outBeams),
                                             list(segment[3].values())):
                    self.beamsDict[beamName] = outBeam
            else:
                self.beamsDict[str(list(segment[3].values())[0])] = outBeams

    def sort_flow(self):
        visited = set()
        result = []
        newFlow = OrderedDict()

        def dfs(oeid):
            visited.add(oeid)
            for rcv in receivers.get(oeid, []):
                if rcv not in visited:
                    dfs(rcv)
            result.append(oeid)

        def distance(id1, id2):
            line1 = self.oesDict.get(id1)
            line2 = self.oesDict.get(id2)

            if line1 and line2:
                obj1 = line1[0]
                obj2 = line2[0]
            else:
                return 0

            try:
                centers = [
                    np.asarray([np.nan if coord == 'auto' else coord
                                for coord in getattr(obj, 'center', (0, 0, 0))],
                               dtype=float)
                    for obj in (obj1, obj2)]
                delta = centers[0] - centers[1]
                return np.linalg.norm(delta[np.isfinite(delta)])
            except (TypeError, ValueError):
                return 0

        receivers = {}
        for oeid, methods in self.flowU.items():
            for kwargs in methods.values():
                for sourceid in beam_input_ids(kwargs.get('beam')):
                    receivers.setdefault(sourceid, []).append(oeid)

        for sourceid, rcv in receivers.items():
            if sourceid in self.flowU:
                # The final traversal is reversed. Reverse ties here too so
                # coincident elements keep their order across stage updates.
                rcv.sort(key=lambda oid: distance(oid, sourceid))
                rcv.reverse()

        # In-place apertures filter the upstream beam read by farther
        # receivers. These dependencies also apply when receivers merge beams.
        siblings = [(sourceid, tuple(rcv)) for sourceid, rcv in receivers.items()
                    if sourceid in self.flowU]
        for sourceid, rcv in siblings:
            for i, oeid in enumerate(rcv):
                params = self.flowU[oeid].get('propagate')
                if (params is not None and not params.get('needNewGlobal') and
                        beam_input_ids(params.get('beam')) == (sourceid,)):
                    apertureDistance = distance(oeid, sourceid)
                    receivers.setdefault(oeid, []).extend(
                        receiver for receiver in rcv[:i]
                        if distance(receiver, sourceid) > apertureDistance)

        orphanRoots = []
        for oeid, methDict in self.flowU.items():
            for methName, kwargs in methDict.items():
                sources = beam_input_ids(kwargs.get('beam'))
                if methName != 'shine' and not any(
                        sourceid in self.flowU for sourceid in sources):
                    orphanRoots.append(oeid)
                break

        for oe in reversed(orphanRoots):
            if oe not in visited:
                dfs(oe)

        for oe in self.flowU:
            if oe not in visited:
                dfs(oe)

        for oeuuid in reversed(result):
            tmpRec = self.flowU.get(oeuuid)
            if tmpRec is not None:
                newFlow[oeuuid] = tmpRec

        self.flowU = newFlow

    def iter_oes_ordered(self):
        seen = set()

        for oeid in self.flowU.keys():
            oeLine = self.oesDict.get(oeid)
            if oeLine is not None and oeid not in seen:
                seen.add(oeid)
                yield oeid, oeLine

        for oeid, oeLine in self.oesDict.items():
            if oeid not in seen:
                yield oeid, oeLine

    def _normalized_ref_values(self, value, refKind):
        value = normalize_ref(value, self, refKind, target='uuid')
        if isinstance(value, dict):
            values = value.values()
        elif is_sequence(value):
            values = value
        else:
            values = (value,)
        return [v for v in values if v is not None and str(v) != 'None']

    def _clear_ref_value(self, value, refKind, refId):
        normValue = normalize_ref(value, self, refKind, target='uuid')
        if isinstance(normValue, dict):
            newValue = value.copy() if hasattr(value, 'copy') else dict(value)
            changed = False
            for key, item in normValue.items():
                if item == refId:
                    newValue[key] = None
                    changed = True
            return newValue if changed else value

        if is_sequence(normValue):
            changed = False
            newItems = []
            for oldItem, normItem in zip(value, normValue):
                if normItem == refId:
                    newItems.append(None)
                    changed = True
                else:
                    newItems.append(oldItem)
            if not changed:
                return value
            return tuple(newItems) if isinstance(value, tuple) else newItems

        return None if normValue == refId else value

    def _ref_contains(self, value, refKind, refId):
        return refId in self._normalized_ref_values(value, refKind)

    def sort_materials(self, matDict=None, fromJSON=False):
        visited = set()
        visiting = set()
        sortedMatList = []
        matDeps = ['tLayer', 'bLayer', 'coating', 'substrate']

        def get_index_deps(materialsIndex):
            if isinstance(materialsIndex, str):
                materialsIndex = parametrize(materialsIndex)
            if not isinstance(materialsIndex, dict):
                return []

            return self._normalized_ref_values(materialsIndex, 'material')

        def get_dep_obj(matObj):
            deps = []
            for attr in matDeps:
                if hasattr(matObj, attr):
                    deps.extend(self._normalized_ref_values(
                        getattr(matObj, attr), 'material'))
            if hasattr(matObj, 'materialsIndex'):
                deps.extend(get_index_deps(matObj.materialsIndex))
            return deps

        def get_dep_json(pDict):
            deps = []
            props = pDict.get('properties')
            if props is not None:
                for attr in matDeps:
                    v = props.get(attr)
                    if v is not None:
                        deps.extend(self._normalized_ref_values(
                            v, 'material'))
                materialsIndex = props.get('materialsIndex')
                if materialsIndex is not None:
                    deps.extend(get_index_deps(materialsIndex))
            return deps

        def dfs(mId, mProps):
            if mId in visited:
                return
            if mId in visiting:
                raise ValueError(
                    f"Circular dependency detected involving {mId}")
            visiting.add(mId)
            if mProps is not None:
                for dep in get_dependencies(mProps):
                    dfs(dep, matDict.get(dep))
            visiting.remove(mId)
            visited.add(mId)
            sortedMatList.append(mId)

        if matDict is None:
            matDict = self.materialsDict

        get_dependencies = get_dep_json if fromJSON else get_dep_obj

        for mId, mProps in matDict.items():
            dfs(mId, mProps)

        return sortedMatList

    def sort_figerrors(self, feDict=None, fromJSON=False):
        visited = set()
        visiting = set()
        sortedFEList = []
        feDeps = ['baseFE']

        def get_dep_obj(feObj):
            deps = []
            for attr in feDeps:
                if hasattr(feObj, attr):
                    deps.extend(self._normalized_ref_values(
                        getattr(feObj, attr), 'figureError'))
            return deps

        def get_dep_json(pDict):
            deps = []
            props = pDict.get('properties')
            if props is not None:
                for attr in feDeps:
                    v = props.get(attr)
                    if v is not None:
                        deps.extend(self._normalized_ref_values(
                            v, 'figureError'))
            return deps

        def dfs(mId, mProps):
            if mId in visited:
                return
            if mId in visiting:
                raise ValueError(
                    f"Circular dependency detected involving {mId}")
            visiting.add(mId)
            if mProps is not None:
                for dep in get_dependencies(mProps):
                    dfs(dep, feDict.get(dep))
            visiting.remove(mId)
            visited.add(mId)
            sortedFEList.append(mId)

        if feDict is None:
            feDict = self.fesDict

        get_dependencies = get_dep_json if fromJSON else get_dep_obj

        for mId, mProps in feDict.items():
            dfs(mId, mProps)

        return sortedFEList

    def register_stage(self, stage, *other_stages):
        """Register a frame or stage and its ancestors by UUID and name."""
        from .stages import MountingFrame

        pending = {}
        visiting = set()

        def visit(ancestor):
            if not isinstance(ancestor, MountingFrame):
                raise TypeError('expected a mounting frame or stage')
            stage_id = ancestor.uuid
            if stage_id in visiting:
                raise ValueError('A mount stack cannot contain a cycle')
            existing = self.stagesDict.get(stage_id, pending.get(stage_id))
            if existing is ancestor:
                return
            if existing is not None:
                raise ValueError(f'Duplicate stage UUID {stage_id!r}')
            visiting.add(stage_id)
            for parent in ancestor._mount_parents:
                visit(parent)
            visiting.remove(stage_id)
            pending[stage_id] = ancestor

        for mount in (stage,) + other_stages:
            visit(mount)
        for stage_id, item in pending.items():
            item.bl = self
            self.stagesDict[stage_id] = item
            item.name = item.name
        return stage

    def sort_stages(self):
        """Return mount UUIDs with supports before the frames they carry."""
        ordered = {}

        def visit(stage):
            if stage.uuid not in ordered:
                for parent in stage._mount_parents:
                    visit(parent)
                ordered[stage.uuid] = stage

        for stage in self.stagesDict.values():
            visit(stage)
        return list(ordered)

    def iter_stage_dependents(self, stage, *, include_stages=False):
        """Yield carried elements and, optionally, the intervening mounts."""
        affected = {stage}
        for stage_id in self.sort_stages():
            mount = self.stagesDict.get(stage_id)
            if mount is not None and affected.intersection(mount._mount_parents):
                affected.add(mount)
                if include_stages:
                    yield stage_id, mount
        for oeid, (element, *_) in self.oesDict.items():
            if getattr(element, 'mount', None) in affected:
                yield oeid, element

    def iter_crystal_dependents(self, matid, *, include_mounted=False):
        """Yield stages using a crystal and optionally the assemblies it moves."""
        for stage in self.stagesDict.values():
            crystal = getattr(stage, 'crystal', None)
            if self._ref_contains(crystal, 'material', matid):
                yield stage.uuid, stage
                if include_mounted and stage.positionUnit == 'eV':
                    yield from self.iter_stage_dependents(
                        stage, include_stages=True)

    def index_materials(self):  # materials and figure error objects
        def register_material(mat):
            if mat is None:
                return None

            originalMat = mat
            mat = normalize_ref(mat, self, 'material', target='object')
            if mat is None:
                return None
            if not hasattr(mat, 'uuid'):
                return normalize_ref(
                    originalMat, self, 'material', target='uuid')

            if hasattr(mat, 'materialsIndex'):
                for subMat in mat.materialsIndex.values():
                    subMatId = register_material(subMat)
                    if subMatId in materialsDict:
                        materialsDict.move_to_end(subMatId, last=False)

            for subAttr in ['tLayer', 'bLayer', 'coating', 'substrate']:
                if hasattr(mat, subAttr):
                    subMat = getattr(mat, subAttr)
                    subMatId = register_material(subMat)
                    if subMatId is not None:
                        if subMatId in materialsDict:
                            materialsDict.move_to_end(subMatId, last=False)
                        setattr(mat, subAttr, subMatId)

            if mat.uuid not in materialsDict:
                materialsDict[mat.uuid] = mat

            return mat.uuid

        def register_fe(fe):
            if fe is None:
                return None

            originalFE = fe
            fe = normalize_ref(fe, self, 'figureError', target='object')
            if fe is None:
                return None
            if not hasattr(fe, 'uuid'):
                return normalize_ref(
                    originalFE, self, 'figureError', target='uuid')

            if hasattr(fe, 'baseFE'):
                subFEId = register_fe(getattr(fe, 'baseFE', None))
                if subFEId is not None:
                    setattr(fe, 'baseFE', subFEId)

            if fe.uuid not in feDict:
                feDict[fe.uuid] = fe

            return fe.uuid

        materialsDict = OrderedDict()
        matNamesDict = OrderedDict()
        feDict = OrderedDict()
        feNamesDict = OrderedDict()

        rmats = importlib.import_module(
            '.materials', package='xrt.backends.raycing')
        rfe = importlib.import_module(
            '.figure_error', package='xrt.backends.raycing')
        for i in range(len(inspect.stack())):
            scr_globals = inspect.stack()[i][0].f_globals

            for objName, objInstance in scr_globals.items():
                if isinstance(objInstance, (rmats.Element, rmats.Material,
                                            rmats.Multilayer)):
                    objId = getattr(objInstance, 'uuid', None)
                    if is_valid_uuid(objId) and objId not in materialsDict:
                        materialsDict[objId] = objInstance
                elif isinstance(objInstance, (rfe.FigureErrorBase)):
                    objId = getattr(objInstance, 'uuid', None)
                    if is_valid_uuid(objId) and objId not in feDict:
                        feDict[objId] = objInstance

        for ename, eLine in self.oesDict.items():
            oe = eLine[0]
            for attr in ['material', 'material2']:
                if not hasattr(oe, attr):
                    continue

                attrMat = getattr(oe, attr)

                if is_sequence(attrMat):
                    new_val = [register_material(m) for m in attrMat]
                else:
                    new_val = register_material(attrMat)

                setattr(oe, attr, new_val)

            for attr in ['figureError']:
                if hasattr(oe, attr):
                    newFE = register_fe(getattr(oe, attr, None))
                    setattr(oe, attr, newFE)

        for stage in self.stagesDict.values():
            register_material(getattr(stage, 'crystal', None))

        self.materialsDict.update(materialsDict)
        usedNames = {mat.name for mat in self.materialsDict.values() if mat.name}
        for mat in self.materialsDict.values():
            name = baseName = mat.name or type(mat).__name__
            suffix = 2
            if not mat.name or name in matNamesDict:
                while name in usedNames:
                    name = f'{baseName}_{suffix}'
                    suffix += 1
            if mat.name != name:
                mat.name = name
            usedNames.add(name)
            matNamesDict[name] = mat.uuid
        self.matnamesToUUIDs.clear()
        self.matnamesToUUIDs.update(matNamesDict)
        self.fesDict.update(feDict)
        usedNames = {fe.name for fe in self.fesDict.values() if fe.name}
        for fe in self.fesDict.values():
            name = baseName = fe.name or type(fe).__name__
            suffix = 2
            if not fe.name or name in feNamesDict:
                while name in usedNames:
                    name = f'{baseName}_{suffix}'
                    suffix += 1
            if fe.name != name:
                fe.name = name
            usedNames.add(name)
            feNamesDict[name] = fe.uuid
        self.fenamesToUUIDs.clear()
        self.fenamesToUUIDs.update(feNamesDict)

    def glow(self, scale=[], centerAt='', startFrom=0, colorAxis=None,
             colorAxisLimits=None, generator=None, generatorArgs=[],
             mode='dynamic', epicsPrefix=None, epicsMap={},
             scanDescription=None, scan=None, alignYlocal=None,
             alignYglobal=None, **kwargs):
        r"""
        Opens the xrtGlow 3D viewer for the current beamline.


        *scale*: float or 3-sequence of floats
            Initial scene scale. A scalar applies the same factor to x, y and
            z.

        *centerAt*: str
            Name of the optical element or stage to center the initial view on.
            The view waits for its center to resolve if needed.

        *alignYlocal*, *alignYglobal*: str or None
            Name of the optical element whose outgoing beam should align with
            the view's Y axis. The former uses the element's local frame; the
            latter uses its virgin local frame. Specify at most one.

        *startFrom*: int
            Starting flow index used when replaying *generator* frames in
            xrtGlow, for example when recording a movie.

        *colorAxis*: str or None
            Initial beam quantity used for ray coloring, for example
            ``'energy'``.

        *colorAxisLimits*: 2-sequence of floats or None
            Initial lower and upper limits for *colorAxis*.

        *generator*: callable or None
            Optional generator factory for scan replay or movie recording. It
            is called as ``generator(*generatorArgs)`` and should follow the
            same yield-based pattern as in :func:`xrt.runner.run_ray_tracing`.

        *generatorArgs*: sequence
            Positional arguments passed to *generator*.

        *scanDescription*: dict, str or None
            Optional xrtGlow timeline scan recipe. A dict is used directly; a
            string may be a JSON file path or JSON text. If *generator* is not
            callable, it is interpreted as a scan description for convenient
            migration from previous ``generator=...`` movie scripts.

        *scan*: dict, str or None
            Alias for *scanDescription*.

        *mode*: {'dynamic', 'static'}
            Viewer mode. ``'dynamic'`` initializes xrtGlow from the beamline
            layout and enables interactive updates. ``'static'`` opens a
            snapshot view of the already traced rays. Defaults to
            ``'dynamic'``.

        *epicsPrefix*: str or None
            Optional EPICS prefix used by xrtGlow in dynamic mode.

        *epicsMap*: dict
            Optional EPICS PV name remapping used in dynamic mode.

        *kwargs*:
            Additional keyword arguments forwarded to
            :class:`xrt.gui.xrtGlow.xrtGlow`, for example ``sceneSettings``.


        """
        if alignYlocal is not None and alignYglobal is not None:
            raise ValueError("Specify only one of alignYlocal and "
                             "alignYglobal.")
        alignmentName = alignYlocal if alignYlocal is not None else alignYglobal
        initialAlignment = None
        if alignmentName is not None:
            alignmentUuid = self.oenamesToUUIDs.get(alignmentName)
            if alignmentUuid is None:
                raise ValueError("Unknown optical element {!r} for initial "
                                 "Y alignment.".format(alignmentName))
            alignmentMethod = ('toBeamLocal' if alignYlocal is not None else
                               'alignWithYGlobal')
            initialAlignment = (alignmentMethod, alignmentUuid)

        if scanDescription is None:
            scanDescription = scan
        if scanDescription is None:
            scanDescription = getattr(self, 'scanDescription', None)
        if generator is not None and not callable(generator):
            if scanDescription is None:
                scanDescription = generator
            generator = None
            generatorArgs = []
        if scanDescription is not None:
            kwargs['scanDescription'] = scanDescription

        if generator is not None:
            gen = generator(*generatorArgs)
            try:
                if sys.version_info < (3, 1):
                    gen.next()
                else:
                    next(gen)
            except StopIteration:
                return

        try:
            from ...gui import xrtGlow as xrtglow
        except ImportError as e:
            print("Cannot import xrtGlow. "
                  "If you run your script from an IDE, don't.")
            print(e)
            return

        if self._layoutLoaded:
            from ._flow_utils import run_process_from_file as run_process
        else:
            from .run import run_process
        with limited_source_rays(self, self.serializationRays):
            outDict = run_process(self)
        if self._layoutLoaded:
            # prepare_flow reads outDict from its caller to name the beams.
            self.prepare_flow()

        if mode not in ('static', 'dynamic'):
            raise ValueError("Unknown glow mode {!r}. Use 'static' or "
                             "'dynamic'.".format(mode))

        center_id = None
        if centerAt:
            center_id = (self.oenamesToUUIDs.get(centerAt) or
                         self.stagenamesToUUIDs.get(centerAt))
        if self.blViewer is None:
            app = xrtglow.qt.QApplication.instance()
            if app is None:
                app = xrtglow.qt.QApplication(sys.argv)
            if mode == 'dynamic':
                self.index_materials()
#                materialsDict = OrderedDict()
#                for ename, eLine in self.oesDict.items():
#                    oe = eLine[0]
#                    for attr in ['material', 'material2']:
#                        if hasattr(oe, attr):
#                            attrMat = getattr(oe, attr)
#                            if not is_sequence(attrMat):
#                                seqMat = (attrMat,)
#                            for newMat in seqMat:
#                                if newMat is not None and newMat.uuid not in\
#                                        materialsDict:
#                                    materialsDict[newMat.uuid] = newMat
#                                for subAttr in ['tlayer', 'blayer',
#                                                'coating', 'substrate']:
#                                    if hasattr(newMat, subAttr):
#                                        subMat = getattr(newMat, subAttr)
#                                        if subMat.uuid not in materialsDict:
#                                            materialsDict[subMat.uuid] = subMat
#                                            materialsDict.move_to_end(
#                                                    subMat.uuid,
#                                                    last=False)
#                self.materialsDict.update(materialsDict)
                _ = self.export_to_json()  # layoutStr is populated inside

                self.blViewer = xrtglow.xrtGlow(layout=self.layoutStr,
                                                epicsPrefix=epicsPrefix,
                                                epicsMap=dict(epicsMap),
                                                **kwargs)
            else:
                rayPath = self.export_to_glow()
                self.blViewer = xrtglow.xrtGlow(
                    rayPath, scanDescription=scanDescription)
                snapshot = self.blViewer.customGlWidget.beamline
                snapshot.stagesDict.update(self.stagesDict)
                snapshot.stagenamesToUUIDs.update(self.stagenamesToUUIDs)
                self.blViewer.updateStagesModel()
            self.blViewer.generator = generator
            self.blViewer.generatorArgs = generatorArgs
            self.blViewer.customGlWidget.generator = generator
            self.blViewer.setWindowTitle("xrtGlow")
            self.blViewer.startFrom = startFrom
            self.blViewer.bl = self
            if scale:
                try:
                    self.blViewer.updateScaleFromGL(scale)
                except Exception:
                    pass
            if colorAxis:
                try:
                    colorCB = self.blViewer.colorControls[0]
                    colorCB.setCurrentIndex(colorCB.findText(colorAxis))
                except Exception:
                    pass
            if colorAxisLimits:
                try:
                    self.blViewer.customGlWidget.colorMin, \
                        self.blViewer.customGlWidget.colorMax = \
                        colorAxisLimits
                    self.blViewer.changeColorAxis(None, newLimits=True)
                except Exception:
                    pass

            if initialAlignment is not None:
                self.blViewer.queuePostPropagationAction(*initialAlignment)
            if center_id is not None:
                self.blViewer.queuePostPropagationAction('centerEl', center_id)
            self.blViewer.show()
            sys.exit(app.exec_())
        else:
            if scanDescription is not None and hasattr(
                    self.blViewer, 'setScanDescription'):
                self.blViewer.setScanDescription(scanDescription)
            if initialAlignment is not None:
                self.blViewer.queuePostPropagationAction(*initialAlignment)
            if center_id is not None:
                self.blViewer.queuePostPropagationAction('centerEl', center_id)
            self.blViewer.show()

    def explore(self, plots=None, block=True, closePlots=True, *,
                scanDescription=None, sceneSettings=None):
        r"""
        Open the beamline in xrtQook with its embedded xrtGlow viewer.

        The explorer attempts to reconstruct the beamline structure created by
        ``build_beamline()``, derive its propagation flow from ``run_process()``,
        and index materials and figure errors from the Python context. Success
        is not guaranteed for highly customized scripts, particularly when
        user-defined classes or variables cannot be resolved by the explorer.

        *plots*: dict or None
            Serialized plot definitions from
            :func:`xrt.plotter.serialize_plots`. Used when creating an explorer
            if the layout has no plots.

        *block*: bool
            Whether to wait until the Qook session ends. Defaults to ``True``,
            which is recommended for standalone scripts, especially when
            Matplotlib uses a Qt backend. With ``closePlots=True``, existing
            Matplotlib figures are closed before entering the Qook event loop.

            For example::

                beamLine.explore(block=True)
                print("Qook session finished")

            With ``False``, return after opening Qook. Use this when integrating
            into an application whose Qt event loop is already running.

        *closePlots*: bool
            Close Matplotlib figures before entering a blocking event loop.
            Defaults to ``True``.

        *scanDescription*: dict or None
            Keyword-only Glow scan recipe or explicit frame dictionary, using
            the same format as ``glow(scanDescription=...)``. With ``None``,
            keep the imported or current scan.

        *sceneSettings*: dict or None
            Keyword-only Glow scene properties, for example ``scaleVec``,
            ``rotations`` and ``rayFlag``. Only supplied properties change;
            omitted properties retain their current values.

        Explicit Glow settings are applied after the layout and template scene
        are imported. Subsequent calls update the existing explorer's viewer.

        Returns the Qt event-loop exit code when blocking, otherwise ``None``.
        """
        if not isinstance(block, bool):
            block = True

        def caller_docstring():
            frame = inspect.currentframe()
            try:
                caller = (
                    frame.f_back.f_back if frame and frame.f_back else None)
                module = inspect.getmodule(caller)
                return inspect.getdoc(module)
            except Exception:
                return None

        try:
            from ...gui import xrtQook as xrtqook
        except ImportError as e:
            print("Cannot import xrtGlow. "
                  "If you run your script from an IDE, don't.")
            print(e)
            return

        from .run import run_process
        with limited_source_rays(self, self.serializationRays):
            outDict = run_process(self)

        namedBeams = {}
        beamLineBeams = getattr(self, 'beams', None)
        if isinstance(beamLineBeams, dict):
            namedBeams.update(beamLineBeams)
        if isinstance(outDict, dict):
            namedBeams.update(outDict)

        beamTagsById = {
            id(beam): (oeid, beamType)
            for oeid, outputs in self.beamsDictU.items()
            for beamType, beam in outputs.items()
            if beam is not None}
        for beamName, beam in namedBeams.items():
            beamTag = beamTagsById.get(id(beam))
            if beamTag is not None:
                self.beamNamesDict[str(beamName)] = beamTag

        app = xrtqook.qt.QApplication.instance()
        if app is None:
            app = xrtqook.qt.QApplication(sys.argv)

        if self.blExplorer is None:
            for oeLine in self.oesDict.values():
                oe = oeLine[0]
                for attrName in ('material', 'material2'):
                    if not hasattr(oe, attrName):
                        continue
                    attrValue = getattr(oe, attrName)
                    if is_sequence(attrValue):
                        setattr(oe, attrName, attrValue[0])
                    elif isinstance(attrValue, (list, tuple)):
                        setattr(oe, attrName, None)

            self.index_materials()
            layout = self.export_to_json()

            if not layout.get('description'):
                description = self.description or caller_docstring()
                if description:
                    layout['description'] = description

            if plots is not None and not layout['plots']:
                importedPlots = copy.deepcopy(plots)
                for plotProps in importedPlots.values():
                    beamName = plotProps.get('beam')
                    if isinstance(beamName, str):
                        beamTag = self.beamNamesDict.get(beamName)
                        if beamTag is not None:
                            plotProps['beam'] = beamTag
                layout['plots'].update(importedPlots)

            self.blExplorer = xrtqook.XrtQook(loadLayout=layout)
            self.blExplorer.setWindowTitle("xrtQook")

        glow = self.blExplorer.blViewer
        if scanDescription is not None:
            glow.setScanDescription(scanDescription)
        if sceneSettings is not None:
            glow.applySceneProperties(sceneSettings)
        self.blExplorer.show()

        if block:
            if closePlots:
                try:
                    import matplotlib.pyplot as plt
                    plt.close('all')
                except Exception:
                    pass
            return app.exec_()

    def export_to_glow(self, signal=None):
        def calc_weighted_center(beam):
            good = (beam.state == 1) | (beam.state == 2)
            intensity = beam.Jss[good] + beam.Jpp[good]
            totalI = np.sum(intensity)
            if totalI == 0:
                beam.wCenter = np.array([0., 0., 0.])
            else:
                beam.wCenter = np.array(
                    [np.sum(beam.x[good] * intensity),
                     np.sum(beam.y[good] * intensity),
                     np.sum(beam.z[good] * intensity)]) /\
                    totalI

        if self.flow is not None:
            beamDict = OrderedDict()
            rayPath = []
            outputBeamMatch = OrderedDict()
            oesDict = OrderedDict()
            totalStages = len(self.flow)
            for iseg, segment in enumerate(self.flow):
                try:
                    if signal is not None:
                        signalStr = "Processing {0} beams, %p% done.".format(
                            str(segment[0]))
                        signal.emit((float(iseg+1) / float(totalStages),
                                     signalStr))
                except Exception:
                    if _DEBUG_:
                        raise
                    else:
                        pass

                try:
                    methStr = str(segment[1])

                    oeStr = segment[0]
                    segOE = self.oesDict[oeStr][0]
                    if segOE is None:  # Protection from non-initialized OEs
                        continue
                    oesDict[oeStr] = self.oesDict[oeStr]
                    if 'beam' in segment[2].keys():
                        if str(segment[2]['beam']) == 'None':
                            continue
                        tmpBeamName = segment[2]['beam']
                        beamDict[tmpBeamName] = copy.deepcopy(
                            self.beamsDict[tmpBeamName])

                    if 'beamGlobal' in segment[3].keys():
                        outputBeamMatch[segment[3]['beamGlobal']] = oeStr

                    if len(re.findall('raycing.sou',
                                      str(type(segOE)).lower())):
                        gBeamName = segment[3]['beamGlobal']
                        beamDict[gBeamName] = self.beamsDict[gBeamName]
                        rayPath.append([oeStr, gBeamName, None, None])
                    elif len(re.findall(('expose'), methStr)) > 0 and\
                            len(re.findall(('expose_global'), methStr)) == 0:
                        gBeam = self.oesDict[oeStr][0].expose_global(
                            self.beamsDict[tmpBeamName])
                        gBeamName = '{}toGlobal'.format(
                            segment[3]['beamLocal'])
                        beamDict[gBeamName] = gBeam
                        if tmpBeamName in outputBeamMatch:
                            # if no good rays, the condition is False
                            rayPath.append([outputBeamMatch[tmpBeamName],
                                            tmpBeamName, oeStr, gBeamName])
                    elif len(re.findall(('double'), methStr)) +\
                            len(re.findall(('multiple'), methStr)) > 0:
                        lBeam1Name = segment[3]['beamLocal1']
                        gBeam = copy.deepcopy(self.beamsDict[lBeam1Name])
                        segOE.local_to_global(gBeam)
                        g1BeamName = '{}toGlobal'.format(lBeam1Name)
                        beamDict[g1BeamName] = gBeam
                        rayPath.append([outputBeamMatch[tmpBeamName],
                                        tmpBeamName, oeStr, g1BeamName])
                        gBeamName = segment[3]['beamGlobal']
                        beamDict[gBeamName] = self.beamsDict[gBeamName]
                        rayPath.append([oeStr, g1BeamName,
                                       oeStr, gBeamName])
                    elif len(re.findall(('propagate'), methStr)) > 0:
                        if 'beamGlobal' in segment[3].keys():
                            lBeam1Name = segment[3]['beamGlobal']
                            gBeamName = lBeam1Name
                        else:
                            lBeam1Name = segment[3]['beamLocal']
                            gBeamName = '{}toGlobal'.format(lBeam1Name)
                        gBeam = copy.deepcopy(self.beamsDict[lBeam1Name])
                        segOE.local_to_global(gBeam)
                        beamDict[gBeamName] = gBeam
                        rayPath.append([outputBeamMatch[tmpBeamName],
                                        tmpBeamName, oeStr, gBeamName])
                    else:
                        gBeamName = segment[3]['beamGlobal']
                        beamDict[gBeamName] = self.beamsDict[gBeamName]
                        rayPath.append([outputBeamMatch[tmpBeamName],
                                        tmpBeamName, oeStr, gBeamName])
                except Exception as e:
                    if _DEBUG_:
                        raise e
                    else:
                        continue

            for oeid, oeLine in self.iter_oes_ordered():
                oesDict.setdefault(oeid, oeLine)

        totalBeams = len(beamDict)
        for itBeam, tBeam in enumerate(beamDict.values()):
            if signal is not None:
                try:
                    signalStr = "Calculating trajectory, %p% done."
                    signal.emit((float(itBeam+1)/float(totalBeams), signalStr))
                except Exception:
                    if _DEBUG_:
                        raise
                    else:
                        pass
            if tBeam is not None:
                calc_weighted_center(tBeam)
        return [rayPath, beamDict, oesDict]

    def init_oe_from_json(self, elProps, isString=True):
        oeParams = elProps.get('properties')

        if elProps.get('_object') is None:
            return
        else:
            oeModuleStr, oeClass = elProps['_object'].rsplit('.', 1)
            try:
                oeModule = importlib.import_module(oeModuleStr)
            except ModuleNotFoundError:  # pre-packaging paths
                oeModuleStr, _ = oeModuleStr.rsplit('_', 1)
                try:
                    oeModule = importlib.import_module(oeModuleStr)
                except Exception as err:
                    print(oeClass, "Import problem:", err)
                    return 1

            defArgs = dict(get_params(f'{oeModuleStr}.{oeClass}'))

            if isString:
                initKWArgs = create_paramdict_oe(oeParams, defArgs, self)
            else:
                initKWArgs = oeParams

            if 'mount' in initKWArgs and 'bl' not in initKWArgs:
                initKWArgs = dict(initKWArgs, bl=self)
            try:
                _ = getattr(oeModule, oeClass)(**initKWArgs)
                initStatus = 0
            except Exception as err:  # TODO: Needs testing
                print(oeClass, "Init problem:", err)
                initStatus = 1
                # raise err

        self.oenamesToUUIDs[oeParams['name']] = oeParams['uuid']
        self.update_flow_from_json(oeParams['uuid'], elProps)

        return initStatus

    def delete_oe_by_id(self, elid):
        for oename, oeid in self.oenamesToUUIDs.items():
            if oeid == elid:
                del self.oenamesToUUIDs[oename]
                break

        if elid in self.flowU:
            del self.flowU[elid]
        for methods in self.flowU.values():
            for kwargs in methods.values():
                inputs = beam_input_ids(kwargs.get('beam'))
                if elid in inputs:
                    remaining = [source for source in inputs if source != elid]
                    kwargs['beam'] = remaining if len(remaining) > 1 else (
                        remaining[0] if remaining else None)

        if elid in self.beamsDictU:
            del self.beamsDictU[elid]

        for beamName, (oeid, _) in list(self.beamNamesDict.items()):
            if oeid == elid:
                del self.beamNamesDict[beamName]

        if elid in self.oesDict:
            del self.oesDict[elid]

    def delete_mat_by_id(self, matid):
        """Clear material references and return the affected stage assemblies."""
        if matid not in self.materialsDict:
            for matname, tmpid in list(self.matnamesToUUIDs.items()):
                if tmpid == matid:
                    del self.matnamesToUUIDs[matname]
                    break
            return {}

        affected = dict(self.iter_crystal_dependents(
            matid, include_mounted=True))
        for _, stage in self.iter_crystal_dependents(matid):
            stage._drop_crystal()

        for elid, elLine in self.oesDict.items():
            elObj = elLine[0]
            for prop in ['material', 'material2']:
                if hasattr(elObj, prop):
                    newValue = self._clear_ref_value(
                        getattr(elObj, prop), 'material', matid)
                    setattr(elObj, prop, newValue)

        for tmpid, matobj in list(self.materialsDict.items()):
            for prop in ['tLayer', 'bLayer', 'coating', 'substrate']:
                if hasattr(matobj, prop):
                    newValue = self._clear_ref_value(
                        getattr(matobj, prop), 'material', matid)
                    setattr(matobj, prop, newValue)
            if hasattr(matobj, 'materialsIndex'):
                matobj.materialsIndex = self._clear_ref_value(
                    matobj.materialsIndex, 'material', matid)

        for matname, tmpid in list(self.matnamesToUUIDs.items()):
            if tmpid == matid:
                del self.matnamesToUUIDs[matname]
                break

        if matid in self.materialsDict:
            del self.materialsDict[matid]
        return affected

    def delete_stage_by_id(self, stage_id):
        """Detach children, remove the stage and return its former dependents."""
        from .stages import (
            MOUNT_FIELDS, MOUNT_REFERENCE_FIELDS, MountingFrame, Pose)

        stage = self.stagesDict.get(stage_id)
        if stage is None:
            return []

        affected = list(self.iter_stage_dependents(stage, include_stages=True))
        for _, child in affected:
            if isinstance(child, MountingFrame):
                removed = {key: None for key in MOUNT_FIELDS
                           if self._ref_contains(getattr(child, key),
                                                 'stage', stage_id)}
                if not removed:
                    continue
                pose = child.globalPose
                if not child._set_mounts(removed):
                    child._set_mounts(dict.fromkeys(MOUNT_REFERENCE_FIELDS))
                if child.mount is None:
                    child.center = pose.center
                    child.orientation = pose.orientation
                else:
                    parent = child._parent_pose()
                    child.mountOffset = Pose.from_matrix(
                        np.linalg.solve(parent.matrix, pose.matrix))
            else:
                mount = self._clear_ref_value(child.mount, 'stage', stage_id)
                if mount is not child.mount:
                    child.mount = mount

        del self.stagesDict[stage_id]
        self.stagenamesToUUIDs.pop(stage.name, None)
        stage.bl = None
        return affected

    def delete_fe_by_id(self, feid):
        if feid not in self.fesDict:
            for fename, tmpid in list(self.fenamesToUUIDs.items()):
                if tmpid == feid:
                    del self.fenamesToUUIDs[fename]
                    break
            return

        for elid, elLine in self.oesDict.items():
            elObj = elLine[0]
            for prop in ['figureError']:
                if hasattr(elObj, prop):
                    newValue = self._clear_ref_value(
                        getattr(elObj, prop), 'figureError', feid)
                    setattr(elObj, prop, newValue)

        for tmpid, feobj in list(self.fesDict.items()):
            for prop in ['baseFE']:
                if hasattr(feobj, prop):
                    newValue = self._clear_ref_value(
                        getattr(feobj, prop), 'figureError', feid)
                    setattr(feobj, prop, newValue)

        for fename, tmpid in list(self.fenamesToUUIDs.items()):
            if tmpid == feid:
                del self.fenamesToUUIDs[fename]
                break

        if feid in self.fesDict:
            del self.fesDict[feid]

    def update_flow_from_json(self, oeid, methDict):
        for methStr, methArgs in methDict.items():
            if methStr in ['properties', '_object']:
                continue
            else:
                fArgs = {}
                for argName, argVal in (methArgs.get('parameters') or {}).items():
                    if argName == "beam":
                        inputs = []
                        for beamRef in beam_input_ids(argVal):
                            if is_valid_uuid(beamRef):
                                inputs.append(beamRef)
                            else:
                                beamTag = self.beamNamesDict.get(str(beamRef))
                                if beamTag is None:
                                    print(beamRef, "missing in beamNamesDict")
                                    return
                                inputs.append(beamTag[0])
                        fArgs[argName] = inputs if len(inputs) > 1 else (
                            inputs[0] if inputs else None)
                    else:
                        fArgs[argName] = parametrize(argVal)

                self.flowU[oeid] = {methStr: fArgs}
                if 'output' in methArgs:
                    self.beamsDictU[oeid] = {}
                    for beamType, beamName in methArgs['output'].items():
                        self.beamNamesDict[str(beamName)] = (oeid, beamType)
                        self.beamsDictU[oeid][beamType] = None
                    break  # Normally just one method per element.

    def populate_oes_dict_from_json(self, dictIn):
        if not isinstance(dictIn, dict):
            return
        for elName, elProps in dictIn.items():
            if elName in ['properties', '_object']:
                continue
            if is_valid_uuid(elName):
                elKey = elName
                if 'name' not in elProps['properties']:
                    tmpName = "{}_{}".format(
                            str(dictIn['_object']).split('.')[-1],
                            np.random.randint(1000, 9999))
                    elProps['properties']['name'] = tmpName
                # TODO: check if the name is unique
#                self.oenamesToUUIDs[elProps['properties']['name']] = elKey
            else:
                elKey = str(uuid.uuid4())
                elProps['properties']['name'] = elName
            elProps['properties']['uuid'] = elKey
            _ = self.init_oe_from_json(elProps)  # oesDict populated in oe init

        for elName, eluuid in self.oenamesToUUIDs.items():
            if elName in dictIn:
                dictIn[eluuid] = dictIn.pop(elName)

    def init_material_from_json(self, matName, dictIn):
        matModule, matClass = dictIn['_object'].rsplit('.', 1)
        matModule = importlib.import_module(matModule)
        matParams = dictIn['properties']

        defArgs = dict(get_params(dictIn['_object']))
        initKWArgs = create_paramdict_mat(matParams, defArgs, self)

        if is_valid_uuid(matName):
            initKWArgs['uuid'] = matName
        else:
            initKWArgs['name'] = matName

        matObject = None
        initKWArgs['bl'] = self
        max_retries = 5
        delay = 0.001
        for retry in range(max_retries):
            try:
                matClass = getattr(matModule, matClass, None)
                if matClass is None:
                    return 1
                matObject = matClass(**initKWArgs)
                initStatus = 0
                break
    #            print("Initalized", matObject, initKWArgs)
            except FileNotFoundError:
                delay *= 5
                print("File read retry", retry, "delay", delay, "s")
                time.sleep(delay)
            except Exception as e:
                matObject = getattr(matModule, "EmptyMaterial")()
                matObject.uuid = initKWArgs.get('uuid')
                matObject.name = initKWArgs.get('name')
                initStatus = 1
                print(matClass, "Init problem. Falling back to EmptyMaterial")
                print(e)
                break
    #            raise

        self.matnamesToUUIDs[matObject.name] = matObject.uuid
        self.materialsDict[matObject.uuid] = matObject
        return initStatus

    def populate_materials_dict_from_json(self, dictIn):
        if not isinstance(dictIn, dict):
            return

        matSorted = self.sort_materials(matDict=dictIn, fromJSON=True)

        for matName in matSorted:
            matProps = dictIn.get(matName)
            if matProps is not None:
                _ = self.init_material_from_json(matName, matProps)

    def init_fe_from_json(self, feName, dictIn):
        feModule, feClass = dictIn['_object'].rsplit('.', 1)
        feModule = importlib.import_module(feModule)
        feParams = dictIn['properties']

        defArgs = dict(get_params(dictIn['_object']))
        initKWArgs = create_paramdict_fe(feParams, defArgs, self)

        if is_valid_uuid(feName):
            initKWArgs['uuid'] = feName
        else:
            initKWArgs['name'] = feName

        feObject = None
        initKWArgs['bl'] = self
        feClass = getattr(feModule, feClass, None)

        if feClass is None:
            return 1

        feObject = feClass(**initKWArgs)
        initStatus = 0

        self.fenamesToUUIDs[feObject.name] = feObject.uuid
        self.fesDict[feObject.uuid] = feObject
        return initStatus

    def populate_figerrors_dict_from_json(self, dictIn):
        if not isinstance(dictIn, dict):
            return

        feSorted = self.sort_figerrors(feDict=dictIn, fromJSON=True)

        for feName in feSorted:
            feProps = dictIn.get(feName)
            if feProps is not None:
                _ = self.init_fe_from_json(feName, feProps)

    def init_stage_from_json(self, stage_id, record):
        """Create a frame or stage from a layout or worker message."""
        from .stages import MountingFrame, MOUNT_REFERENCE_FIELDS

        module, name = record['_object'].rsplit('.', 1)
        cls = getattr(importlib.import_module(module), name)
        if not issubclass(cls, MountingFrame):
            raise TypeError('Expected a mount class, got {!r}'.format(name))
        params = {}
        for key, value in record['properties'].items():
            if key == 'bl':
                continue
            if (key in MOUNT_REFERENCE_FIELDS or key == 'crystal') and \
                    isinstance(value, str):
                params[key] = None if value == 'None' else value
            else:
                params[key] = (value if key in ('name', 'uuid')
                               else parametrize(value))
        params['bl'] = self
        if is_valid_uuid(stage_id):
            params['uuid'] = stage_id
        elif stage_id is not None:
            params['name'] = stage_id
        return cls(**params)

    def populate_stages_dict_from_json(self, records):
        if not isinstance(records, dict):
            return
        from .stages import MOUNT_REFERENCE_FIELDS

        # Resolve parents after every mount has a UUID and name.
        mounts = []
        for stage_id, record in records.items():
            properties = record['properties'].copy()
            parents = {key: properties.pop(key) for key in MOUNT_REFERENCE_FIELDS
                       if key in properties}
            stage = self.init_stage_from_json(stage_id,
                                              dict(record, properties=properties))
            mounts.append((stage, parents))
        for stage, parents in mounts:
            stage._set_mounts(parents, strict=True, validate_pose=False)
        states = {}
        for stage, _ in mounts:
            if stage.mount2 is not None:
                stage.evaluate(states)

    def load_from_xml(self, openFileName):
        def xml_to_dict(element):
            # Recursively convert XML elements into a dictionary
            if len(element) == 0:  # Base case: if element has no children
                value = element.text
                if (element.tag in ('saveName', 'persistentName') and
                        isinstance(value, str)):
                    text = value.strip()
                    if (text.startswith('[') and text.endswith(']') and
                            isinstance(get_init_val(text), str)):
                        # Legacy filename wrapped in sequence brackets.
                        return text[1:-1].strip()
                return value

            result = OrderedDict()
            for child in element:
                result[child.tag] = xml_to_dict(child)

            return result

        with open(openFileName, "r", encoding="utf-8") as f:
            treeImport = ET.parse(f)

#        treeImport = ET.parse(openFileName)
        root = treeImport.getroot()
        xml_dict = OrderedDict()
        xml_dict[root.tag] = xml_to_dict(root)
        self.deserialize(xml_dict)

    def load_from_json(self, openFileName):
        with open(openFileName, 'r', encoding="utf-8") as file:
            data = json.load(file)
        self.deserialize(data)

    def deserialize(self, data):
        if 'Project' not in data:
            data = {'Project': data}

        self.layoutStr = data
        self.scanDescription = get_layout_scan_description(data)
        beamlineName = get_layout_beamline_name(data['Project'])
        self.name = beamlineName
        beamlineInitKWargs = data['Project'][beamlineName].get('properties')
        if beamlineInitKWargs is None:
            beamlineInitKWargs = {}

        for key, value in beamlineInitKWargs.items():
            setattr(self, key, get_init_val(value))

        matDict = data['Project'].get('Materials')
        if matDict is not None:
            self.populate_materials_dict_from_json(matDict)

        feDict = data['Project'].get('FigureErrors')
        if feDict is not None:
            self.populate_figerrors_dict_from_json(feDict)

        self.populate_stages_dict_from_json(data['Project'].get('Stages'))
        self.populate_oes_dict_from_json(data['Project'][beamlineName])
        if 'flow' in data['Project'].keys():
            self.flowU = data['Project']['flow']
        self._layoutLoaded = True

    def export_to_json(self):
        if self.stagesDict:
            self.index_materials()

        matDict = OrderedDict()
        feDict = OrderedDict()
        beamlineDict = OrderedDict()
        plotsDict = OrderedDict()
        runDict = None
        descriptionStr = None
        scanDescription = getattr(self, 'scanDescription', None)

        if self.layoutStr is not None:
            plotsDict = self.layoutStr['Project'].get('plots')
            runDict = self.layoutStr['Project'].get('run_ray_tracing')
            descriptionStr = self.layoutStr['Project'].get('description')
            layoutScanDescription = get_layout_scan_description(
                self.layoutStr)
            if layoutScanDescription is not None:
                scanDescription = layoutScanDescription

            if not isinstance(plotsDict, dict):
                plotsDict = {}

            if runDict is not None:
                runDict['beamLine'] = self.name

        for objName, objInstance in self.materialsDict.items():
            matRecord = OrderedDict()
            matRecord['properties'] = get_init_kwargs(objInstance,
                                                      compact=False)
            matRecord['_object'] = get_obj_str(objInstance)

            if not matRecord['properties']['name']:
                matRecord['properties']['name'] = objName
            field = objInstance.uuid if hasattr(
                    objInstance, 'uuid') else objName
            matDict[field] = matRecord

        for objName, objInstance in self.fesDict.items():
            feRecord = OrderedDict()
            feRecord['properties'] = get_init_kwargs(
                objInstance, compact=False, resolveAuto=False)
            feRecord['_object'] = get_obj_str(objInstance)

            if not feRecord['properties']['name']:
                feRecord['properties']['name'] = objName
            field = objInstance.uuid if hasattr(
                    objInstance, 'uuid') else objName
            feDict[field] = feRecord

        blArgs = get_init_kwargs(self, compact=False)
        blArgs['serializationRays'] = str(self.serializationRays)

        beamlineDict['properties'] = blArgs
        beamlineDict['_object'] = get_obj_str(self)

        for oeid, oeline in self.iter_oes_ordered():
            oeObj = oeline[0]
            if oeObj.name == "VirtualScreen":
                continue
            oeRecord = OrderedDict()
            oeRecord['properties'] = get_init_kwargs(oeObj, compact=True,
                                                     blname=self.name,
                                                     resolveAuto=False)
            oeRecord['_object'] = get_obj_str(oeObj)
            if 'name' not in oeRecord['properties']:
                tmpName = "{}_{}".format(
                        str(oeRecord['_object']).split('.')[-1],
                        np.random.randint(1000, 9999))
                oeRecord['properties']['name'] = tmpName
            beamlineDict[oeid] = oeRecord

#        beamsDict = {}
#
#        # TODO: replace with flowU?
#        for segment in self.flow:
#            method = segment[1]
#            module = method.__module__
#            class_name = method.__class__.__name__
#            method_name = method.__name__
#            methDict = OrderedDict()
#            methDict['_object'] = "{0}.{1}.{2}".format(module, class_name,
#                                                       method_name)
#            methDict['parameters'] = {k: str(v) for k, v
#                                      in segment[2].items()}
#            methDict['output'] = segment[3]
#            beamlineDict[segment[0]][method_name] = methDict
#            for bname in segment[3].values():
#                beamsDict[bname] = None

        projectDict = OrderedDict()
        projectDict['Beams'] = self.beamNamesDict
        projectDict['Materials'] = matDict
        projectDict[self.name] = beamlineDict
        projectDict['FigureErrors'] = feDict
        if self.stagesDict:
            projectDict['Stages'] = OrderedDict(
                (stage_id, dict(_object=get_obj_str(stage),
                                properties=get_init_kwargs(
                                    stage, compact=False, resolveAuto=False)))
                for stage_id, stage in self.stagesDict.items())
        projectDict['flow'] = normalize_string_input(self.flowU)

        if plotsDict is not None:
            for plot, props in plotsDict.items():
                for argName, argVal in props.items():
                    try:
                        isKnownBeam = argVal in self.beamNamesDict
                    except TypeError:
                        isKnownBeam = False
                    if argName == 'beam' and isKnownBeam:
                        props[argName] = self.beamNamesDict.get(argVal)
                        break
        projectDict['plots'] = plotsDict
        projectDict['run_ray_tracing'] = runDict
        projectDict['description'] = descriptionStr
        set_layout_scan_description(projectDict, scanDescription)
        self.scanDescription = scanDescription

        self.layoutStr = {'Project': projectDict}
#        print("EXPORT:", self.layoutStr)
        return projectDict

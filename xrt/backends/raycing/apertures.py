# -*- coding: utf-8 -*-
"""
Apertures
---------

.. autosummary::
   :signatures: none

    RectangularAperture
    RoundAperture
    RectangularBeamStop
    RoundBeamStop
    DoubleSlit
    DoubleBeamStop
    PolygonalAperture
    PolygonalBeamStop
    GridAperture
    GridBeamStop
    SiemensStar

Module :mod:`apertures` defines rectangular and round apertures and a set of
coplanar rectangular apertures. Rectangular apertures may have one or more
defining edges. For example, a simple obstacle, like a beam stop block would
have one edge, a block of front-end slits would have two edges at 90 degrees to
each other, and a collimator would have all four edges.

The classes have useful methods for getting divergence from the aperture size,
for setting divergence (calculating the aperture size given the divergence) and
for touching the beam with the aperture, i.e. calculating the minimum aperture
size that lets the whole beam through.

.. autoclass:: xrt.backends.raycing.apertures.RectangularAperture()
   :members: __init__, get_divergence, set_divergence, propagate, touch_beam,
             prepare_wave

.. autoclass:: xrt.backends.raycing.apertures.RoundAperture()
   :members: __init__, get_divergence, propagate

.. autoclass:: xrt.backends.raycing.apertures.RectangularBeamStop()

.. autoclass:: xrt.backends.raycing.apertures.RoundBeamStop()

.. autoclass:: xrt.backends.raycing.apertures.DoubleSlit()
   :members: __init__

.. autoclass:: xrt.backends.raycing.apertures.DoubleBeamStop()

.. autoclass:: xrt.backends.raycing.apertures.PolygonalAperture()
   :members: __init__

.. autoclass:: xrt.backends.raycing.apertures.PolygonalBeamStop()

.. autoclass:: xrt.backends.raycing.apertures.GridAperture()
   :members: __init__

.. autoclass:: xrt.backends.raycing.apertures.GridBeamStop()

.. autoclass:: xrt.backends.raycing.apertures.SiemensStar()
   :members: __init__
"""

import numpy as np
import inspect
from matplotlib.path import Path as mplPath
import copy
import logging
from .. import raycing
from . import sources as rs
from .physconsts import CHBAR
from .stages import Pose, set_mount, set_mount_offset
# from itertools import product

__author__ = "Konstantin Klementiev, Roman Chernikov"
__date__ = "1 Nov 2019"
__all__ = ('RectangularAperture', 'RectangularBeamStop', 'RoundAperture',
           'RoundBeamStop', 'DoubleSlit', 'DoubleBeamStop',
           'PolygonalAperture', 'PolygonalBeamStop', 'GridAperture',
           'GridBeamStop', 'SiemensStar')

_BLADE_ORDER = ('left', 'right', 'bottom', 'top')
_DEFAULT_RECTANGULAR_BLADES = {'left': -10, 'right': 10,
                               'bottom': -10, 'top': 10}
_DEFAULT_POLYGON_VERTICES = [(-10, -10), (-10, 10), (10, 10), (10, -10)]
_DEFAULT_RENDER_SIZE = {
    'slitThicknessFraction': None,
    'apertureBladeWidth': None,
    'apertureDefaultSpan': None,
    'apertureThickness': None,
}
_RENDER_OPTION_DEFAULTS = dict(style=None, color=None, thickness=None,
                               slitThicknessFraction=None,
                               apertureBladeWidth=None,
                               apertureDefaultSpan=None)
_RENDER_SIZE_EDITOR_HINT = {
    'editor': 'dict',
    'title': 'Aperture rendering size',
    'keyHeader': 'Setting',
    'valueHeader': 'Local value',
    'fixedKeys': tuple(_DEFAULT_RENDER_SIZE),
    'valueHint': {
        'type': 'float',
    },
}


def _normalize_outer_limits(value):
    limits = {} if value is None else dict(value)
    for axis, low, high in (('x', 'left', 'right'), ('z', 'bottom', 'top')):
        if axis in limits:
            lower, upper = limits[axis]
            limits.setdefault(low, lower)
            limits.setdefault(high, upper)
    edges = {edge: float(limits[edge]) for edge in _BLADE_ORDER
             if limits.get(edge) is not None}
    if any(np.isnan(value) for value in edges.values()):
        raise ValueError('Aperture outer limits must not be NaN.')
    for low, high in (('left', 'right'), ('bottom', 'top')):
        if low in edges and high in edges and edges[low] > edges[high]:
            raise ValueError(f'Aperture outer limits require {low} <= {high}.')
    return edges or None


_APERTURE_EDITOR_HINTS = {
    'renderSize': _RENDER_SIZE_EDITOR_HINT,
    'outerLimits': {
        'editor': 'dict',
        'title': 'Aperture outer limits',
        'keyHeader': 'Edge',
        'valueHeader': 'Local position (mm)',
        'fixedKeys': _BLADE_ORDER,
        'valueHint': {'type': 'float'},
        'normalizeMapping': _normalize_outer_limits,
        'preserveNone': True,
    },
}

allArguments = ('bl', 'name', 'center', 'blades', 'vertices',
                'outerLimits', 'x', 'z',
                'alarmLevel', 'r', 'shadeFraction',
                'dx', 'dz', 'px', 'pz', 'nx', 'nz',
                'nSpokes', 'rx', 'rz', 'phi0', 'vortex', 'vortexNradial',
                'renderStyle', 'renderSize', 'renderColor', 'renderOptions',
                'apertures', 'centerZs', 'dXs', 'dZs',
                'zActuator', 'mount', 'mountOffset')


class _ApertureBase:
    _renderOptionDefaults = _RENDER_OPTION_DEFAULTS

    @staticmethod
    def get_argument_editor_hint(argName):
        return _APERTURE_EDITOR_HINTS.get(argName)

    @property
    def outerLimits(self):
        return self._outerLimits

    @outerLimits.setter
    def outerLimits(self, value):
        try:
            self._outerLimits = _normalize_outer_limits(value)
        except (ArithmeticError, TypeError, ValueError) as error:
            if not hasattr(self, '_outerLimits'):
                raise
            logging.getLogger(__name__).warning(
                '%s: invalid outerLimits: %s', self.name, error)

    def _inside_outer_limits(self, x, z):
        limits = self.outerLimits
        return ((x >= limits.get('left', -np.inf)) &
                (x <= limits.get('right', np.inf)) &
                (z >= limits.get('bottom', -np.inf)) &
                (z <= limits.get('top', np.inf)))


class RectangularAperture(_ApertureBase):
    """Aperture as a combination of straight edges."""

    def __init__(self, bl=None, name='', center=[0, 0, 0],
                 kind=None, opening=None, x='auto', z='auto',
                 alarmLevel=None, renderStyle='mask',
                 blades=_DEFAULT_RECTANGULAR_BLADES,
                 renderSize=_DEFAULT_RENDER_SIZE,
                 mount=None, mountOffset=None, renderColor='auto',
                 outerLimits=None, renderOptions=None, **kwargs):
        """
        *bl*: instance of :class:`~xrt.backends.raycing.BeamLine`
            Container for beamline elements. Optical elements are added to its
            `slits` list.

        *name*: str
            User-specified name, can be used for diagnostics output.

        *center*: 3-sequence of floats
            3D point in global system.

        *mount*: :class:`~xrt.backends.raycing.stages.MountingFrame`, str or None
            Frame or stage carrying the whole aperture. While mounted,
            the center and axes are readouts of the composed world pose.

        *mountOffset*: :class:`~xrt.backends.raycing.stages.Pose` or None
            Aperture origin and orientation in the parent attachment frame.
            Defaults to identity on attachment. Blade coordinates stay local
            to the aperture.

        *blades*: dict or None
            Mapping of blade names to their positions relative to the aperture
            center. Supported keys are 'left', 'right', 'bottom' and 'top'.
            Missing keys mean that the corresponding blade is absent.

        *outerLimits*: dict or None
            Rectangular outer bounds in local millimetres from *center*, with
            the same keys as *blades*. Omitted or None edges are unbounded.
            Rays outside the bounds bypass the aperture. Beamstops invert the
            complete aperture mask. Legacy ``x`` and ``z`` pairs are accepted.

        *kind* and *opening*: sequence
            Compatibility API for existing scripts. *kind* defines any
            combination of 'top', 'bottom', 'left', 'right' and *opening*
            supplies the corresponding blade positions.

        *x, z*: 3-tuples or 'auto'.
            Normalized 3D vectors in the global system which determine the
            local x and z axes lying in the aperture plane. If *x* is 'auto',
            it is horizontal and normal to the beam line. If *z* is 'auto', it
            is vertical. Both *x* and *z* can also be set as instance
            attributes.

        *alarmLevel*: float or None.
            Allowed fraction of number of rays absorbed at the aperture
            relative to the number of incident rays. If exceeded, an alarm
            output is printed in the console.

        *renderOptions*: dict or None
            Glow settings for 'color', 'style', 'thickness' (mm) and the
            frame and blade dimensions from *renderSize*. The default color
            is copper. *renderStyle* and *renderSize* supply defaults for
            omitted style and size options.

        *renderStyle*: str
            Controls rendering style in xrtGlow. Can be either single-piece
            'mask' or a set of individual 'blades'.

        *renderSize*: dict
            Per-aperture xrtGlow size overrides. Missing keys and values set
            to None use the corresponding global scene setting.

        """
        self.bl = bl
        if bl is not None:
            if self not in bl.slits:
                bl.slits.append(self)
                self.ordinalNum = len(bl.slits)
                self.lostNum = -self.ordinalNum - 1000
        raycing.set_name(self, name)
#        if name not in [None, 'None', '']:
#            self.name = name
#        elif not hasattr(self, 'name'):
#            self.name = '{0}{1}'.format(self.__class__.__name__,
#                                        self.ordinalNum)
        if not hasattr(self, 'uuid'):  # uuid must not change on re-init
            self.uuid = kwargs['uuid'] if 'uuid' in kwargs else\
                str(raycing.uuid.uuid4())

        if bl is not None:
            if self.bl.flowSource != 'Qook0':
                bl.oesDict[self.uuid] = [self, 1]
                bl.oenamesToUUIDs[self.name] = self.uuid

        self._mount = None
        self.center = center
        self.set_orientation(x, z)
        set_mount_offset(self, mountOffset, strict=True)
        set_mount(self, mount, strict=True)

        self.limOptX = kwargs.get('limOptX', [-500, 500])
        self.limOptY = kwargs.get('limOptY', [-500, 500])
        self.limPhysX = raycing.Limits(kwargs.get('limPhysX', self.limOptX))
        self.limPhysY = raycing.Limits(kwargs.get('limPhysY', self.limOptY))
        self.shape = 'rect'
        self.spotLimits = [0, 0, 0, 0]
        self.renderStyle = renderStyle
        self.renderSize = dict(
            _DEFAULT_RENDER_SIZE if renderSize is None else renderSize)
        self.renderColor = renderColor
        self.renderOptions = dict(renderOptions or {})
        self.outerLimits = outerLimits

        self._blades = {}
        self._kind = []
        self._opening = []

        if kind is not None or opening is not None:
            if kind is None and opening is not None:
                if raycing.is_sequence(opening):
                    kind = list(_BLADE_ORDER[:len(opening)])
                else:
                    kind = [_BLADE_ORDER[0]]
            if isinstance(kind, str):
                self.kind = (kind,)
                self.opening = [opening, ]
            else:
                self.kind = kind
                self.opening = opening
        elif blades is not None:
            self.blades = blades
#            Opening = raycing.NamedArrayFactory(kind)
#            self.opening = Opening(opening)
        self.alarmLevel = alarmLevel
# For plotting footprint images with the envelope aperture:
        self.surface = name,
        self.isBeamStop = False
#        if opening is not None:
#            self.set_optical_limits()

    @property
    def x(self):
        return self.xyz[0] if self.mount is not None else self._x

    @x.setter
    def x(self, x):
        if self.mount is not None:
            return
        self._xInit = copy.copy(x)
        self._x = copy.copy(x)
        self._set_orientation()

    @property
    def blades(self):
        return copy.copy(self._blades)

    @blades.setter
    def blades(self, blades):
        if blades is None:
            self._blades = {}
        else:
            bladesDict = {key: value for key, value in dict(blades).items()
                          if value is not None}
            orderedBlades = {
                key: bladesDict[key]
                for key in _BLADE_ORDER if key in bladesDict}
            for key, value in bladesDict.items():
                if key not in orderedBlades:
                    orderedBlades[key] = value
            self._blades = orderedBlades
        self._kind = list(self._blades.keys())
        self._opening = list(self._blades.values())
        if self._blades:
            self.set_optical_limits()

    @property
    def kind(self):
        return self._kind

    @kind.setter
    def kind(self, kind):
        if isinstance(kind, dict):
            self.blades = kind
            return
        if kind is None:
            self._kind = []
        else:
            self._kind = [kind] if isinstance(kind, str) else\
                list(copy.copy(kind))
        if hasattr(self, '_opening'):
            self._sync_blades_from_legacy()

    @property
    def opening(self):
        return self._opening

    @opening.setter
    def opening(self, opening):
        if isinstance(opening, dict):
            opDict = self.blades
            for key, value in opening.items():
                opDict[key] = value
            self.blades = opDict
        else:
            if opening is None:
                self._opening = []
            elif raycing.is_sequence(opening):
                self._opening = list(copy.copy(opening))
            else:
                self._opening = [opening]
        if hasattr(self, '_kind') and self._opening is not None:
            self._sync_blades_from_legacy()

    @property
    def z(self):
        return self.xyz[2] if self.mount is not None else self._z

    @z.setter
    def z(self, z):
        if self.mount is not None:
            return
        self._zInit = copy.copy(z)
        self._z = copy.copy(z)
        self._set_orientation()

    _unmounted_center = raycing.center_property()

    @property
    def center(self):
        if self.mount is not None:
            return tuple(self.globalPose.center)
        return self._unmounted_center

    @center.setter
    def center(self, value):
        if self.mount is None:
            self._unmounted_center = value

    @property
    def mount(self):
        """Stage carrying this aperture, or None for independent placement."""
        return getattr(self, '_mount', None)

    @mount.setter
    def mount(self, value):
        set_mount(self, value)

    @property
    def mountOffset(self):
        """Fixed aperture pose relative to the stage's moving attachment."""
        return getattr(self, '_mountOffset', None)

    @mountOffset.setter
    def mountOffset(self, value):
        set_mount_offset(self, value)

    @property
    def globalPose(self):
        """World pose of the aperture origin and its local axes."""
        if self.mount is not None:
            return self.mount.mountPose @ self.mountOffset
        return Pose.from_xz(self.center, x=self.x, z=self.z)

    @property
    def y(self):
        return self.xyz[1] if self.mount is not None else self._y

    @y.setter
    def y(self, value):
        if self.mount is None:
            self._y = value

    @property
    def xyz(self):
        if self.mount is not None:
            return self.globalPose.orientation.matrix.T.tolist()
        return self._xyz

    @xyz.setter
    def xyz(self, value):
        if self.mount is None:
            self._xyz = value

    def _set_orientation(self):
        """Determines the local x, y and z as vectors in the global system."""
        if isinstance(self._x, raycing.basestring):
            self._x = None
        if isinstance(self._z, raycing.basestring):
            self._z = None
        self.xyz = raycing.xyz_from_xz(self, self._x, self._z)
        self._x, self.y, self._z = self.xyz

    def set_orientation(self, x=None, z=None):
        """Set both input axes before resolving the aperture orientation."""
        if self.mount is not None:
            return
        self._xInit = copy.copy(x)
        self._zInit = copy.copy(z)
        self._x = copy.copy(x)
        self._z = copy.copy(z)
        self._set_orientation()

    def _sync_blades_from_legacy(self):
        self._blades = self._legacy_blades_from_opening()
        if self._blades:
            self.set_optical_limits()

    def _legacy_blades_from_opening(self):
        return {
            key: value for key, value in zip(self._kind, self._opening)
            if value is not None}

    def set_optical_limits(self):
        """For plotting footprint images with the envelope aperture."""
        self._blades = self._legacy_blades_from_opening()
        for akind, d in self._blades.items():
            td = float(d)  # otherwise is of type 'numpy.float64' and
            # raycing.is_sequence(d) returns True which is unexpected.
            if akind.startswith('l'):
                self.limOptX[0] = td
            elif akind.startswith('r'):
                self.limOptX[1] = td
            elif akind.startswith('b'):
                self.limOptY[0] = td
            elif akind.startswith('t'):
                self.limOptY[1] = td

    def get_divergence(self, source):
        """Gets divergences given the blade openings."""
        sourceToAperture = ((self.center[0]-source.center[0])**2 +
                            (self.center[1]-source.center[1])**2 +
                            (self.center[2]-source.center[2])**2)**0.5
        divergence = []
        for d in self.blades.values():
            divergence.append(d / sourceToAperture)
        return divergence

    def set_divergence(self, source, divergence):
        """Gets the blade openings given divergences.
        *divergence* is a sequence corresponding to *kind*"""
        sourceToAperture = ((self.center[0]-source.center[0])**2 +
                            (self.center[1]-source.center[1])**2 +
                            (self.center[2]-source.center[2])**2)**0.5
        opening = []
        for div in divergence:
            if div > 0:
                sgn = 1
            else:
                sgn = -1
            opening.append(
                div*sourceToAperture + sgn*raycing.accuracyInPosition)
        self.blades = dict(zip(self.blades.keys(), opening))

    def _ray_frame(self):
        if self.mount is not None:
            pose = self.globalPose
            return pose.center, pose.orientation.matrix.T.tolist()
        axes = self.xyz
        return self.center, self.bl if axes == 'auto' else axes

    @staticmethod
    def _apply_mounted_frame(beam, center, axes, part):
        rotation = np.asarray(axes).T
        points = np.array([beam.x[part], beam.y[part], beam.z[part]])
        directions = np.array([beam.a[part], beam.b[part], beam.c[part]])
        beam.x[part], beam.y[part], beam.z[part] = (
            rotation @ points + np.asarray(center)[:, None])
        beam.a[part], beam.b[part], beam.c[part] = rotation @ directions

    def _restore_global_frame(self, beam, center, axes, part):
        if self.mount is not None:
            self._apply_mounted_frame(beam, center, axes, part)
        else:
            raycing.virgin_local_to_global(self.bl, beam, center, part)

    @raycing.append_to_flow_decorator
    def propagate(self, beam=None, needNewGlobal=False):
        """Assigns the "lost" value to *beam.state* array for the rays
        intercepted by the aperture. The "lost" value is
        ``-self.ordinalNum - 1000.``

        .. note::
            ``needNewGlobal`` is script-only and unavailable in the GUI.

        *needNewGlobal*: bool
            Script-only option. If True, returns
            ``(beamGlobal, beamLocal)`` instead of ``beamLocal``.
            The global beam is positioned at the aperture plane.
            xrtQook does not expose this option and ignores its value
            when importing layouts, using the default False.

        .. Returned values: beamLocal
        """
#        kwArgsIn = {'needNewGlobal': needNewGlobal}
#        if self.bl is not None:
#            if raycing.is_valid_uuid(beam):
#                kwArgsIn['beam'] = beam
#                beam = self.bl.beamsDictU[beam]['beamGlobal']
#            else:
#                kwArgsIn['beam'] = beam.parentId
#            self.bl.auto_align(self, beam)
        good = beam.state > 0
# beam in local coordinates
        lo = rs.Beam(copyFrom=beam)
        center, axes = self._ray_frame()
        raycing.global_to_virgin_local(axes, beam, lo, center, good)
        path = -lo.y[good] / lo.b[good]
        lo.x[good] += lo.a[good] * path
        lo.z[good] += lo.c[good] * path
        lo.path[good] += path

        badIndices = np.zeros(len(beam.x), dtype=bool)
        for akind, d in self.blades.items():
            if akind.startswith('l'):
                badIndices[good] = badIndices[good] | (lo.x[good] < d)
            elif akind.startswith('r'):
                badIndices[good] = badIndices[good] | (lo.x[good] > d)
            elif akind.startswith('b'):
                badIndices[good] = badIndices[good] | (lo.z[good] < d)
            elif akind.startswith('t'):
                badIndices[good] = badIndices[good] | (lo.z[good] > d)
        if self.outerLimits is not None:
            insideOuter = self._inside_outer_limits(lo.x[good], lo.z[good])
            badIndices[good] &= insideOuter
            if not self.isBeamStop:
                lo.state[good] = np.where(insideOuter, lo.state[good], 3)
        if self.isBeamStop:
            badIndices[good] = np.invert(badIndices[good])
        beam.state[badIndices] = self.lostNum
        lo.state[badIndices] = self.lostNum
        lo.y[good] = 0.

        if hasattr(lo, 'Es'):
            propPhase = np.exp(1e7j * (lo.E[good]/CHBAR) * path)
            lo.Es[good] *= propPhase
            lo.Ep[good] *= propPhase

        goodN = lo.state > 0
        if self.outerLimits is not None and not self.isBeamStop:
            goodN[good] &= insideOuter
        try:
            self.spotLimits = [min(self.spotLimits[0], lo.x[goodN].min()),
                               max(self.spotLimits[1], lo.x[goodN].max()),
                               min(self.spotLimits[2], lo.z[goodN].min()),
                               max(self.spotLimits[3], lo.z[goodN].max())]
        except ValueError:
            pass

        if self.alarmLevel is not None:
            raycing.check_alarm(self, good, beam)

#        self.bl.flowU[self.uuid] = {'method': self.propagate,
#                                    'kwArgsIn': kwArgsIn}

        if needNewGlobal:
            glo = rs.Beam(copyFrom=lo)
            if self.outerLimits is not None:
                glo.state[:] = beam.state
            self._restore_global_frame(glo, center, axes, good)
            raycing.append_to_flow(self.propagate, [glo, lo],
                                   inspect.currentframe())

#            self.bl.beamsDictU[self.uuid] = {'beamGlobal': glo,
#                                             'beamLocal': lo}

            return glo, lo
        else:
            raycing.append_to_flow(self.propagate, [lo],
                                   inspect.currentframe())

#            self.bl.beamsDictU[self.uuid] = {'beamLocal': lo}

            return lo

    propagate.hiddenParams = {'needNewGlobal'}

    def touch_beam(self, beam):
        """Adjusts the aperture (i.e. sets self.blades) so that it touches the
        *beam*."""
        good = (beam.state == 1) | (beam.state == 2)
#        good = beam.state > 0
# beam in local coordinates
        lo = rs.Beam(copyFrom=beam)
        center, axes = self._ray_frame()
        raycing.global_to_virgin_local(axes, beam, lo, center, good)
        lo.y[good] /= lo.b[good]
        if ('left' in self.blades) or ('right' in self.blades):
            lo.x[good] -= lo.a[good] * lo.y[good]
        if ('top' in self.blades) or ('bottom' in self.blades):
            lo.z[good] -= lo.c[good] * lo.y[good]
        locBlades = {}
        if good.sum() > 0:
            for akind, d in self.blades.items():
                if akind.startswith('l'):
                    locBlades[akind] = lo.x[good].min()
                elif akind.startswith('r'):
                    locBlades[akind] = lo.x[good].max()
                elif akind.startswith('t'):
                    locBlades[akind] = lo.z[good].max()
                elif akind.startswith('b'):
                    locBlades[akind] = lo.z[good].min()
                else:
                    continue
        self.blades = locBlades
        self.set_optical_limits()

    def local_to_global(self, glo, returnBeam=False, **kwargs):
        if self.mount is not None:
            center, axes = self._ray_frame()
            self._apply_mounted_frame(glo, center, axes, slice(None))
            return rs.Beam(copyFrom=glo) if returnBeam else None

        x, y, z = glo.x, glo.y, glo.z
        xglo = self.center[0] + x*self.x[0] + y*self.y[0] + z*self.z[0]
        yglo = self.center[1] + x*self.x[1] + y*self.y[1] + z*self.z[1]
        zglo = self.center[2] + x*self.x[2] + y*self.y[2] + z*self.z[2]
        glo.x, glo.y, glo.z = xglo, yglo, zglo
        a, b, c = glo.a, glo.b, glo.c
        aglo = a*self.x[0] + b*self.y[0] + c*self.z[0]
        bglo = a*self.x[1] + b*self.y[1] + c*self.z[1]
        cglo = a*self.x[2] + b*self.y[2] + c*self.z[2]
        glo.a, glo.b, glo.c = aglo, bglo, cglo

        if returnBeam:
            return rs.Beam(copyFrom=glo)
        # if returnBeam:
        #     retGlo = rs.Beam(copyFrom=glo)
        #     raycing.virgin_local_to_global(self.bl, retGlo,
        #                                    self.center, **kwargs)
        #     return retGlo
        # else:
        #     raycing.virgin_local_to_global(self.bl, glo, self.center, **kwargs)

    def prepare_wave(self, prevOE, nrays, rw=None):
        """Creates the beam arrays used in wave diffraction calculations.
        *prevOE* is the diffracting element: a descendant from
        :class:`~xrt.backends.raycing.oes.OE`,
        :class:`~xrt.backends.raycing.apertures.RectangularAperture` or
        :class:`~xrt.backends.raycing.apertures.RoundAperture`.
        *nrays* of samples are randomly distributed over the slit area.
        """
        if rw is None:
            from . import waves as rw

        nrays = int(nrays)
        wave = rs.Beam(nrays=nrays, forceState=1, withAmplitudes=True)
        xy = np.random.rand(nrays, 2)
        dX = self.limOptX[1] - self.limOptX[0]
        if dX > 100:
            raycing.colorPrint(
                "The X slit dimension {0} seems too big".format(dX), "RED")
        dZ = self.limOptY[1] - self.limOptY[0]
        if dZ > 100:
            raycing.colorPrint(
                "The Z slit dimension {0} seems too big".format(dZ), "RED")
        wave.x[:] = xy[:, 0] * dX + self.limOptX[0]
        wave.z[:] = xy[:, 1] * dZ + self.limOptY[0]
        wave.area = dX * dZ
        wave.dS = wave.area / nrays
        wave.toOE = self
        wave.parentId = self.uuid

        glo = rs.Beam(copyFrom=wave)
        self.local_to_global(glo)
        rw.prepare_wave(prevOE, wave, glo.x, glo.y, glo.z)
        return wave

    def propagate_wave(self, wave=None, beam=None, nrays='auto'):
        """
        Propagates the incoming *wave* through an aperture using the
        Kirchhoff diffraction theorem. Returned global and local beams can be
        used correspondingly for the consequent ray and wave propagation
        calculations.

        *wave*: Beam object
            Local beam on the surface of the previous optical element.

        *beam*: Beam object
            Incident global beam, only used for alignment purpose.

        *nrays*: 'auto' or int
            Dimension of the created wave. If 'auto' - the same as the incoming
            wave.


        .. Returned values: beamGlobal, beamLocal
        """
        from . import waves as rw
        waveSize = len(wave.x) if nrays == 'auto' else int(nrays)
        prevOE = self.bl.oesDict[wave.parentId][0]
        if raycing._VERBOSITY_ > 10:
            print("Diffract", self.name, " Prev OE:", prevOE.name)
        if self.bl is not None:
            if beam is not None:
                self.bl.auto_align(self, beam)
            elif 'source' in str(type(prevOE)):
                self.bl.auto_align(self, wave)
            else:
                self.bl.auto_align(self, prevOE.local_to_global(
                    wave, returnBeam=True))
        waveOnSelf = self.prepare_wave(prevOE, waveSize, rw=rw)
        if 'source' in str(type(prevOE)):
            retGlo = prevOE.shine(wave=waveOnSelf)
        else:
            retGlo = rw.diffract(wave, waveOnSelf)
        waveOnSelf.parentId = self.uuid
        return retGlo, waveOnSelf


class RectangularBeamStop(RectangularAperture):
    """Convenience class for RectangularAperture in beam-stop mode.

    In beam-stop mode the aperture mask is inverted. With finite
    *outerLimits*, rays beyond those bounds are also stopped.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.isBeamStop = True


class SetOfRectangularAperturesOnZActuator(RectangularAperture):
    """Implements a set of coplanar apertures with a Z actuator."""

    def __init__(self, bl=None, name='', center=[0, 0, 0], apertures=['',],
                 centerZs=[0,], dXs=[0,], dZs=[0,],
                 x='auto', z='auto', alarmLevel=None, blades=None,
                 zActuator=None, renderStyle='mask',
                 renderSize=_DEFAULT_RENDER_SIZE, renderColor='auto',
                 outerLimits=None, renderOptions=None, mount=None,
                 mountOffset=None, **kwargs):
        """
        *outerLimits*: dict or None
            Local rectangular bounds as in :class:`RectangularAperture`.

        *renderOptions*: dict or None
            Glow surface options as in :class:`RectangularAperture`.

        *apertures*: sequence of str
            Names of apertures. The last one must be one of 'bottom-edge' or
            'top-edge'.

        *centerZs*: sequence of float
            Z coordinates of the aperture centers relative to center[2].
            The last one specifies the edge.

        *dXs* and *dZs*: sequence of float
            Openings in x and z local axes which correspond to
            *apertures[:-1]*.

        *x, z*: 3-tuples or 'auto'.
            Normalized 3D vectors in the global system which determine the
            local x and z axes lying in the aperture plane. If *x* is 'auto',
            it is horizontal and normal to the beam line. If *z* is 'auto', it
            is vertical. Both *x* and *z* can also be set as instance
            attributes.


        """
        self.bl = bl
        if bl is not None:
            if self not in bl.slits:
                bl.slits.append(self)
                self.ordinalNum = len(bl.slits)
                self.lostNum = -self.ordinalNum - 1000
        raycing.set_name(self, name)
#        if name not in [None, 'None', '']:
#            self.name = name
#        elif not hasattr(self, 'name'):
#            self.name = '{0}{1}'.format(self.__class__.__name__,
#                                        self.ordinalNum)

        if not hasattr(self, 'uuid'):  # uuid must not change on re-init
            self.uuid = kwargs['uuid'] if 'uuid' in kwargs else\
                str(raycing.uuid.uuid4())

        if bl is not None:
            if self.bl.flowSource != 'Qook0':
                bl.oesDict[self.uuid] = [self, 1]

        self._mount = None
        self.center = center
        self.set_orientation(x, z)
        set_mount_offset(self, mountOffset, strict=True)
        set_mount(self, mount, strict=True)

        self.zActuator = center[2] if zActuator is None else zActuator
        self.z0 = center[2]
        self.apertures = apertures
        self.centerZs = centerZs
        self.dXs = dXs
        self.dZs = dZs
        self.zlims = None
        self.alarmLevel = alarmLevel
# For plotting footprint images:
        self.surface = self.apertures
        self.limOptX = [0, 0]
        self.limOptY = [0, 0]
        self.limOptX[0] = [-dx*0.5 for dx in dXs]
        self.limOptX[1] = [dx*0.5 for dx in dXs]
        self.limOptX[0].append(-500)
        self.limOptX[1].append(500)
        self.limPhysX = raycing.Limits(self.limOptX)
        self.limPhysY = raycing.Limits(self.limOptY)
        self.shape = 'rect'
        self.spotLimits = [0, 0, 0, 0]
        self.renderStyle = renderStyle
        self.renderSize = dict(
            _DEFAULT_RENDER_SIZE if renderSize is None else renderSize)
        self.renderColor = renderColor
        self.renderOptions = dict(renderOptions or {})
        self.outerLimits = outerLimits
        self.isBeamStop = False
        self._blades = {}
        self._kind = []
        self._opening = []
        if blades is not None:
            self.blades = blades

    def select_aperture(self, apertureName, targetZ):
        """Updates self.curAperture index and finds dz offset corresponding to
        the requested aperture."""
        ca = self.apertures.index(apertureName)
        self.curAperture = ca
        if ca < len(self.apertures) - 1:
            dx = self.dXs[ca] * 0.5
            dz = self.dZs[ca] * 0.5
            cz = targetZ - self.bl.height
            self.blades = {'left': -dx, 'right': dx,
                           'bottom': cz-dz, 'top': cz+dz}
            self.zActuator = self.z0 + targetZ - self.centerZs[ca]
        else:
            if self.apertures[-1] == 'top-edge':
                self.blades = {'bottom': self.centerZs[-1] - self.bl.height}
            elif self.apertures[-1] == 'bottom-edge':
                self.blades = {'top': self.centerZs[-1] - self.bl.height}
            else:
                raise ValueError('not "top-edge" nor "bottom-edge"!')
            self.zActuator = self.z0
        maxHalfdZ = max(self.dZs) * 0.5
        minZ = min(self.centerZs) + self.zActuator - self.z0
        maxZ = max(self.centerZs) + self.zActuator - self.z0
        self.zlims = [min(minZ, targetZ) - self.bl.height - maxHalfdZ,
                      max(maxZ, targetZ) - self.bl.height + maxHalfdZ]
        self.set_optical_limits()

    def set_optical_limits(self):
        """For plotting footprint images with the envelope apertures."""
        addToCz = -self.bl.height + self.zActuator - self.z0
        self.limOptY[0] = \
            [cz + addToCz - dz*0.5 for cz, dz in zip(self.centerZs, self.dZs)]
        self.limOptY[1] = \
            [cz + addToCz + dz*0.5 for cz, dz in zip(self.centerZs, self.dZs)]
        self.limOptY[0].append(self.centerZs[-1] + addToCz)
        self.limOptY[1].append(200)


class RoundAperture(_ApertureBase):
    """Round aperture meant to represent a pipe or a flange."""

    def __init__(self, bl=None, name='',
                 center=[0, 0, 0], r=1, x='auto', z='auto', alarmLevel=None,
                 renderSize=_DEFAULT_RENDER_SIZE, renderColor='auto',
                 outerLimits=None, renderOptions=None, mount=None,
                 mountOffset=None, **kwargs):
        """ A round aperture aperture.

        *r* is the radius of the opening.

        *mount*: :class:`~xrt.backends.raycing.stages.MountingFrame`, str or None
            Frame or stage carrying the aperture.

        *mountOffset*: :class:`~xrt.backends.raycing.stages.Pose`, dict or None
            Center and orientation of the aperture relative to the parent's
            attachment.

        *outerLimits*: dict or None
            Local rectangular bounds as in :class:`RectangularAperture`.

        *renderOptions*: dict or None
            Glow surface options as in :class:`RectangularAperture`.

        *x, z*: 3-tuples or 'auto'.
            Normalized 3D vectors in the global system which determine the
            local x and z axes lying in the aperture plane. If *x* is 'auto',
            it is horizontal and normal to the beam line. If *z* is 'auto', it
            is vertical. Both *x* and *z* can also be set as instance
            attributes.


        """
        self.bl = bl
        if bl is not None:
            if self not in bl.slits:
                bl.slits.append(self)
                self.ordinalNum = len(bl.slits)
                self.lostNum = -self.ordinalNum - 1000
        raycing.set_name(self, name)
#        if name not in [None, 'None', '']:
#            self.name = name
#        elif not hasattr(self, 'name'):
#            self.name = '{0}{1}'.format(self.__class__.__name__,
#                                        self.ordinalNum)
        if not hasattr(self, 'uuid'):  # uuid must not change on re-init
            self.uuid = kwargs['uuid'] if 'uuid' in kwargs else\
                str(raycing.uuid.uuid4())

        if bl is not None:
            if self.bl.flowSource != 'Qook0':
                bl.oesDict[self.uuid] = [self, 1]
                bl.oenamesToUUIDs[self.name] = self.uuid

        self._mount = None
        self.center = center
        self.set_orientation(x, z)
        set_mount_offset(self, mountOffset, strict=True)
        set_mount(self, mount, strict=True)

        self.r = r
        self.alarmLevel = alarmLevel
        self.renderSize = dict(
            _DEFAULT_RENDER_SIZE if renderSize is None else renderSize)
        self.renderColor = renderColor
        self.renderOptions = dict(renderOptions or {})
        self.outerLimits = outerLimits
# For plotting footprint images with the envelope aperture:
        self.surface = name,
        self.limOptX = [-r, r]
        self.limOptY = [-r, r]
        self.limPhysX = raycing.Limits(self.limOptX)
        self.limPhysY = raycing.Limits(self.limOptY)
        self.shape = 'round'
        self.blades = {0}
        self.isBeamStop = False

    @property
    def x(self):
        return self.xyz[0] if self.mount is not None else self._x

    @x.setter
    def x(self, x):
        if self.mount is not None:
            return
        self._xInit = copy.copy(x)
        self._x = copy.copy(x)
        self._set_orientation()
#        self.update_orientation_quaternion()

    @property
    def z(self):
        return self.xyz[2] if self.mount is not None else self._z

    @z.setter
    def z(self, z):
        if self.mount is not None:
            return
        self._zInit = copy.copy(z)
        self._z = copy.copy(z)
        self._set_orientation()
#        self.update_orientation_quaternion()

    _unmounted_center = raycing.center_property()

    @property
    def center(self):
        if self.mount is not None:
            return tuple(self.globalPose.center)
        return self._unmounted_center

    @center.setter
    def center(self, value):
        if self.mount is None:
            self._unmounted_center = value

    @property
    def mount(self):
        """Stage carrying this aperture, or None for independent placement."""
        return getattr(self, '_mount', None)

    @mount.setter
    def mount(self, value):
        set_mount(self, value)

    @property
    def mountOffset(self):
        """Fixed aperture pose relative to the stage's moving attachment."""
        return getattr(self, '_mountOffset', None)

    @mountOffset.setter
    def mountOffset(self, value):
        set_mount_offset(self, value)

    @property
    def globalPose(self):
        """World pose of the aperture origin and its local axes."""
        if self.mount is not None:
            return self.mount.mountPose @ self.mountOffset
        return Pose.from_xz(self.center, x=self.x, z=self.z)

    @property
    def y(self):
        return self.xyz[1] if self.mount is not None else self._y

    @y.setter
    def y(self, value):
        if self.mount is None:
            self._y = value

    @property
    def xyz(self):
        if self.mount is not None:
            return self.globalPose.orientation.matrix.T.tolist()
        return self._xyz

    @xyz.setter
    def xyz(self, value):
        if self.mount is None:
            self._xyz = value

    def _set_orientation(self):
        """Determines the local x, y and z as vectors in the global system."""
        if isinstance(self._x, raycing.basestring):
            self._x = None
        if isinstance(self._z, raycing.basestring):
            self._z = None
        self.xyz = raycing.xyz_from_xz(self, self._x, self._z)
        self._x, self.y, self._z = self.xyz

    def set_orientation(self, x=None, z=None):
        """Set both input axes before resolving the aperture orientation."""
        if self.mount is not None:
            return
        self._xInit = copy.copy(x)
        self._zInit = copy.copy(z)
        self._x = copy.copy(x)
        self._z = copy.copy(z)
        self._set_orientation()

    def get_divergence(self, source):
        """Gets the full divergence given the aperture radius."""
        ss = [a - b for a, b in zip(self.center - source.center)]
        return self.r * 2 * (np.dot(ss, ss) ** -0.5)

    def _ray_frame(self):
        if self.mount is not None:
            pose = self.globalPose
            return pose.center, pose.orientation.matrix.T.tolist()
        axes = self.xyz
        return self.center, self.bl if axes == 'auto' else axes

    @staticmethod
    def _apply_mounted_frame(beam, center, axes, part):
        rotation = np.asarray(axes).T
        points = np.array([beam.x[part], beam.y[part], beam.z[part]])
        directions = np.array([beam.a[part], beam.b[part], beam.c[part]])
        beam.x[part], beam.y[part], beam.z[part] = (
            rotation @ points + np.asarray(center)[:, None])
        beam.a[part], beam.b[part], beam.c[part] = rotation @ directions

    def _restore_global_frame(self, beam, center, axes, part):
        if self.mount is not None:
            self._apply_mounted_frame(beam, center, axes, part)
        else:
            raycing.virgin_local_to_global(self.bl, beam, center, part)

    @raycing.append_to_flow_decorator
    def propagate(self, beam=None, needNewGlobal=False):
        """Assigns the "lost" value to *beam.state* array for the rays
        intercepted by the aperture. The "lost" value is
        ``-self.ordinalNum - 1000.``

        .. note::
            ``needNewGlobal`` is script-only and unavailable in the GUI.

        *needNewGlobal*: bool
            Script-only option. If True, returns
            ``(beamGlobal, beamLocal)`` instead of ``beamLocal``.
            The global beam is positioned at the aperture plane.
            xrtQook does not expose this option and ignores its value
            when importing layouts, using the default False.

        .. Returned values: beamLocal
        """

        good = beam.state > 0
# beam in local coordinates
        lo = rs.Beam(copyFrom=beam)
        center, axes = self._ray_frame()
        raycing.global_to_virgin_local(axes, beam, lo, center, good)
        path = -lo.y[good] / lo.b[good]
        lo.x[good] += lo.a[good] * path
        lo.z[good] += lo.c[good] * path
        lo.r = (lo.x[good]**2 + lo.z[good]**2)**0.5
        lo.path[good] += path

        badIndices = np.zeros(len(beam.x), dtype=bool)
        badIndices[good] = lo.r > self.r
        if self.outerLimits is not None:
            insideOuter = self._inside_outer_limits(lo.x[good], lo.z[good])
            badIndices[good] &= insideOuter
            if not self.isBeamStop:
                lo.state[good] = np.where(insideOuter, lo.state[good], 3)
        if self.isBeamStop:
            badIndices[good] = np.invert(badIndices[good])
        beam.state[badIndices] = self.lostNum
        lo.state[badIndices] = self.lostNum
        lo.y[good] = 0.

        if hasattr(lo, 'Es'):
            propPhase = np.exp(1e7j * (lo.E[good]/CHBAR) * path)
            lo.Es[good] *= propPhase
            lo.Ep[good] *= propPhase

        if self.alarmLevel is not None:
            raycing.check_alarm(self, good, beam)

        if needNewGlobal:
            glo = rs.Beam(copyFrom=lo)
            if self.outerLimits is not None:
                glo.state[:] = beam.state
            self._restore_global_frame(glo, center, axes, good)

            return glo, lo
        else:
            raycing.append_to_flow(self.propagate, [lo],
                                   inspect.currentframe())

            return lo

    propagate.hiddenParams = {'needNewGlobal'}

    def local_to_global(self, glo, returnBeam=False, **kwargs):
        if self.mount is not None:
            center, axes = self._ray_frame()
            self._apply_mounted_frame(glo, center, axes, slice(None))
            return rs.Beam(copyFrom=glo) if returnBeam else None

        x, y, z = glo.x, glo.y, glo.z
        xglo = self.center[0] + x*self.x[0] + y*self.y[0] + z*self.z[0]
        yglo = self.center[1] + x*self.x[1] + y*self.y[1] + z*self.z[1]
        zglo = self.center[2] + x*self.x[2] + y*self.y[2] + z*self.z[2]
        glo.x, glo.y, glo.z = xglo, yglo, zglo
        a, b, c = glo.a, glo.b, glo.c
        aglo = a*self.x[0] + b*self.y[0] + c*self.z[0]
        bglo = a*self.x[1] + b*self.y[1] + c*self.z[1]
        cglo = a*self.x[2] + b*self.y[2] + c*self.z[2]
        glo.a, glo.b, glo.c = aglo, bglo, cglo

        if returnBeam:
            return rs.Beam(copyFrom=glo)
#        raycing.virgin_local_to_global(self.bl, glo, self.center, **kwargs)

    def prepare_wave(self, prevOE, nrays, rw=None):
        """Creates the beam arrays used in wave diffraction calculations.
        *prevOE* is the diffracting element: a descendant from
        :class:`~xrt.backends.raycing.oes.OE`,
        :class:`~xrt.backends.raycing.apertures.RectangularAperture` or
        :class:`~xrt.backends.raycing.apertures.RoundAperture`.
        *nrays* of samples are randomly distributed over the slit area.
        """
        if rw is None:
            from . import waves as rw

        nrays = int(nrays)
        wave = rs.Beam(nrays=nrays, forceState=1, withAmplitudes=True)
        xy = np.random.rand(nrays, 2)
        r = xy[:, 0]**0.5 * self.r
        phi = xy[:, 1] * 2*np.pi
        wave.x[:] = r * np.cos(phi)
        wave.z[:] = r * np.sin(phi)
        wave.area = np.pi * self.r**2
        wave.dS = wave.area / nrays
        wave.toOE = self
        wave.parentId = self.uuid

        glo = rs.Beam(copyFrom=wave)
        self.local_to_global(glo)
        rw.prepare_wave(prevOE, wave, glo.x, glo.y, glo.z)
        return wave

    def propagate_wave(self, wave=None, beam=None, nrays='auto'):
        """
        Propagates the incoming *wave* through an aperture using the
        Kirchhoff diffraction theorem. Returned global and local beams can be
        used correspondingly for the consequent ray and wave propagation
        calculations.

        *wave*: Beam object
            Local beam on the surface of the previous optical element.

        *beam*: Beam object
            Incident global beam, only used for alignment purpose.

        *nrays*: 'auto' or int
            Dimension of the created wave. If 'auto' - the same as the incoming
            wave.


        .. Returned values: beamLocal
        """
        from . import waves as rw
        waveSize = len(wave.x) if nrays == 'auto' else int(nrays)
        prevOE = self.bl.oesDict[wave.parentId][0]
        if self.bl is not None:
            if beam is not None:
                self.bl.auto_align(self, beam)
            elif 'source' in str(type(prevOE)):
                self.bl.auto_align(self, wave)
            else:
                self.bl.auto_align(self, prevOE.local_to_global(
                    wave, returnBeam=True))
        waveOnSelf = self.prepare_wave(prevOE, waveSize, rw=rw)
        if 'source' in str(type(prevOE)):
            prevOE.shine(wave=waveOnSelf)
        else:
            rw.diffract(wave, waveOnSelf)
        waveOnSelf.parentId = self.uuid
        return self.local_to_global(waveOnSelf, returnBeam=True), waveOnSelf


class RoundBeamStop(RoundAperture):
    """Round beamstop. Descends from RoundAperture and has the same parameters.

    In beam-stop mode the aperture mask is inverted. With finite
    *outerLimits*, rays beyond those bounds are also stopped.
    """

    def __init__(self, *args, **kwargs):
        """Same parameters as in :class:`RoundAperture`
        """
        super().__init__(*args, **kwargs)
        self.isBeamStop = True


class DoubleSlit(RectangularAperture):
    """Aperture or obstacle as a combination of straight edges."""

    def __init__(self, *args, **kwargs):
        """Same parameters as in :class:`RectangularAperture` and additionally
        *shadeFraction* as a value from 0 to 1.
        """
        self.shadeFraction = kwargs.pop('shadeFraction', 0.5)
        super(DoubleSlit, self).__init__(*args, **kwargs)

    @raycing.append_to_flow_decorator
    def propagate(self, beam=None, needNewGlobal=False):
        """Assigns the "lost" value to *beam.state* array for the rays
        intercepted by the aperture. The "lost" value is
        ``-self.ordinalNum - 1000.``

        .. note::
            ``needNewGlobal`` is script-only and unavailable in the GUI.

        *needNewGlobal*: bool
            Script-only option. If True, returns
            ``(beamGlobal, beamLocal)`` instead of ``beamLocal``.
            The global beam is positioned at the aperture plane.
            xrtQook does not expose this option and ignores its value
            when importing layouts, using the default False.

        .. Returned values: beamLocal
        """
#        kwArgsIn = {'needNewGlobal': needNewGlobal}
#        if self.bl is not None:
#            if raycing.is_valid_uuid(beam):
#                kwArgsIn['beam'] = beam
#                beam = self.bl.beamsDictU[beam]['beamGlobal']
#            else:
#                kwArgsIn['beam'] = beam.parentId
#            self.bl.auto_align(self, beam)
        shadeMin = (1 - self.shadeFraction) * 0.5
        shadeMax = shadeMin + self.shadeFraction
        good = beam.state > 0
# beam in local coordinates
        lo = rs.Beam(copyFrom=beam)
        center, axes = self._ray_frame()
        raycing.global_to_virgin_local(axes, beam, lo, center, good)
        path = -lo.y[good] / lo.b[good]
        lo.x[good] += lo.a[good] * path
        lo.z[good] += lo.c[good] * path
        lo.path[good] += path
        badIndices = np.zeros(len(beam.x), dtype=bool)
        for akind, d in self.blades.items():
            if akind.startswith('l'):
                badIndices[good] = badIndices[good] | (lo.x[good] < d)
            elif akind.startswith('r'):
                badIndices[good] = badIndices[good] | (lo.x[good] > d)
            elif akind.startswith('b'):
                badIndices[good] = badIndices[good] | (lo.z[good] < d)
                dsb = d
            elif akind.startswith('t'):
                badIndices[good] = badIndices[good] | (lo.z[good] > d)
                dst = d

        sb = dsb + (dst - dsb) * shadeMin
        st = dsb + (dst - dsb) * shadeMax
        badIndices[good] = \
            badIndices[good] | ((lo.z[good] > sb) & (lo.z[good] < st))
        if self.outerLimits is not None:
            insideOuter = self._inside_outer_limits(lo.x[good], lo.z[good])
            badIndices[good] &= insideOuter
            if not self.isBeamStop:
                lo.state[good] = np.where(insideOuter, lo.state[good], 3)
        if self.isBeamStop:
            badIndices[good] = np.invert(badIndices[good])
        beam.state[badIndices] = self.lostNum
        lo.state[badIndices] = self.lostNum
        lo.y[good] = 0.

        if hasattr(lo, 'Es'):
            propPhase = np.exp(1e7j * (lo.E[good]/CHBAR) * path)
            lo.Es[good] *= propPhase
            lo.Ep[good] *= propPhase

        if self.alarmLevel is not None:
            raycing.check_alarm(self, good, beam)

#        self.bl.flowU[self.uuid] = {'method': self.propagate,
#                                    'kwArgsIn': kwArgsIn}

        if needNewGlobal:
            glo = rs.Beam(copyFrom=lo)
            if self.outerLimits is not None:
                glo.state[:] = beam.state
            self._restore_global_frame(glo, center, axes, good)
            glo.path[good] += beam.path[good]

#            self.bl.beamsDictU[self.uuid] = {'beamGlobal': glo,
#                                             'beamLocal': lo}

            return glo, lo
        else:
            raycing.append_to_flow(self.propagate, [lo],
                                   inspect.currentframe())

#            self.bl.beamsDictU[self.uuid] = {'beamLocal': lo}

            return lo

    propagate.hiddenParams = {'needNewGlobal'}


class DoubleBeamStop(DoubleSlit):
    """Convenience class for DoubleSlit in beam-stop mode.

    In beam-stop mode the slit mask is inverted. With finite
    *outerLimits*, rays beyond those bounds are also stopped.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.isBeamStop = True


class PolygonalAperture(_ApertureBase):
    """Aperture or obstacle defined as a set of polygon vertices."""

    def __init__(self, bl=None, name='', center=[0, 0, 0],
                 opening=None, x='auto', z='auto', alarmLevel=None,
                 vertices=_DEFAULT_POLYGON_VERTICES,
                 renderSize=_DEFAULT_RENDER_SIZE, renderColor='auto',
                 outerLimits=None, renderOptions=None, mount=None,
                 mountOffset=None, **kwargs):
        """
        *bl*: instance of :class:`~xrt.backends.raycing.BeamLine`
            Container for beamline elements. Optical elements are added to its
            `slits` list.

        *name*: str
            User-specified name, can be used for diagnostics output.

        *center*: 3-sequence of floats
            3D point in global system.

        *opening*: sequence
            Compatibility alias for *vertices* used by existing scripts.

        *vertices*: sequence
            Coordinates [(x0, y0), ...(xN, yN)] of the polygon vertices.

        *mount*: :class:`~xrt.backends.raycing.stages.MountingFrame`, str or None
            Frame or stage carrying the aperture.

        *mountOffset*: :class:`~xrt.backends.raycing.stages.Pose`, dict or None
            Center and orientation of the aperture relative to the parent's
            attachment.

        *outerLimits*: dict or None
            Local rectangular bounds as in :class:`RectangularAperture`.

        *renderOptions*: dict or None
            Glow surface options as in :class:`RectangularAperture`.

        *x, z*: 3-tuples or 'auto'.
            Normalized 3D vectors in the global system which determine the
            local x and z axes lying in the aperture plane. If *x* is 'auto',
            it is horizontal and normal to the beam line. If *z* is 'auto', it
            is vertical. Both *x* and *z* can also be set as instance
            attributes.

        *alarmLevel*: float or None.
            Allowed fraction of number of rays absorbed at the aperture
            relative to the number of incident rays. If exceeded, an alarm
            output is printed in the console.


        """
        self.bl = bl
        if bl is not None:
            bl.slits.append(self)
            self.ordinalNum = len(bl.slits)
            self.lostNum = -self.ordinalNum - 1000
        if name in [None, 'None', '']:
            self.name = '{0}{1}'.format(
                self.__class__.__name__,
                self.ordinalNum if bl is not None else '')
        else:
            self.name = name

        if not hasattr(self, 'uuid'):  # uuid must not change on re-init
            self.uuid = kwargs['uuid'] if 'uuid' in kwargs else\
                str(raycing.uuid.uuid4())

        if bl is not None:
            if self.bl.flowSource != 'Qook0':
                bl.oesDict[self.uuid] = [self, 1]
                bl.oenamesToUUIDs[self.name] = self.uuid

        self._mount = None
        self.center = center
        self.set_orientation(x, z)
        set_mount_offset(self, mountOffset, strict=True)
        set_mount(self, mount, strict=True)

        self._vertices = None
        self.vertices = opening if opening is not None else vertices
        self.alarmLevel = alarmLevel
        self.renderSize = dict(
            _DEFAULT_RENDER_SIZE if renderSize is None else renderSize)
        self.renderColor = renderColor
        self.renderOptions = dict(renderOptions or {})
        self.outerLimits = outerLimits
        self.isBeamStop = False
# For plotting footprint images with the envelope aperture:
        self.surface = name,
        self.limOptX = [-500, 500]
        self.limOptY = [-500, 500]
        self.limPhysX = self.limOptX
        self.limPhysY = self.limOptY
        if self.vertices is not None:
            self.set_optical_limits()
        self.shape = 'polygon'
        self.blades = [0]

    @property
    def x(self):
        return self.xyz[0] if self.mount is not None else self._x

    @x.setter
    def x(self, x):
        if self.mount is not None:
            return
        self._xInit = copy.copy(x)
        self._x = copy.copy(x)
        self._set_orientation()
#        self.update_orientation_quaternion()

    @property
    def z(self):
        return self.xyz[2] if self.mount is not None else self._z

    @z.setter
    def z(self, z):
        if self.mount is not None:
            return
        self._zInit = copy.copy(z)
        self._z = copy.copy(z)
        self._set_orientation()
#        self.update_orientation_quaternion()

    @property
    def vertices(self):
        return None if self._vertices is None else np.array(self._vertices,
                                                            copy=True)

    @vertices.setter
    def vertices(self, vertices):
        self._vertices = None if vertices is None else np.array(vertices,
                                                                copy=True)
        if self._vertices is not None and hasattr(self, 'limOptX'):
            self.set_optical_limits()

    @property
    def opening(self):
        return None if self._vertices is None else self.vertices.tolist()

    @opening.setter
    def opening(self, opening):
        self.vertices = opening

    _unmounted_center = raycing.center_property()

    @property
    def center(self):
        if self.mount is not None:
            return tuple(self.globalPose.center)
        return self._unmounted_center

    @center.setter
    def center(self, value):
        if self.mount is None:
            self._unmounted_center = value

    @property
    def mount(self):
        """Stage carrying this aperture, or None for independent placement."""
        return getattr(self, '_mount', None)

    @mount.setter
    def mount(self, value):
        set_mount(self, value)

    @property
    def mountOffset(self):
        """Fixed aperture pose relative to the stage's moving attachment."""
        return getattr(self, '_mountOffset', None)

    @mountOffset.setter
    def mountOffset(self, value):
        set_mount_offset(self, value)

    @property
    def globalPose(self):
        """World pose of the aperture origin and its local axes."""
        if self.mount is not None:
            return self.mount.mountPose @ self.mountOffset
        return Pose.from_xz(self.center, x=self.x, z=self.z)

    @property
    def y(self):
        return self.xyz[1] if self.mount is not None else self._y

    @y.setter
    def y(self, value):
        if self.mount is None:
            self._y = value

    @property
    def xyz(self):
        if self.mount is not None:
            return self.globalPose.orientation.matrix.T.tolist()
        return self._xyz

    @xyz.setter
    def xyz(self, value):
        if self.mount is None:
            self._xyz = value

    def _set_orientation(self):
        """Determines the local x, y and z as vectors in the global system."""
        if isinstance(self._x, raycing.basestring):
            self._x = None
        if isinstance(self._z, raycing.basestring):
            self._z = None
        self.xyz = raycing.xyz_from_xz(self, self._x, self._z)
        self._x, self.y, self._z = self.xyz

    def set_orientation(self, x=None, z=None):
        """Set both input axes before resolving the aperture orientation."""
        if self.mount is not None:
            return
        self._xInit = copy.copy(x)
        self._zInit = copy.copy(z)
        self._x = copy.copy(x)
        self._z = copy.copy(z)
        self._set_orientation()

    def set_optical_limits(self):
        """For plotting footprint images with the envelope aperture."""
        if self.vertices is None or len(self.vertices) == 0:
            return
        self.limOptX = [np.nanmin(self.vertices[:, 0]),
                        np.nanmax(self.vertices[:, 0])]
        self.limOptY = [np.nanmin(self.vertices[:, 1]),
                        np.nanmax(self.vertices[:, 1])]

    def _ray_frame(self):
        if self.mount is not None:
            pose = self.globalPose
            return pose.center, pose.orientation.matrix.T.tolist()
        axes = self.xyz
        return self.center, self.bl if axes == 'auto' else axes

    @staticmethod
    def _apply_mounted_frame(beam, center, axes, part):
        rotation = np.asarray(axes).T
        points = np.array([beam.x[part], beam.y[part], beam.z[part]])
        directions = np.array([beam.a[part], beam.b[part], beam.c[part]])
        beam.x[part], beam.y[part], beam.z[part] = (
            rotation @ points + np.asarray(center)[:, None])
        beam.a[part], beam.b[part], beam.c[part] = rotation @ directions

    def _restore_global_frame(self, beam, center, axes, part):
        if self.mount is not None:
            self._apply_mounted_frame(beam, center, axes, part)
        else:
            raycing.virgin_local_to_global(self.bl, beam, center, part)

    @raycing.append_to_flow_decorator
    def propagate(self, beam=None, needNewGlobal=False):
        """Assigns the "lost" value to *beam.state* array for the rays
        intercepted by the aperture. The "lost" value is
        ``-self.ordinalNum - 1000.``

        .. note::
            ``needNewGlobal`` is script-only and unavailable in the GUI.

        *needNewGlobal*: bool
            Script-only option. If True, returns
            ``(beamGlobal, beamLocal)`` instead of ``beamLocal``.
            The global beam is positioned at the aperture plane.
            xrtQook does not expose this option and ignores its value
            when importing layouts, using the default False.

        .. Returned values: beamLocal
        """
#        kwArgsIn = {'needNewGlobal': needNewGlobal}
#        if self.bl is not None:
#            if raycing.is_valid_uuid(beam):
#                kwArgsIn['beam'] = beam
#                beam = self.bl.beamsDictU[beam]['beamGlobal']
#            else:
#                kwArgsIn['beam'] = beam.parentId
#            self.bl.auto_align(self, beam)
        good = beam.state > 0
# beam in local coordinates
        lo = rs.Beam(copyFrom=beam)
        center, axes = self._ray_frame()
        raycing.global_to_virgin_local(axes, beam, lo, center, good)
        path = -lo.y[good] / lo.b[good]
        lo.x[good] += lo.a[good] * path
        lo.z[good] += lo.c[good] * path
        lo.path[good] += path

        footprint = mplPath(self.vertices)
        badIndices = np.zeros(len(beam.x), dtype=bool)
        badIndices[good] = ~footprint.contains_points(
            np.column_stack((lo.x[good], lo.z[good])))
        if self.outerLimits is not None:
            insideOuter = self._inside_outer_limits(lo.x[good], lo.z[good])
            badIndices[good] &= insideOuter
            if not self.isBeamStop:
                lo.state[good] = np.where(insideOuter, lo.state[good], 3)
        if self.isBeamStop:
            badIndices[good] = np.invert(badIndices[good])
        beam.state[badIndices] = self.lostNum
        lo.state[badIndices] = self.lostNum
        lo.y[good] = 0.

        if hasattr(lo, 'Es'):
            propPhase = np.exp(1e7j * (lo.E[good]/CHBAR) * path)
            lo.Es[good] *= propPhase
            lo.Ep[good] *= propPhase

        if self.alarmLevel is not None:
            raycing.check_alarm(self, good, beam)

#        self.bl.flowU[self.uuid] = {'method': self.propagate,
#                                    'kwArgsIn': kwArgsIn}

        if needNewGlobal:
            glo = rs.Beam(copyFrom=lo)
            if self.outerLimits is not None:
                glo.state[:] = beam.state
            self._restore_global_frame(glo, center, axes, good)

#            self.bl.beamsDictU[self.uuid] = {'beamGlobal': glo,
#                                             'beamLocal': lo}

            return glo, lo
        else:
            raycing.append_to_flow(self.propagate, [lo],
                                   inspect.currentframe())

#            self.bl.beamsDictU[self.uuid] = {'beamLocal': lo}

            return lo

    propagate.hiddenParams = {'needNewGlobal'}

    # def local_to_global(self, glo, **kwargs):  # TODO: support orientation
    #     raycing.virgin_local_to_global(self.bl, glo, self.center, **kwargs)

    def local_to_global(self, glo, returnBeam=False, **kwargs):
        if self.mount is not None:
            center, axes = self._ray_frame()
            self._apply_mounted_frame(glo, center, axes, slice(None))
            return rs.Beam(copyFrom=glo) if returnBeam else None

        x, y, z = glo.x, glo.y, glo.z
        xglo = self.center[0] + x*self.x[0] + y*self.y[0] + z*self.z[0]
        yglo = self.center[1] + x*self.x[1] + y*self.y[1] + z*self.z[1]
        zglo = self.center[2] + x*self.x[2] + y*self.y[2] + z*self.z[2]
        glo.x, glo.y, glo.z = xglo, yglo, zglo
        a, b, c = glo.a, glo.b, glo.c
        aglo = a*self.x[0] + b*self.y[0] + c*self.z[0]
        bglo = a*self.x[1] + b*self.y[1] + c*self.z[1]
        cglo = a*self.x[2] + b*self.y[2] + c*self.z[2]
        glo.a, glo.b, glo.c = aglo, bglo, cglo

        if returnBeam:
            return rs.Beam(copyFrom=glo)

    def prepare_wave(self, prevOE, nrays):
        """Creates the beam arrays used in wave diffraction calculations.
        *prevOE* is the diffracting element: a descendant from
        :class:`~xrt.backends.raycing.oes.OE`,
        :class:`~xrt.backends.raycing.apertures.RectangularAperture` or
        :class:`~xrt.backends.raycing.apertures.RoundAperture`.
        *nrays* of samples are randomly distributed over the slit area.
        """
        from . import waves as rw

        nrays = int(nrays)
        wave = rs.Beam(nrays=nrays, forceState=1, withAmplitudes=True)

        dX = self.limOptX[1] - self.limOptX[0]
        dZ = self.limOptY[1] - self.limOptY[0]

        footprint = mplPath(self.vertices)
        randRays = 0
        goodX = []
        goodY = []
        while randRays < nrays:
            xy = np.random.rand(nrays, 2)
            rndX = xy[:, 0] * dX + self.limOptX[0]
            rndY = xy[:, 1] * dZ + self.limOptY[0]
            inDots = footprint.contains_points(list(zip(rndX, rndY)))
            goodX = rndX[inDots] if randRays == 0 else\
                np.append(goodX, rndX[inDots])
            goodY = rndY[inDots] if randRays == 0 else\
                np.append(goodY, rndY[inDots])
            randRays = len(goodX)
            if raycing._VERBOSITY_ > 10:
                print("Generated {0} dots of {1}".format(randRays, nrays))

        wave.x[:] = goodX[:nrays]
        wave.z[:] = goodY[:nrays]
        wave.area = 0.5 * np.abs(
                np.dot(self.vertices[:, 0], np.roll(self.vertices[:, 1], 1)) -
                np.dot(self.vertices[:, 1], np.roll(self.vertices[:, 0], 1)))
        wave.dS = wave.area / nrays
        wave.toOE = self
        wave.parentId = self.uuid

        glo = rs.Beam(copyFrom=wave)
        self.local_to_global(glo)
        rw.prepare_wave(prevOE, wave, glo.x, glo.y, glo.z)
        return wave


class PolygonalBeamStop(PolygonalAperture):
    """Convenience class for PolygonalAperture in beam-stop mode.

    In beam-stop mode the aperture mask is inverted. With finite
    *outerLimits*, rays beyond those bounds are also stopped.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.isBeamStop = True


class GridAperture(PolygonalAperture):
    """Grid of rectangular apertures.
    See `tests/raycing/test_polygonal_aperture.py`"""

    hiddenParams = ['vertices']

    def __init__(self, bl=None, name='', center=[0, 0, 0],
                 x='auto', z='auto', alarmLevel=None,
                 dx=0.5, dz=0.5, px=1.0, pz=1.0, nx=7, nz=7, **kwargs):
        """
        *dx* and *dz*: float
            Opening sizes (horizontal and vertical).

        *px* and *pz*: float
            Pitch steps (periods).

        *nx* and *nz*: int
            The number of grid openings, counted from the central hole in -ve
            and +ve directions, making (2*nx+1)*(2*nz+1) rectangular holes in
            total.


        """
        self._dx = dx
        self._dz = dz
        self._px = px
        self._pz = pz
        self._nx = int(nx)
        self._nz = int(nz)
        vertices = self._make_vertices()

        super().__init__(bl=bl, name=name, center=center, vertices=vertices,
                         x=x, z=z, alarmLevel=alarmLevel, **kwargs)

    def _make_vertices(self):
        # 4 corners + the 1st one to close the path + nan to disconnect patches
        cellx = np.array(
            [self._dx, -self._dx, -self._dx, self._dx, self._dx, np.nan]) * 0.5
        cellz = np.array(
            [self._dz, self._dz, -self._dz, -self._dz, self._dz, np.nan]) * 0.5

        xc = np.linspace(-1, 1, 2*self._nx+1) * self._px * self._nx
        zc = np.linspace(-1, 1, 2*self._nz+1) * self._pz * self._nz
        xm, zm = np.meshgrid(xc, zc)
        xi = (xm.ravel(order='F') + cellx[:, np.newaxis]).ravel(order='F')
        zi = (zm.ravel(order='F') + cellz[:, np.newaxis]).ravel(order='F')
        return np.column_stack((xi, zi))

    def _update_vertices(self):
        if hasattr(self, '_vertices'):
            self.vertices = self._make_vertices()

    @property
    def dx(self):
        return self._dx

    @dx.setter
    def dx(self, dx):
        self._dx = dx
        self._update_vertices()

    @property
    def dz(self):
        return self._dz

    @dz.setter
    def dz(self, dz):
        self._dz = dz
        self._update_vertices()

    @property
    def px(self):
        return self._px

    @px.setter
    def px(self, px):
        self._px = px
        self._update_vertices()

    @property
    def pz(self):
        return self._pz

    @pz.setter
    def pz(self, pz):
        self._pz = pz
        self._update_vertices()

    @property
    def nx(self):
        return self._nx

    @nx.setter
    def nx(self, nx):
        self._nx = int(nx)
        self._update_vertices()

    @property
    def nz(self):
        return self._nz

    @nz.setter
    def nz(self, nz):
        self._nz = int(nz)
        self._update_vertices()

    def get_render_cells(self):
        """Returns rectangular cell limits generated from the polygon data."""
        cells = []
        cell = []
        for point in self.vertices:
            if np.any(np.isnan(point)):
                if cell:
                    cell = np.array(cell)
                    cells.append((cell[:, 0].min(), cell[:, 0].max(),
                                  cell[:, 1].min(), cell[:, 1].max()))
                    cell = []
            else:
                cell.append(point)
        if cell:
            cell = np.array(cell)
            cells.append((cell[:, 0].min(), cell[:, 0].max(),
                          cell[:, 1].min(), cell[:, 1].max()))
        return cells


class GridBeamStop(GridAperture):
    """Convenience class for GridAperture in beam-stop mode.

    In beam-stop mode the aperture mask is inverted. With finite
    *outerLimits*, rays beyond those bounds are also stopped.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.isBeamStop = True


class SiemensStar(PolygonalAperture):
    """Siemens Star aperture.
    See `tests/raycing/test_polygonal_aperture.py`"""

    hiddenParams = ['vertices']

    def __init__(self, bl=None, name='', center=[0, 0, 0],
                 x='auto', z='auto', alarmLevel=None, nSpokes=9,
                 r=1, rx=0, rz=0, phi0=0, vortex=0, vortexNradial=7, **kwargs):
        """
        *nSpokes*: int
            The number of spoke openings.

        *r* or (*rx* and *rz*): float
            The radius of spokes or ellipse semiaxes.

        *phi0*: float
            The angle of rotation of the star. At 0 (default), the center of
            the top spoke is vertical.

        *vortex*: float
            Lets the spokes bend. At =1, they bend by one spoke position.

        *vortexNradial*: int
            Used with non-zero *vortex*. The number of segments in the bent
            spokes.


        """

        self.nSpokes = nSpokes
        # self.r = r
        self.phi0 = phi0
        if r:
            slitRx = r
            slitRz = slitRx
        else:
            slitRx = rx
            slitRz = rz

        self.rx = slitRx
        self.rz = slitRz

        star = (np.linspace(0, 2*np.pi, nSpokes*2, endpoint=False) -
                np.pi/nSpokes/2 - phi0)
        if vortex:
            xstack = []
            ystack = []
            for ir in reversed(range(vortexNradial)):
                fr = (ir+1.) / vortexNradial
                dphi = 2*np.pi * vortex / nSpokes * fr
                starX = (fr * slitRx * np.sin(star+dphi)).reshape((nSpokes, 2))
                starY = (fr * slitRz * np.cos(star+dphi)).reshape((nSpokes, 2))
                xstack.insert(0, starX[:, 0:1])
                xstack.append(starX[:, 1:2])
                ystack.insert(0, starY[:, 0:1])
                ystack.append(starY[:, 1:2])
        else:
            starX = slitRx * np.sin(star)
            starY = slitRz * np.cos(star)
            xstack = [starX.reshape((nSpokes, 2))]
            ystack = [starY.reshape((nSpokes, 2))]
        xstack.append(np.zeros((nSpokes, 1)))
        ystack.append(np.zeros((nSpokes, 1)))
        starXs = np.hstack(xstack)
        starYs = np.hstack(ystack)
        vertices = list(zip(starXs.flatten(), starYs.flatten()))

        super().__init__(bl=bl, name=name, center=center, vertices=vertices,
                         x=x, z=z, alarmLevel=alarmLevel, **kwargs)

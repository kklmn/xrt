# -*- coding: utf-8 -*-
"""
Positioning stages
------------------

Stages describe how optical elements move on their supports. Use a
:class:`MountingFrame` for a rigid support such as a granite base, a
:class:`LinearStage` to slide an optic along one axis, or a
:class:`RotationStage` to turn it about a pivot. Both stage types share
the :class:`Stage` parameters for position and travel limits.

A parent's **attachment** defines the origin and local axes used to place
the objects it carries. On a rigid frame, these are the frame's center
and axes. On a stage, changing ``position`` moves the attachment and the
parts it carries. The stage's base can itself ride on another stage.

Several children can share one support. The
:ref:`tripod mirror example <kinematics-tripod-mirror>` shows two horizontal
stages mounted on the same frame.

Placing and moving an optic
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Place an unmounted frame or stage in global coordinates with ``center``,
``pitch``, ``roll`` and ``yaw``. To attach a child, set its ``mount`` to the
parent. In xrtQook, select the parent from the list of frames and stages.

Use ``mountOffset`` to set the child's center and angles in the parent's
attachment coordinates. The offset can be a dictionary. With the default
zero offset, the child's origin and axes coincide with the attachment.
Once mounted, the child's center and orientation are readbacks. Frames and
stages report their world orientation as Euler angles ``pitch``, ``roll``
and ``yaw``. Objects derived from :class:`~xrt.backends.raycing.oes.OE` report
the same angles relative to the beamline's reference orientation. Screens and
apertures report ``x`` and ``z``, their local X and Z axes expressed as vectors
in global coordinates.

.. code-block:: python

    from xrt.backends.raycing.oes import OE
    from xrt.backends.raycing.stages import LinearStage, MountingFrame

    support = MountingFrame(center=(0, 1000, -50))
    lift = LinearStage(mount=support, axis='z')
    mirror = OE(mount=lift, mountOffset={'center': (0, 0, 10)})

    lift.position = 2
    print(mirror.center)  # (0.0, 1000.0, -38.0)

The lift moves its attachment from Z = -50 mm to Z = -48 mm. The mirror's
10 mm offset puts its center at Z = -38 mm. For a worked example with
stacked stages and several supports, see :ref:`kinematics-tutorial`.

Reading the position and orientation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A :class:`Pose` combines a center and an orientation. The center is in mm.
The Euler angles ``pitch``, ``roll`` and ``yaw`` are rotations about X,
Y and Z, composed according to ``rotationSequence``. Numeric angles are in
radians. You can also construct a pose from its X and Z axes.

``globalPose`` gives the object's origin and axes in global coordinates.
For a stage, it describes the base. ``mountPose`` gives the
attachment in the same global coordinate system. With one parent,
the child's global pose is ``parent.mountPose @ child.mountOffset``.
With two or three supports, their attachment points define the reference
for the offset.

Stage classes
~~~~~~~~~~~~~

.. autosummary::
   :signatures: none

   MountingFrame
   Stage
   LinearStage
   RotationStage

.. autoclass:: xrt.backends.raycing.stages.MountingFrame()
   :members: __init__, globalPose, mountPose

.. autoclass:: xrt.backends.raycing.stages.Stage()
   :members: __init__

.. autoclass:: xrt.backends.raycing.stages.LinearStage()
   :members: __init__

.. autoclass:: xrt.backends.raycing.stages.RotationStage()
   :members: __init__

Pose and state
~~~~~~~~~~~~~~

.. autoclass:: xrt.backends.raycing.stages.Pose()
   :members: __init__, from_xz, from_matrix

.. autoclass:: xrt.backends.raycing.stages.StageState

Legacy positioning classes
~~~~~~~~~~~~~~~~~~~~~~~~~~

``Tripod``, ``OneXStage`` and ``TwoXStages`` are mixins for subclasses
of :class:`~xrt.backends.raycing.oes.OE`. They can set the actuator
positions from the optic's orientation and calculate the orientation from
the actuator positions. Initialize the optical element before the mixin,
as in ``MirrorOnTripodWithTwoXStages(OE, Tripod, TwoXStages)``.
"""
__author__ = "Konstantin Klementiev, Roman Chernikov"
__date__ = "07 Jan 2016"
# import copy
from dataclasses import dataclass
import logging
import math

import numpy as np
from scipy.optimize import newton
from scipy.spatial.transform import Rotation

from .. import raycing
from ._orientation import (
    DEFAULT_ROTATION_SEQUENCE, Orientation, _angle, _rotation_axes, vector3)


logger = logging.getLogger(__name__)


__allSectioned__ = dict.fromkeys(
    ('MountingFrame', 'LinearStage', 'RotationStage'))


AXES = {'x': (1., 0., 0.), 'y': (0., 1., 0.), 'z': (0., 0., 1.)}
MOUNT_FIELDS = ('mount', 'mount2', 'mount3')
MOUNT_REFERENCE_FIELDS = MOUNT_FIELDS + ('yReference',)


class Pose:
    """An origin and orientation expressed in a reference coordinate system.

    Use the same center and angle fields as for an unmounted frame.
    ``parent @ child`` expresses the child pose in the parent's reference
    coordinates.
    """

    def __init__(self, center=(0, 0, 0), *, pitch=0., roll=0., yaw=0.,
                 rotationSequence=DEFAULT_ROTATION_SEQUENCE):
        """
        *center*: 3-sequence of floats
            Origin in the reference coordinate system, in mm. Stored as a
            mutable list.

        *pitch*, *roll*, *yaw*: float or str
            Rotations about X, Y and Z. Numeric values are in radians.
            Strings such as '90 deg' can specify a unit.

        *rotationSequence*: str
            xrt rotation sequence used to compose and report the orientation.


        """
        self.center = center
        self._orientation = Orientation(
            pitch=pitch, roll=roll, yaw=yaw, rotationSequence=rotationSequence)

    @classmethod
    def from_xz(cls, center=(0, 0, 0), *, x, z,
                rotationSequence=DEFAULT_ROTATION_SEQUENCE):
        """Construct a pose from its local X and Z axes in the reference frame."""
        return cls._from_orientation(
            center, Orientation(x=x, z=z, rotationSequence=rotationSequence))

    @classmethod
    def _from_orientation(cls, center, orientation):
        pose = cls.__new__(cls)
        pose.center = center
        pose._orientation = orientation
        return pose

    @property
    def center(self):
        return self._center

    @center.setter
    def center(self, value):
        self._center = vector3(value, 'center').tolist()

    @property
    def orientation(self):
        """Resolved rotation and conversions between X/Z and Euler angles."""
        return self._orientation

    @property
    def rotationSequence(self):
        return self.orientation.rotationSequence

    def as_dict(self):
        """Return the pose parameters accepted by the constructor."""
        pitch, roll, yaw = self.orientation.as_euler(positionRoll=0.)
        return dict(center=self.center.copy(), pitch=float(pitch),
                    roll=float(roll), yaw=float(yaw),
                    rotationSequence=self.rotationSequence)

    @property
    def matrix(self):
        """4×4 homogeneous transform from local to reference coordinates."""
        matrix = translation(self.center)
        matrix[:3, :3] = self.orientation.matrix
        return matrix

    @property
    def pitch(self):
        return self.orientation.pitch

    @property
    def roll(self):
        return self.orientation.roll

    @property
    def yaw(self):
        return self.orientation.yaw

    @classmethod
    def from_matrix(cls, matrix):
        """Construct a pose from a homogeneous transform."""
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape != (4, 4):
            raise ValueError('Pose matrix must be 4×4')
        rotation = Rotation.from_matrix(matrix[:3, :3])
        return cls._from_orientation(
            matrix[:3, 3], Orientation._from_rotation(rotation))

    def __matmul__(self, child):
        if not isinstance(child, Pose):
            return NotImplemented
        parent_rotation = self.orientation._rotation
        rotation = parent_rotation * child.orientation._rotation
        center = vector3(self.center, 'center') + parent_rotation.apply(
            vector3(child.center, 'center'))
        return Pose._from_orientation(center, Orientation._from_rotation(rotation))


def pose_matrix(center, x, z):
    return Pose.from_xz(center, x=x, z=z).matrix


def translation(vector):
    matrix = np.eye(4)
    matrix[:3, 3] = vector3(vector)
    return matrix


def transform_points(matrix, points):
    points = np.asarray(points, dtype=float)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


@dataclass(frozen=True)
class StageState:
    """Resolved placement of a frame or stage.

    *globalPose* maps base coordinates to world coordinates.
    *mountPose* maps attachment coordinates to world coordinates.
    Pass a fresh states dictionary to share ancestor calculations within
    a single evaluation of several mounts.
    """

    globalPose: Pose
    mountPose: Pose


def resolve_mount(value, bl):
    """Resolve a mounting frame or stage by object, name or UUID."""
    if value is None or (isinstance(value, str) and value == 'None'):
        return None
    mount = raycing.normalize_ref(value, bl, 'stage', target='object')
    if isinstance(mount, MountingFrame):
        return mount
    if isinstance(value, (str, bytes)):
        raise ValueError('Unknown mount stage or frame {!r}'.format(value))
    raise TypeError('mount must be a frame, a stage, a mount reference or None')


def set_mount(element, value, *, strict=False):
    """Apply a mount edit, keeping the previous mount if it is invalid."""
    if isinstance(element, MountingFrame):
        element._set_mounts({'mount': value}, strict=strict)
        return
    try:
        stage = resolve_mount(value, element.bl)
        if stage is not None and element.bl is not None:
            element.bl.register_stage(stage)
    except (TypeError, ValueError) as error:
        if strict:
            raise
        logger.warning('%s: %s', element.name, error)
        return

    element._mount = stage
    if stage is not None and element.mountOffset is None:
        element._mountOffset = Pose()


def set_mount_offset(element, value, *, strict=False):
    """Apply a pose or a pose mapping, keeping the last valid offset."""
    try:
        if isinstance(value, dict):
            value = Pose(**value)
        if value is not None and not isinstance(value, Pose):
            raise TypeError('mountOffset must be a Pose, a pose mapping or None')
    except (TypeError, ValueError, OverflowError) as error:
        if strict:
            raise
        logger.warning('%s: %s', element.name, error)
        return

    if value is None and (isinstance(element, MountingFrame) or
                          element.mount is not None):
        value = Pose()
    element._mountOffset = value


def update_stage(stage, kwargs):
    """Apply property edits from the GUI or propagation worker."""
    mounts = {key: kwargs[key] for key in MOUNT_REFERENCE_FIELDS
              if key in kwargs}
    if mounts:
        stage._set_mounts(mounts)
    if 'positionUnit' in kwargs and isinstance(stage, Stage):
        kwargs = kwargs.copy()
        unit = kwargs.pop('positionUnit')
        # Apply travel edits in the displayed unit before converting them.
        clear_crystal = (stage.positionUnit == 'eV' and 'crystal' in kwargs and
                         kwargs['crystal'] in (None, 'None'))
        if clear_crystal:
            kwargs.pop('crystal')
        kwargs['positionUnit'] = unit
        if clear_crystal:
            kwargs['crystal'] = None
    travel = kwargs.keys() & {'positionMin', 'positionMax', 'position'}
    first_travel = None
    if isinstance(stage, Stage) and len(travel) > 1:
        first_travel = next(key for key in kwargs if key in travel)

    components = raycing.compoundArgs['center']
    for key, value in kwargs.items():
        if key in ('uuid', 'bl') or key in mounts:
            continue
        if first_travel is not None and key in travel:
            if key != first_travel:
                continue
            bounds = []
            for field in ('positionMin', 'positionMax'):
                bound = (raycing.parametrize(kwargs[field]) if field in travel
                         else getattr(stage, field))
                if bound is not None:
                    bound = stage._travel_value(bound, field)
                    if bound is None:
                        break
                bounds.append(bound)
            if len(bounds) != 2:
                continue
            minimum, maximum = bounds
            if (minimum is not None and maximum is not None and
                    minimum > maximum):
                logger.warning('%s: positionMin must not exceed positionMax',
                               stage.name)
                continue
            demand = (raycing.parametrize(kwargs['position'])
                      if 'position' in travel else stage.position)
            position = stage._travel_value(demand, 'position', limits=bounds)
            if position is not None:
                stage._positionMin, stage._positionMax, stage._position = (
                    minimum, maximum,
                    stage._clamp_position(position, limits=bounds))
            continue
        if key == 'crystal' and isinstance(value, str):
            value = None if value == 'None' else value
        elif key != 'name' and isinstance(value, str):
            value = raycing.parametrize(value)

        arg, separator, field = key.partition('.')
        try:
            if not hasattr(stage, arg) or (separator and (
                    arg != 'center' or field not in components)):
                logger.warning('%s: unknown mounting parameter %s',
                               stage.name, key)
                continue
            if separator:
                center = list(stage.center)
                center[components.index(field)] = value
                value = center
            setattr(stage, arg, value)
        except (AttributeError, ArithmeticError, TypeError, ValueError) as error:
            logger.warning('%s: invalid %s: %s', stage.name, key, error)


class MountingFrame:
    """Rigid support for optical elements, stages and other frames.

    Set its location directly or mount it on a parent. With two or three
    linear supports, the frame follows their combined position and tilt.
    """

    hiddenParams = ('renderStyle', 'renderSize', 'renderColor')
    _renderStyles = ('rectangular', 'round')
    _renderSizes = dict(width=None, height=2., length=None)
    _renderExtents = ('width', 'length')

    def __init__(self, name='frame', center=(0, 0, 0), pitch=0., roll=0.,
                 yaw=0., positionRoll=0.,
                 rotationSequence=DEFAULT_ROTATION_SEQUENCE, pose=None,
                 mount=None, mountOffset=None, bl=None, uuid=None,
                 mount2=None, mount3=None, yReference=None,
                 renderStyle='rectangular', renderSize=None, renderColor='auto',
                 renderOptions=None):
        """
        *bl*: :class:`~xrt.backends.raycing.BeamLine` or None
            Beamline that registers the frame and resolves named mounts.

        *name*: str
            User-specified name for displays and diagnostics.

        *center*: 3-sequence of floats
            Origin in world coordinates when unmounted, in mm. Stored as a
            mutable list.

        *pitch*, *roll*, *yaw*: float or str
            Rotations about X, Y and Z when unmounted. Numeric values are in
            radians. Angle strings can include a unit, for example '90 deg'.

        *positionRoll*: float or str
            Extra rotation about Y. In xrt's Euler convention the total
            Y rotation is ``roll + positionRoll``.

        *rotationSequence*: str
            xrt rotation sequence used to compose the orientation or extract
            the Euler angles.

        *mount*: :class:`MountingFrame`, str or None
            Parent frame or stage, or the first support of a bipod or tripod.
            Accepts an object, its name or its UUID. While mounted, the
            center and angles are readouts. Clearing the last mount restores
            the configured unmounted placement. Deleting a support preserves
            the frame's world pose.

        *mount2*, *mount3*: :class:`LinearStage`, str or None
            Additional supports. Use distinct linear stages, with axis 'z'
            for all three on a tripod. Clearing a support shifts the
            remaining supports forward in order.

        *yReference*: :class:`LinearStage`, str or None
            Support toward which the local +Y axis points from the average
            attachment point. Defaults to *mount*.

        *mountOffset*: :class:`Pose`, dict or None
            Center and orientation relative to the parent's attachment or
            the coordinate system defined by the supports. Defaults to a
            zero translation and zero angles.

        *pose*: :class:`Pose` or None
            Shorthand for setting the unmounted center and orientation.
            The orientation is expressed in the frame's *rotationSequence*
            and *positionRoll* convention.

        *uuid*: str or None
            Identifier when restoring a layout. Defaults to a new UUID.

        *renderOptions*: dict or None
            Glow options. Use 'style' for 'rectangular' or 'round' and
            'color' for the material preset. 'width' and 'length' take a
            span in mm or a pair of local limits. With None they fit the
            mounted geometry. 'height' is the thickness in mm and defaults
            to 2 mm.


        """
        self.bl = bl
        self.uuid = str(raycing.uuid.uuid4()) if uuid is None else str(uuid)
        self.name = name
        self._renderOptions = self._validate_render_options()
        self.renderOptions = {
            'style': renderStyle, 'color': renderColor,
            **(renderSize or {}), **(renderOptions or {})}
        self._mount = self._mount2 = self._mount3 = self._yReference = None
        self._last_valid_state = self._pose_error = None
        self._rotationSequence = DEFAULT_ROTATION_SEQUENCE
        self._pitch = self._roll = self._yaw = self._positionRoll = 0.
        self._center = [0., 0., 0.]
        self.rotationSequence = rotationSequence
        self.positionRoll = positionRoll
        if pose is not None:
            if not isinstance(pose, Pose):
                raise TypeError('pose must be a Pose')
            center = pose.center
            pitch, roll, yaw = pose.orientation.as_euler(
                self.rotationSequence, self.positionRoll)
        self.center = center
        self.pitch = pitch
        self.roll = roll
        self.yaw = yaw
        set_mount_offset(self, mountOffset, strict=True)
        self._set_mounts(dict(mount=mount, mount2=mount2, mount3=mount3,
                              yReference=yReference), strict=True)
        if self.bl is not None:
            self.bl.register_stage(self)

    @classmethod
    def get_argument_editor_hint(cls, argName):
        if argName == 'axis' and hasattr(cls, '_axes'):
            return {'editor': 'choice', 'choices': tuple(cls._axes)}
        if argName == 'positionUnit' and hasattr(cls, '_units'):
            return {'editor': 'choice', 'choices': tuple(cls._units)}
        if argName == 'direction' and hasattr(cls, 'direction'):
            return {'editor': 'choice', 'choices': ('1', '-1')}
        if argName == 'renderOptions':
            defaults = cls._validate_render_options()
            inputTypes = {key: ('float', 'None') for key in cls._renderSizes}
            inputTypes.update((key, ('float', 'sequence:float', 'None'))
                              for key in cls._renderExtents)
            if 'grooves' in inputTypes:
                inputTypes['grooves'] = ('integer', 'None')
            choices = {'style': cls._renderStyles}
            if 'shape' in cls._renderSizes:
                choices['shape'] = ('None', 'square', 'round')
            return {
                'editor': 'dict',
                'title': 'Rendering options',
                'fixedKeys': tuple(defaults),
                'fieldDefaults': defaults,
                'fieldInputTypes': inputTypes,
                'fieldChoices': choices,
                'valueHint': {'type': 'parameter'},
                'renderOptions': True,
                'validator': cls._validate_render_options,
                'default': defaults,
                }

    @classmethod
    def _validate_render_options(cls, **values):
        options = {'style': cls._renderStyles[0], 'color': 'auto',
                   **cls._renderSizes}
        for key, value in values.items():
            if key not in options:
                raise ValueError('Unknown rendering option: {}'.format(key))
            if value is None:
                continue
            if key == 'style':
                if value not in cls._renderStyles:
                    raise ValueError('style must be one of {}'.format(
                        ', '.join(cls._renderStyles)))
            elif key == 'color':
                pass
            elif key == 'shape':
                if value not in ('square', 'round'):
                    raise ValueError('shape must be square or round')
            elif (key in cls._renderExtents and
                  not isinstance(value, (str, bytes)) and
                  raycing.is_sequence(value)):
                limits = np.asarray(value, dtype=float)
                if (limits.shape != (2,) or not np.isfinite(limits).all() or
                        not math.isfinite(limits[1] - limits[0]) or
                        limits[1] <= limits[0]):
                    raise ValueError('{} needs two increasing limits'.format(key))
                value = limits.tolist()
            else:
                value = float(value)
                if not math.isfinite(value) or value < 0. or (
                        value == 0. and key not in ('gap', 'grooves')):
                    raise ValueError('Invalid rendering dimension: {}'.format(key))
                if key == 'grooves':
                    if not value.is_integer():
                        raise ValueError('grooves must be a whole number')
                    value = int(value)
            options[key] = value
        return options

    @property
    def renderOptions(self):
        return self._renderOptions

    @renderOptions.setter
    def renderOptions(self, value):
        try:
            self._renderOptions = self._validate_render_options(
                **({} if value is None else value))
        except (TypeError, ValueError, OverflowError) as error:
            logger.warning('%s: %s', self.name, error)

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, value):
        bl = getattr(self, 'bl', None)
        if bl is None or bl.stagesDict.get(getattr(self, 'uuid', None)) is not self:
            self._name = value
            return

        base_name = str(value) if value not in (None, '', 'None') else type(self).__name__
        name, suffix = base_name, 2
        names = bl.stagenamesToUUIDs
        while names.get(name, self.uuid) != self.uuid:
            name = '{}_{}'.format(base_name, suffix)
            suffix += 1
        if names.get(self._name) == self.uuid:
            del names[self._name]
        self._name = name
        names[name] = self.uuid

    def _can_edit_base(self, field):
        if self.mount is None:
            return True
        logger.warning('%s: %s is calculated when mounted; edit mountOffset',
                       self.name, field)
        return False

    def _set_angle(self, field, value):
        if field != 'positionRoll' and not self._can_edit_base(field):
            return
        try:
            angle = _angle(value)
        except (TypeError, ValueError, OverflowError) as error:
            logger.warning('%s: invalid %s: %s', self.name, field, error)
            return
        setattr(self, '_' + field, angle)

    @property
    def center(self):
        if self.mount is None:
            return self._center
        return tuple(self.globalPose.center)

    @center.setter
    def center(self, value):
        if not self._can_edit_base('center'):
            return
        try:
            self._center = vector3(value, 'center').tolist()
        except (TypeError, ValueError, OverflowError) as error:
            logger.warning('%s: %s', self.name, error)

    @property
    def pitch(self):
        return self._pitch if self.mount is None else self.orientation.pitch

    @pitch.setter
    def pitch(self, value):
        self._set_angle('pitch', value)

    @property
    def roll(self):
        return self._roll if self.mount is None else self.orientation.roll

    @roll.setter
    def roll(self, value):
        self._set_angle('roll', value)

    @property
    def yaw(self):
        return self._yaw if self.mount is None else self.orientation.yaw

    @yaw.setter
    def yaw(self, value):
        self._set_angle('yaw', value)

    @property
    def positionRoll(self):
        return self._positionRoll

    @positionRoll.setter
    def positionRoll(self, value):
        self._set_angle('positionRoll', value)

    @property
    def rotationSequence(self):
        return self._rotationSequence

    @rotationSequence.setter
    def rotationSequence(self, value):
        try:
            _rotation_axes(value)
        except ValueError as error:
            logger.warning('%s: %s', self.name, error)
            return
        self._rotationSequence = value

    @property
    def orientation(self):
        """Resolved world orientation of the base."""
        return self.globalPose.orientation

    @orientation.setter
    def orientation(self, value):
        if not self._can_edit_base('orientation'):
            return
        if not isinstance(value, Orientation):
            logger.warning('%s: orientation must be an Orientation', self.name)
            return
        self._pitch, self._roll, self._yaw = value.as_euler(
            self.rotationSequence, self.positionRoll)

    @property
    def mount(self):
        """Parent frame, stage or first support that carries this frame."""
        return self._mount

    @mount.setter
    def mount(self, value):
        set_mount(self, value)

    @property
    def mount2(self):
        return self._mount2

    @mount2.setter
    def mount2(self, value):
        self._set_mounts({'mount2': value})

    @property
    def mount3(self):
        return self._mount3

    @mount3.setter
    def mount3(self, value):
        self._set_mounts({'mount3': value})

    @property
    def yReference(self):
        return self._yReference

    @yReference.setter
    def yReference(self, value):
        self._set_mounts({'yReference': value})

    @property
    def _mount_parents(self):
        return tuple(mount for mount in (self.mount, self.mount2, self.mount3)
                     if mount is not None)

    def _set_mounts(self, changes, *, strict=False, validate_pose=True):
        try:
            mounts = tuple(
                resolve_mount(changes[key], self.bl) if key in changes
                else getattr(self, key) for key in MOUNT_FIELDS)
            supports = tuple(mount for mount in mounts if mount is not None)
            if len(supports) > 1:
                if isinstance(self, Stage):
                    raise ValueError('Multiple supports require a mounting frame')
                if len(set(supports)) != len(supports):
                    raise ValueError('Frame supports must be distinct stages')
                if any(not isinstance(m, LinearStage) for m in supports):
                    raise ValueError('All frame supports must be linear stages')
                if len(supports) == 3 and any(m.axis != 'z' for m in supports):
                    raise ValueError('All tripod supports must be Z linear stages')

            reference = changes.get('yReference', self._yReference)
            if isinstance(reference, str):
                if reference == 'None':
                    reference = None
                else:
                    matches = [m for m in supports
                               if reference in (m.name, m.uuid)]
                    if len(matches) != 1:
                        raise ValueError('yReference must identify one support')
                    reference = matches[0]
            if reference is not None and reference not in supports:
                if 'yReference' in changes:
                    raise ValueError('yReference must be a frame support')
                reference = None

            pending = list(supports)
            seen = set()
            while pending:
                parent = pending.pop()
                if parent is self:
                    raise ValueError('A mount stack cannot contain a cycle')
                if parent not in seen:
                    seen.add(parent)
                    pending.extend(parent._mount_parents)
            if validate_pose and len(supports) > 1:
                self._support_pose(supports, reference or supports[0], {})
            bl = self.bl
            if (supports and bl is not None and
                    bl.stagesDict.get(self.uuid) is self):
                bl.register_stage(*supports)
        except (ArithmeticError, TypeError, ValueError) as error:
            if strict:
                raise
            logger.warning('%s: %s', self.name, error)
            return False

        self._mount, self._mount2, self._mount3 = (
            supports + (None,) * (len(MOUNT_FIELDS) - len(supports)))
        self._yReference = reference
        return True

    def _support_pose(self, supports, reference, states):
        if len(supports) == 3 and any(stage.axis != 'z' for stage in supports):
            raise ValueError(f'{self.name}: all tripod supports must be Z stages')
        poses = [stage.evaluate(states).mountPose for stage in supports]
        points = np.array([pose.center for pose in poses])
        center = points.mean(axis=0)
        y = points[supports.index(reference)] - center
        y_norm = np.linalg.norm(y)
        if y_norm < 1e-12:
            raise ValueError(f'{self.name}: support centers do not define Y')
        y /= y_norm
        up = np.sum([pose.orientation.z for pose in poses], axis=0)
        if len(poses) == 2:
            z = up - (up @ y) * y
        else:
            z = np.cross(points[1] - points[0], points[2] - points[0])
            if z @ up < 0:
                z = -z
        z_norm = np.linalg.norm(z)
        if z_norm < 1e-12:
            raise ValueError(f'{self.name}: supports do not define a plane')
        z /= z_norm
        return Pose.from_xz(center, x=np.cross(y, z), z=z)

    @property
    def mountOffset(self):
        """Local placement relative to the parent attachment or supports."""
        return self._mountOffset

    @mountOffset.setter
    def mountOffset(self, value):
        set_mount_offset(self, value)

    def _unmounted_pose(self):
        orientation = Orientation(
            pitch=self._pitch, roll=self._roll, yaw=self._yaw,
            positionRoll=self.positionRoll, rotationSequence=self.rotationSequence)
        return Pose._from_orientation(self._center, orientation)

    def _parent_pose(self, states=None):
        if self.mount2 is None:
            return self.mount.evaluate(states).mountPose
        return self._support_pose(
            self._mount_parents, self.yReference or self.mount, states)

    def _global_pose(self, states=None):
        if self.mount is None:
            return self._unmounted_pose()
        pose = self._parent_pose(states) @ self.mountOffset
        orientation = Orientation._from_rotation(
            pose.orientation._rotation, self.rotationSequence,
            self.positionRoll)
        return Pose._from_orientation(pose.center, orientation)

    @property
    def globalPose(self):
        """World pose of the base."""
        return (self._unmounted_pose() if self.mount is None
                else self.evaluate().globalPose)

    @property
    def mountPose(self):
        """World pose of the attachment used by mounted children."""
        return self.evaluate().mountPose

    def _attachment_pose(self, base):
        return base

    def evaluate(self, states=None):
        """Resolve both poses, retaining the last valid state during live edits."""
        if states is None:
            states = {}
        if self not in states:
            try:
                base = self._global_pose(states)
                state = StageState(base, self._attachment_pose(base))
            except (ArithmeticError, TypeError, ValueError) as error:
                message = str(error)
                if self._pose_error != message:
                    logger.warning('%s: cannot update pose (%s)',
                                   self.name, message)
                self._pose_error = message
                state = self._last_valid_state
                if state is None:
                    base = self._unmounted_pose()
                    state = StageState(base, base)
            else:
                self._last_valid_state = state
                self._pose_error = None
            states[self] = state
        return states[self]


class Stage(MountingFrame):
    """Base class for a mounting frame with a moving attachment."""

    _axes = AXES
    _units = raycing.allUnitsLen
    _unitSymbols = raycing.allUnitsLenStr
    _defaultPositionUnit = 'mm'
    _renderStyles = ('auto',)
    _renderSizes = {}
    _renderExtents = ()

    def __init__(self, name='stage', center=(0, 0, 0), pitch=0., roll=0.,
                 yaw=0., positionRoll=0.,
                 rotationSequence=DEFAULT_ROTATION_SEQUENCE, pose=None,
                 mount=None, mountOffset=None, axis=None, position=0.,
                 positionMin=None, positionMax=None, positionUnit=None,
                 bl=None, uuid=None, renderStyle='auto', renderSize=None,
                 renderColor='auto', positionOffset=0., renderOptions=None,
                 direction=1):
        """
        The base is placed using the arguments of :class:`MountingFrame`.
        The following arguments control the moving attachment.

        *axis*: str or None
            Direction of motion in the base's coordinate system. The active
            axes depend on the subclass. None selects its first axis.

        *position*: float
            Actuator setting in *positionUnit*. Values beyond the travel
            limits are clamped to the nearest limit.

        *positionMin*, *positionMax*: float or None
            Inclusive lower and upper travel limits in *positionUnit*.
            None leaves travel unbounded on that side. Tightening a limit
            clamps the current position to the new range.

        *positionUnit*: str or None
            Unit for the position, offset and travel limits. Defaults to 'mm'
            for linear stages and 'rad' for rotation stages. Changing the unit
            converts the settings to preserve the stage's motion and travel.

        *positionOffset*: float
            Actuator setting that corresponds to zero motion, in
            *positionUnit*. Motion is *direction* times
            (``position - positionOffset``). Energy-driven stages use
            a zero offset.

        *direction*: int
            +1 for motion along the positive axis or right-hand rotation,
            -1 to reverse it. On an energy-driven stage this sign applies
            to the calculated Bragg angle.

        *renderOptions*: dict or None
            Glow options for the stage type, including 'style' and 'color'.
            The 'auto' style depends on the actuator axis. Dimensions are
            in mm.


        """
        # Validate the actuator before the mount is registered on the beamline.
        self.bl = bl
        self.name = name
        self._axis = next(iter(self._axes))
        if axis is not None:
            self.axis = axis
        self._positionUnit = self._normalize_position_unit(positionUnit)
        self._direction = 1
        self.direction = direction
        self._position = self._positionOffset = 0.
        self.positionOffset = positionOffset
        self._positionMin = self._positionMax = None
        self.positionMin = positionMin
        self.positionMax = positionMax
        self.position = position
        self._check_position()
        super().__init__(
            name=name, center=center, pitch=pitch, roll=roll, yaw=yaw,
            positionRoll=positionRoll, rotationSequence=rotationSequence,
            pose=pose, mount=mount, mountOffset=mountOffset, bl=bl, uuid=uuid,
            renderStyle=renderStyle, renderSize=renderSize,
            renderColor=renderColor, renderOptions=renderOptions)

    def _check_position(self):
        pass

    @property
    def axis(self):
        return self._axis

    @axis.setter
    def axis(self, value):
        if isinstance(value, str) and value in self._axes:
            if (self._axis == 'z' and value != 'z' and self.bl is not None and
                    any(frame.mount3 is not None and self in frame._mount_parents
                        for frame in self.bl.stagesDict.values())):
                logger.warning('%s: a tripod support must use axis z', self.name)
                return
            self._axis = value
        else:
            logger.warning('%s: axis must be one of %s', self.name,
                           ', '.join(self._axes))

    @property
    def direction(self):
        """Sign of local motion for the converted controller position."""
        return self._direction

    @direction.setter
    def direction(self, value):
        if isinstance(value, str) and value.strip() in ('1', '+1', '-1'):
            value = int(value)
        if (isinstance(value, (int, float, np.integer, np.floating)) and
                not isinstance(value, bool) and value in (-1, 1)):
            self._direction = int(value)
        else:
            logger.warning('%s: direction must be +1 or -1', self.name)

    def _normalize_position_unit(self, unit):
        unit = self._defaultPositionUnit if unit is None else unit
        unit = raycing.normalize_mu(unit)
        if isinstance(unit, str) and unit not in self._units:
            unit = next((key for key, symbol in self._unitSymbols.items()
                         if raycing.normalize_mu(symbol) == unit), unit)
        if not isinstance(unit, str) or unit not in self._units:
            raise ValueError('positionUnit must be one of {}'.format(
                ', '.join(self._units)))
        return unit

    @property
    def positionUnit(self):
        """Unit of position, offset and travel limits."""
        return self._positionUnit

    @positionUnit.setter
    def positionUnit(self, unit):
        try:
            unit = self._normalize_position_unit(unit)
            if unit == self.positionUnit:
                return
            values = self._position_values_in_unit(unit)
            if any(value is not None and not math.isfinite(value)
                   for value in values):
                raise ValueError('converted travel must be finite')
        except (ArithmeticError, TypeError, ValueError) as error:
            logger.warning('%s: %s', self.name, error)
            return

        (self._position, self._positionMin,
         self._positionMax, self._positionOffset) = values
        self._positionUnit = unit

    def _position_values_in_unit(self, unit):
        scale = self._units[self.positionUnit] / self._units[unit]
        values = (self.position, self.positionMin,
                  self.positionMax, self.positionOffset)
        return tuple(None if value is None else value * scale for value in values)

    @property
    def position(self):
        return self._position

    @position.setter
    def position(self, value):
        value = self._travel_value(value, 'position')
        if value is not None:
            self._position = self._clamp_position(value)

    @property
    def positionOffset(self):
        """Controller position at the stage's modeled zero."""
        return self._positionOffset

    @positionOffset.setter
    def positionOffset(self, value):
        value = self._travel_value(value, 'positionOffset')
        if value is not None:
            self._positionOffset = value

    @property
    def positionMin(self):
        return self._positionMin

    @positionMin.setter
    def positionMin(self, value):
        if value is not None:
            value = self._travel_value(value, 'positionMin')
            if value is None:
                return
            if self.positionMax is not None and value > self.positionMax:
                logger.warning('%s: positionMin must not exceed positionMax',
                               self.name)
                return
        self._positionMin = value
        self._position = self._clamp_position(self._position)

    @property
    def positionMax(self):
        return self._positionMax

    @positionMax.setter
    def positionMax(self, value):
        if value is not None:
            value = self._travel_value(value, 'positionMax')
            if value is None:
                return
            if self.positionMin is not None and value < self.positionMin:
                logger.warning('%s: positionMax must not fall below positionMin',
                               self.name)
                return
        self._positionMax = value
        self._position = self._clamp_position(self._position)

    def _travel_value(self, value, field, *, limits=None):
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            pass
        else:
            if math.isfinite(value * self._units[self.positionUnit]):
                return value
        logger.warning('%s: %s must be a finite number', self.name, field)
        return None

    def _clamp_position(self, value, *, limits=None):
        minimum, maximum = ((self.positionMin, self.positionMax)
                            if limits is None else limits)
        if minimum is not None:
            value = max(value, minimum)
        if maximum is not None:
            value = min(value, maximum)
        return value

    def position_to_base_units(self, position):
        """Convert a controller position to local motion in mm or radians."""
        travel = self.direction * (position - self.positionOffset)
        return travel * self._units[self.positionUnit]

    @property
    def _position_in_base_units(self):
        return self.position_to_base_units(self.position)

    def motion_pose(self):
        """Return the transform produced by the actuator in base coordinates."""
        raise NotImplementedError

    def _attachment_pose(self, base):
        return base @ self.motion_pose()


class LinearStage(Stage):
    """A stage that moves its attachment along one axis of the base."""

    _renderStyles = ('auto', 'plates', 'grooved')
    _renderSizes = dict(width=None, topLength=None, bottomLength=None,
                        topHeight=2., bottomHeight=None, grooves=None,
                        grooveWidth=6., grooveDepth=5., gap=0.5)
    _renderExtents = ('width', 'topLength', 'bottomLength')

    def __init__(self, name='linear', axis='x', position=0., **kwargs):
        """
        Placement and travel limits are inherited from :class:`Stage`.

        *axis*: str
            'x', 'y' or 'z' of the stage base. Defaults to 'x'.

        *position*: float
            Current slide position in *positionUnit* ('mm' by default).

        *renderOptions*: dict or None
            Glow styles are 'auto', 'plates' and 'grooved'. Use 'width'
            across travel and 'topLength' and 'bottomLength' along it.
            'topHeight' and 'bottomHeight' set plate thicknesses. Other
            keys are 'grooves', 'grooveWidth', 'grooveDepth' and 'gap'.
            The automatic groove count is one for X/Y and zero for Z.
            The default gap is 0.5 mm.


        """
        super().__init__(name=name, axis=axis, position=position, **kwargs)

    def motion_pose(self):
        return Pose(np.asarray(self._axes[self.axis]) *
                    self._position_in_base_units)


class RotationStage(Stage):
    """A stage that turns its attachment about an axis fixed in the base."""

    _renderStyles = ('auto', 'disk', 'cradle')
    _renderSizes = dict(width=None, length=None, shape=None, topHeight=2.,
                        bottomHeight=2., radius=None)
    _renderExtents = ('width', 'length')

    _axes = {'pitch': AXES['x'], 'roll': AXES['y'], 'yaw': AXES['z']}
    _units = {**raycing.allUnitsAng, 'eV': 1.}
    _unitSymbols = raycing.allUnitsAngStr
    _defaultPositionUnit = 'rad'

    def __init__(self, name='rotation', axis='pitch', position=0.,
                 pivotPoint=(0, 0, 0), crystal=None, **kwargs):
        """
        Placement and travel limits are inherited from :class:`Stage`.

        *axis*: str
            'pitch', 'roll' or 'yaw', corresponding to the base's X, Y or
            Z axis. Defaults to 'pitch'.

        *position*: float
            Current setting in *positionUnit*. Use an angle ('rad' by
            default) or a photon energy with *positionUnit* set to 'eV'.

        *pivotPoint*: 3-sequence of floats
            Point on the rotation axis, in the base coordinates in mm.
            Defaults to the base origin. Set it at the point you want to
            hold fixed, such as the center of a crystal surface.

        *crystal*: material, str or None
            Material or material name for Bragg conversion in eV. The
            material supplies a Bragg angle in radians. When it provides
            ``get_dtheta``, the stage uses the symmetric alignment angle
            ``theta_B - dtheta``. Switching to eV absorbs the angular
            offset into the converted values and reverses the limit
            endpoints.

        *renderOptions*: dict or None
            Glow styles are 'auto', 'disk' and 'cradle'. Automatic rendering
            uses a disk for yaw and a cradle for pitch or roll. Set 'width',
            'length', 'topHeight', 'bottomHeight', 'shape' ('square' or
            'round') and 'radius' to size the model.


        """
        self.bl = kwargs.get('bl')
        self.name = name
        self._crystal = None
        self.crystal = crystal
        if kwargs.get('positionUnit') == 'eV' and self.crystal is None:
            raise ValueError('An eV rotation stage requires a crystal material')
        self._pivotPoint = [0., 0., 0.]
        self.pivotPoint = pivotPoint
        super().__init__(name=name, axis=axis, position=position, **kwargs)

    def _check_position(self):
        if self.positionUnit == 'eV' and self.position <= 0.:
            raise ValueError(
                'An eV rotation stage requires a positive position or minimum')

    @staticmethod
    def _bragg_method(crystal):
        method = getattr(crystal, 'get_Bragg_angle', None)
        if callable(method):
            return method
        return getattr(crystal, 'get_bragg_angle', None)

    @property
    def crystal(self):
        """Material used to convert an eV position to a Bragg angle."""
        return self._crystal

    @crystal.setter
    def crystal(self, value):
        if isinstance(value, (str, bytes)):
            material = raycing.normalize_ref(
                value, self.bl, 'material', target='object')
            if not callable(self._bragg_method(material)):
                logger.warning('%s: unknown Bragg material %r', self.name, value)
                return
            value = material
        if value is None:
            if getattr(self, '_positionUnit', None) == 'eV':
                logger.warning('%s: an eV stage requires a crystal', self.name)
                return
        elif not callable(self._bragg_method(value)):
            logger.warning('%s: crystal must provide a Bragg angle method',
                           self.name)
            return
        if getattr(self, '_positionUnit', None) == 'eV':
            try:
                for energy in (self.position, self.positionMin, self.positionMax):
                    if energy is not None:
                        self._bragg_pitch(value, energy)
            except (ArithmeticError, TypeError, ValueError) as error:
                logger.warning('%s: invalid crystal: %s', self.name, error)
                return
        self._crystal = value

    def _drop_crystal(self):
        """Clear a deleted crystal, keeping the current actuator angle."""
        if self.positionUnit == 'eV':
            self.positionUnit = 'rad'
            if self.positionUnit == 'eV':
                # Invalid calibration may leave only the last valid pose.
                state = self.evaluate()
                rotation = (state.globalPose.orientation._rotation.inv()
                            * state.mountPose.orientation._rotation)
                angle = np.dot(rotation.as_rotvec(), self._axes[self.axis])
                self._position = self.direction * float(angle)
                self._positionMin = self._positionMax = self._position
                self._positionOffset = 0.
                self._positionUnit = 'rad'
                logger.warning('%s: travel held at %g rad after crystal removal',
                               self.name, self._position)
        self.crystal = None

    def _travel_value(self, value, field, *, limits=None):
        value = super()._travel_value(value, field)
        if self.positionUnit == 'eV' and value is not None:
            if field == 'positionOffset':
                if value != 0.:
                    logger.warning('%s: positionOffset requires angular units',
                                   self.name)
                    return None
            elif value <= 0.:
                logger.warning('%s: %s in eV must be positive', self.name, field)
                return None
            else:
                energy = (self._clamp_position(value, limits=limits)
                          if field == 'position' else value)
                try:
                    self._bragg_pitch(self.crystal, energy)
                except (ArithmeticError, TypeError, ValueError) as error:
                    logger.warning('%s: invalid %s: %s', self.name, field, error)
                    return None
        return value

    @classmethod
    def _bragg_pitch(cls, crystal, energy):
        with np.errstate(divide='ignore', invalid='ignore'):
            angle = float(cls._bragg_method(crystal)(energy))
            dtheta = getattr(crystal, 'get_dtheta', None)
            if callable(dtheta):
                angle -= float(dtheta(energy))
        if not math.isfinite(angle):
            raise ValueError('no finite Bragg angle at {:g} eV'.format(energy))
        return angle

    def position_to_base_units(self, position):
        if self.positionUnit == 'eV':
            return self.direction * self._bragg_pitch(self.crystal, position)
        return super().position_to_base_units(position)

    def _position_values_in_unit(self, unit):
        if 'eV' not in (self.positionUnit, unit):
            return super()._position_values_in_unit(unit)

        bragg_angle = self._bragg_method(self.crystal)
        if not callable(bragg_angle):
            raise ValueError('an eV rotation stage requires a crystal material')

        # Bragg energy decreases with angle, so the endpoints change places.
        values = (self.position, self.positionMax, self.positionMin)
        angles = [None if value is None else
                  self.direction * self.position_to_base_units(value)
                  for value in values]
        if unit != 'eV':
            scale = self._units[unit]
            return (*(None if angle is None else angle / scale
                      for angle in angles), 0.)

        # Bragg's law gives E = E_backscatter / sin(theta).
        backscatter = getattr(self.crystal, 'get_backscattering_energy', None)
        if callable(backscatter):
            energy_at_90 = float(backscatter())
        else:
            # Recover the Bragg constant for materials that only supply theta(E).
            reference_energy = 1e6
            energy_at_90 = reference_energy * math.sin(
                float(bragg_angle(reference_energy)))
        corrected = callable(getattr(self.crystal, 'get_dtheta', None))
        energies = []
        for angle in angles:
            if angle is None:
                energies.append(None)
                continue
            if not 0 < angle <= math.pi / 2:
                raise ValueError(
                    'eV requires Bragg angles above 0 and at most 90 deg')
            energy = energy_at_90 / math.sin(angle)
            if corrected:
                # Use the ideal Bragg energy as the starting point.
                try:
                    energy = newton(
                        lambda e: self._bragg_pitch(self.crystal, e) - angle,
                        energy, rtol=1e-12)
                except RuntimeError as error:
                    raise ValueError(
                        'no equivalent Bragg energy for the stage travel'
                    ) from error
            if not math.isfinite(energy) or energy <= 0 or not math.isclose(
                    self._bragg_pitch(self.crystal, energy), angle, rel_tol=1e-9):
                raise ValueError('no equivalent Bragg energy for the stage travel')
            energies.append(energy)
        return (*energies, 0.)

    @property
    def pivotPoint(self):
        """A point on the axis of rotation, in stage-base coordinates (mm)."""
        return self._pivotPoint

    @pivotPoint.setter
    def pivotPoint(self, value):
        try:
            self._pivotPoint = vector3(value, 'pivotPoint').tolist()
        except (TypeError, ValueError, OverflowError):
            logger.warning('%s: pivotPoint must contain three finite numbers',
                           self.name)

    def motion_pose(self):
        pivot = vector3(self.pivotPoint, 'pivotPoint')
        axis = np.asarray(self._axes[self.axis])
        rotation = Rotation.from_rotvec(axis * self._position_in_base_units)
        # T(pivot) @ R @ T(-pivot) fixes every point on the rotation axis.
        return Pose._from_orientation(
            pivot - rotation.apply(pivot), Orientation._from_rotation(rotation))


class Tripod(object):
    """Implements a tripod - a positioning system on three jacks, which can set
    Z, pitch and roll."""
    def __init__(self, jack1=None, jack2=None, jack3=None):
        """*jack1, jack2, jack3*: lists
        are 3D points in global coordinate system at the horizontal state of
        OE.


        """
        if jack1 is None or jack2 is None or jack3 is None:
            raise ValueError('jack1, jack2 and jack3 must be given')

        self.jack1 = list(jack1)  # [x, y, z] in global system
        self.jack2 = list(jack2)  # [x, y, z] in global system
        self.jack3 = list(jack3)  # [x, y, z] in global system
        centerMinusNominal = self.center[2] - self.bl.height
        self.jack1Offset = centerMinusNominal - self.jack1[2]
        self.jack2Offset = centerMinusNominal - self.jack2[2]
        self.jack3Offset = centerMinusNominal - self.jack3[2]
        self.init_jacks_local()
        self.set_jacks()

    @property
    def _jack1Init(self):
        return [self.jack1[0], self.jack1[1],
                self.center[2] - self.jackToMirrorInvariant]

    @property
    def _jack2Init(self):
        return [self.jack2[0], self.jack2[1],
                self.center[2] - self.jackToMirrorInvariant]

    @property
    def _jack3Init(self):
        return [self.jack3[0], self.jack3[1],
                self.center[2] - self.jackToMirrorInvariant]

    def pop_kwargs(self, **kwargs):
        jack1 = kwargs.pop('jack1', None)  # [x, y, z] in global system
        jack2 = kwargs.pop('jack2', None)
        jack3 = kwargs.pop('jack3', None)
        argsT = jack1, jack2, jack3
        return kwargs, argsT

    def init_jacks_local(self):
        """To be invoked in ``self.__init__``. Calculates the invariant offset
        and the jack positions in local virgin system."""
        if not (self.jack1[2] == self.jack2[2] == self.jack3[2]):
            raise ValueError('The mirror must be initially horizontal!')
        self.jackToMirrorInvariant = self.center[2] - self.jack1[2]
# jacks in local virgin system
        self.jack1local = [ji - ci for ji, ci in zip(self.jack1, self.center)]
        self.jack2local = [ji - ci for ji, ci in zip(self.jack2, self.center)]
        self.jack3local = [ji - ci for ji, ci in zip(self.jack3, self.center)]
        for jl in [self.jack1local, self.jack2local, self.jack3local]:
            jl[0], jl[1] = raycing.rotate_z(jl[0], jl[1], self.bl.cosAzimuth,
                                            self.bl.sinAzimuth)

    def set_jacks(self):
        """Finds z of each jack given the center, pitch and roll values."""
#        Ax + By + Cz = D in local system:
        A, B, C = 0.0, 0.0, 1.0
        pitch = self.pitch * math.cos(self.positionRoll)
        if self.roll != 0:
            cosRoll = math.cos(self.roll)
            sinRoll = math.sin(self.roll)
            A, C = raycing.rotate_y(A, C, cosRoll, sinRoll)
        if pitch != 0:
            cosPitch = math.cos(pitch)
            sinPitch = math.sin(pitch)
            B, C = raycing.rotate_x(B, C, cosPitch, sinPitch)
# D of optical plane = 0 because (0, 0, 0) belongs to it:
        D = 0
# D of balls plane:
#        D -= self.jackToMirrorInvariant * (A**2 + B**2 + C**2)**0.5
#        but because rotations are unitary (A**2 + B**2 + C**2) = 1 and:
        D -= self.jackToMirrorInvariant

        for jl, j in zip([self.jack1local, self.jack2local, self.jack3local],
                         [self.jack1, self.jack2, self.jack3]):
# C is never 0 because the plane through the 3 balls is never vertical
            jl[2] = (D - A*jl[0] - B*jl[1]) / C
            j[2] = jl[2] + self.center[2]
        self.jack1Calib = self.jack1[2] + self.jack1Offset
        self.jack2Calib = self.jack2[2] + self.jack2Offset
        self.jack3Calib = self.jack3[2] + self.jack3Offset

    def get_orientation(self):
        """Finds orientation (pitch, roll and central Z) given the jacks."""
        if not hasattr(self, 'jack1'):  # not yet initialized
            return
#        Ax + By + Cz = D in global system:
        A = (self.jack2[1]-self.jack1[1]) * (self.jack3[2]-self.jack1[2])\
            - (self.jack3[1]-self.jack1[1]) * (self.jack2[2]-self.jack1[2])
        B = (self.jack3[0]-self.jack1[0]) * (self.jack2[2]-self.jack1[2])\
            - (self.jack2[0]-self.jack1[0]) * (self.jack3[2]-self.jack1[2])
        C = (self.jack2[0]-self.jack1[0]) * (self.jack3[1]-self.jack1[1])\
            - (self.jack3[0]-self.jack1[0]) * (self.jack2[1]-self.jack1[1])
        ABCNorm = (A**2 + B**2 + C**2)**0.5
        if C < 0:
            ABCNorm *= -1  # its normal looks upwards!
        A /= ABCNorm
        B /= ABCNorm
        C /= ABCNorm
        D = A*self.jack1[0] + B*self.jack1[1] + C*self.jack1[2]  # balls plane
        D += self.jackToMirrorInvariant  # of optical plane
# C is never 0, i.e. the normal to the optical element is never horizontal
        self.center[2] = (D - A*self.center[0] - B*self.center[1]) / C

# A  and B in local system (C is unchanged):
        locA, locB = raycing.rotate_z(
            A, B, self.bl.cosAzimuth, self.bl.sinAzimuth)
        rollInit = getattr(self, '_rollInit', self.roll)
        pitchInit = getattr(self, '_pitchInit', self.pitch)
        tanRoll = locA / C
        self.roll = math.atan(tanRoll)
        self._rollInit = rollInit
        tanPitch = -locB / (locA*math.sin(self.roll) + C*math.cos(self.roll))
        self.pitch = math.atan(tanPitch) * math.cos(self.positionRoll)
        self._pitchInit = pitchInit


class OneXStage(object):
    """A simple X-stage."""
    def __init__(self, dx=0):
        """dx is the nominal x shift of the center in local system."""
        self.dx = dx

        if self.surface is None:
            return
        if not raycing.is_sequence(self.surface):
            raise ValueError('"surface" must be a sequence!')

        for alim in (self.limOptX, self.limOptY):
            if alim is not None:
                if not (raycing.is_sequence(alim[0]) and
                        raycing.is_sequence(alim[1])):
                    raise ValueError('"limOptX" must be a tuple of sequences!')
                if not (len(alim[0]) == len(alim[1]) == len(self.surface)):
                    raise ValueError(
                        'len(self.limOptX[0,1]) != len(surface) !!!')

        for alim in (self.limPhysX[0], self.limPhysX[1],
                     self.limPhysY[0], self.limPhysY[1]):
            if raycing.is_sequence(alim):
                if len((self.surface)) != len(alim):
                    raise ValueError(
                        'length of "surface" and "limPhys..." must be equal!')

    def pop_kwargs(self, **kwargs):
        dx = kwargs.pop('dx', 0)
        argsX = dx,
        return kwargs, argsX

    def select_surface(self, surfaceName):
        """Updates self.curSurface index and finds dx offset corresponding to
        the requested surface."""
        if self.surface is None:
            return
        self.curSurface = self.surface.index(surfaceName)
        cs = self.curSurface
        if self.limOptX is None:
            self.dx = -(self.limPhysX[0][cs] + self.limPhysX[1][cs]) * 0.5
        else:
            self.dx = -(self.limOptX[0][cs] + self.limOptX[1][cs]) * 0.5
        self.get_surface_limits()


class TwoXStages(OneXStage):
    """Two X-stages which can change X and yaw."""
    def __init__(self, tx1=None, tx2=None, dx=0):
        """tx1, tx2 [lists!] are [x, y] points in local system.
        dx is the nominal x shift of the center in local system.
        """
        if tx1 is None or tx2 is None:
            raise ValueError('tx1 and tx2 must be given')

        self._tx1Init = list(tx1)
        self._tx2Init = list(tx2)
        self.tx1 = list(tx1)  # [x, y] in local system
        self.tx2 = list(tx2)  # [x, y] in local system
        if self.tx2[1] == self.tx1[1]:
            raise ValueError('tx1 and tx2 stages must be at different y''s!')
        OneXStage.__init__(self, dx)
        self.set_x_stages()

    def pop_kwargs(self, **kwargs):
        tx1 = kwargs.pop('tx1', None)  # [x, y] in local system
        tx2 = kwargs.pop('tx2', None)  # [x, y] in local system
        dx = kwargs.pop('dx', 0)
        argsX = tx1, tx2, dx
        return kwargs, argsX

    def set_x_stages(self):
        """Finds x of each stage given the x shift and yaw."""
        tanYaw = math.tan(self.yaw)
        self.tx1[0] = (-tanYaw*self.tx1[1] + self.dx)
        self.tx2[0] = (-tanYaw*self.tx2[1] + self.dx)
        if self.positionRoll != 0:
            self.tx1[0] *= math.cos(self.positionRoll)
            self.tx2[0] *= math.cos(self.positionRoll)

    def select_surface(self, surfaceName):
        OneXStage.select_surface(self, surfaceName)
        self.set_x_stages()

    def get_orientation(self):
        """Finds orientation (x shift and yaw) given the tx1 and tx2 stages."""
        if not hasattr(self, 'tx1') or not hasattr(self, 'tx2'):
            return

        tx10 = self.tx1[0]
        tx20 = self.tx2[0]
        if self.positionRoll != 0:
            tx10 *= math.cos(self.positionRoll)
            tx20 *= math.cos(self.positionRoll)
        self.dx = tx10 - (tx20-tx10) * self.tx1[1] / (self.tx2[1]-self.tx1[1])
        self.yaw = -math.atan((tx20-tx10) / (self.tx2[1]-self.tx1[1]))

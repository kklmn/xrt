# -*- coding: utf-8 -*-
r"""
.. _kinematics-tutorial:

Positioning optics with stages
------------------------------

Stages in xrt let you move an optic the way you would on a beamline.
To raise a mirror, change the position of its lift. To turn an assembly,
rotate the stage that carries it. xrt works out the new positions and
angles of the attached parts.

All optical elements now support attaching to movable stages and solid frames
via the ``mount`` property. A mount is useful when several parts move together
or when one movement changes the direction of the next, as when a rotation
stage carries a linear slide.

You can still place a mirror directly with ``center``, ``pitch``, ``roll``
and ``yaw`` (or local X and Z vectors if it's a screen or an aperture),
these fields work as usual when ``mount=None``.

Put a mirror on a granite base
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Start with a fixed support, a ``MountingFrame``. Take its origin to be
the point on top of the granite where you will attach the mirror. With
the source at the origin and the beam along +Y, put the granite's top
10000 mm downstream and 100 mm below the beam. 

The mirror's origin is on its reflecting surface. For a 10 mm thick
mirror, set the Z component of ``mountOffset.center`` to 10 mm so its
back rests on the granite. Use ``renderOptions`` to draw the granite
and the mirror at their chosen thicknesses in xrtGlow.

.. code-block:: python

    from xrt.backends.raycing import stages
    from xrt.backends.raycing.oes import OE

    granite = stages.MountingFrame(
        name='Granite', center=(0, 10000, -100),
        renderOptions={'width': 200, 'length': 300, 'height': 50})
    mirror = OE(
        name='Mirror', mount=granite,
        mountOffset={'center': (0, 0, 10), 'pitch': 0, 'roll': 0, 'yaw': 0},
        limPhysX=(-20, 20), limPhysY=(-50, 50),
        renderOptions={'thickness': 10})

The mirror's ``mount`` identifies what carries it. Its ``mountOffset``
uses the familiar center and angles, measured from the granite's
attachment point and along its local axes. The zero angles keep the
mirror aligned with the granite. If you tilt the granite, the mirror
follows that tilt.

Once the mirror has a mount, its own ``center`` and angles become
read-only. They report where the mirror ended up in the beamline. To
slide the mirror across the granite, change the X and Y components of
its offset. Keep the Z offset at 10 mm so its back stays on the surface.

.. code-block:: python

    mirror.mountOffset.center = [20, 30, 10]
    print(mirror.center)  # (20.0, 10030.0, -90.0)

.. figure:: _images/kinematics/granite-mirror.png
   :alt: A flat mirror shifted across the top of a granite base.
   :width: 100%

   The mirror sits on the granite after shifting 20 mm in X and 30 mm
   in Y.

Add a vertical stage
~~~~~~~~~~~~~~~~~~~~

Now put a ``LinearStage`` between the granite and the mirror. The stage
has a fixed bottom that sits on the granite and a moving top that
carries the mirror. In this example the lift is 10 mm tall at zero
travel. Set that height with its mounting offset, and draw the lift
with a 4 mm top plate, a 1 mm gap and a 5 mm bottom plate.

.. code-block:: python

    lift = stages.LinearStage(
        name='Lift', mount=granite, mountOffset={'center': (0, 0, 10)},
        axis='z', positionUnit='mm', positionMin=0, positionMax=20,
        renderOptions={'topHeight': 4, 'gap': 1, 'bottomHeight': 5})
    mirror.mount = lift
    mirror.mountOffset.center[:2] = (0, 0)  # Center the mirror on the lift.
    print(mirror.center)  # (0.0, 10000.0, -80.0)

    lift.position = 5
    print(mirror.center)  # (0.0, 10000.0, -75.0)

Change ``lift.position`` to raise or lower the mirror. The bottom stays
on the granite as the top moves along the stage's local Z axis. The
mirror's 10 mm offset above the moving top stays the same.

.. figure:: _images/kinematics/mirror-lift.png
   :alt: A mirror on a vertical lift with its bottom plate on the granite.
   :width: 100%

   At 5 mm of travel, the lift carries the mirror up while its bottom
   plate stays on the granite.

In xrtQook, add the frame and the lift on the **Stages** tab. Set
``mount`` and edit ``mountOffset`` on the part you are attaching, just
as in the Python example.

From one stage to an assembly
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Attach stages the same way you attach the mirror. A mounted stage's base
is placed relative to its parent. Its attachment moves with ``position``.
A ``RotationStage`` turns around an axis aligned with the base's X, Y or Z.
Use ``pivotPoint`` in the stage's local coordinates to place that axis
away from the base origin.

In the API, a *pose* groups a center and an orientation. ``globalPose``
describes where an element ended up, or where a stage's base is.
``mountPose`` describes where its attachment is after any stage motion.
These are calculated values. To build the assembly, use the familiar
placement fields, ``mount`` and the ``mountOffset`` dictionary.

Explore a fixed-exit monochromator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Open ``dcm_stages.xml`` in xrtQook to see how these connections build a
Si(111) double-crystal monochromator with a nominal 10 mm exit offset.
Trace the mounts from the bottom up. The base lift carries both slits
and the Bragg disk. The disk carries the first crystal and the stages
for the second crystal. The second crystal rides on a longitudinal
slide, a perpendicular slide and a cradle for fine angular adjustment.

Open the beamline in xrtGlow and look at the local axes and stage motion.
The saved scan moves ``X2_perpendicular.position`` from -3 to +5 mm with
the source energy setting held at 12.5 keV. Watch the transmitted beam
at the exit screen as the slide moves.

.. figure:: _images/kinematics/fixed-exit-dcm.png
   :alt: Side view of the Bragg disk, crystal stages and vertically offset beam.
   :width: 100%

   The side-mounted Bragg disk carries both crystals. The beam leaves
   above its incident path.

Try a horizontal bounce
~~~~~~~~~~~~~~~~~~~~~~~

Work in a copy of the DCM project. In the **Stages** tab, open
``Bragg_disk.mountOffset``. Set ``roll`` to zero and change ``center``
from ``(-10, 0, 250)`` to ``(0, 0, 240)``. The center adjustment keeps
the first crystal on the incident beam. The disk now turns about the
vertical axis and carries both crystals into a horizontal diffraction
plane.

The exit offset now points 10 mm toward -X. The downstream slit and
screen have their own placement, so move them to the new beam path.

* Set ``Slit_2.mountOffset.center`` to ``(-10, 200, 250)`` in the
  base lift's coordinates.
* Set ``Exit_screen.center`` to ``(-10, 12000, 0)`` in beamline
  coordinates.

View the assembly from above in xrtGlow. Run the same scan and watch
the exit beam move sideways across the screen.

.. figure:: _images/kinematics/horizontal-dcm.png
   :alt: Top view of the horizontal DCM with the beam displaced sideways.
   :width: 100%

   With the Bragg disk mounted flat, diffraction shifts the beam
   sideways.

.. _kinematics-tripod-mirror:

Supporting a mirror with a tripod and bipod
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Open ``tripod_mirror.xml`` in xrtQook. In the **Stages** tab, find
``MirrorSupport``, which sits on three vertical stages on the granite.
Above it, two horizontal stages carry the frame named ``Xmovable``.
The tripod adjusts height and tilt. The two-support mount, or bipod,
adjusts the sideways position and yaw.

.. figure:: _images/kinematics/tripod-bipod.png
   :alt: Mirror assembly with two horizontal slides on a platform supported by a tripod.
   :width: 100%

   The three vertical supports sit on the granite. The two horizontal
   slides sit above them and carry the upper frame.

A ``MountingFrame`` takes two linear supports through ``mount`` and
``mount2``. For a tripod, also set ``mount3`` and use Z stages for all
three supports. xrt uses each stage's moving attachment point to build
a local coordinate system for the frame.

* **Center and Y axis.** The origin is halfway between two attachment
  points or at the average of all three for a tripod. The local +Y axis
  points from that origin toward the support named by ``yReference``.
  If you leave ``yReference`` empty, it points toward ``mount``.
* **Two supports.** Local +Z points as close as possible to the average
  of the supports' +Z directions while staying perpendicular to Y.
* **Three supports.** The three points define a plane. Local +Z is
  perpendicular to that plane and points toward the supports' average
  +Z direction.

Local X is the cross product of Y and Z. xrt then applies the frame's
``mountOffset`` in these coordinates. With a zero offset, the frame has
the center and axes calculated directly from the supports.

Try changing the tripod's ``position`` values in xrtGlow. Adding the
same amount to ``Upstream_left``, ``Upstream_right`` and
``Downstream_center`` raises the whole assembly. Raising just
``Downstream_center`` tilts the support plane about the line through the
two upstream attachment points, changing the frame's pitch.

For the bipod, start with ``Xstage1`` and ``Xstage2`` both at -25 mm.
Edit one stage's ``position`` at a time in xrtQook. In xrtGlow, view
``Xmovable`` from above with its local axes visible.

#. Set ``Xstage1.position`` to -20 mm. The frame starts to turn and its
   center shifts 2.5 mm along ``MirrorSupport``'s local X axis.
#. Set ``Xstage2.position`` to -30 mm. The frame turns further and its
   center returns to its starting point. The two stages have now moved
   by equal amounts in opposite directions.
#. Set ``Xstage2.position`` to -20 mm to match ``Xstage1``. The frame
   returns to its starting yaw, with its center 5 mm farther along
   ``MirrorSupport``'s local X axis.
"""

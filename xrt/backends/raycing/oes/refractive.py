# -*- coding: utf-8 -*-
import copy
import numpy as np
import inspect

from ... import raycing
from .. import sources as rs

from .dcm import DCM


class Plate(DCM):
    """Body with two surfaces. Derived from :class:`DCM` because it also has two
    interfaces but the parameters referring to the 2nd crystal are ignored.

    Set ``overEdge='all'`` to let rays missing both faces pass unchanged as
    over rays. Rays hitting only one face are lost. The two-surface model
    does not trace refraction through the sides.
    """

    _defaultOverEdge = ''
    # A plate miss can only be classified after checking both surfaces.
    _alarmPerSurface = False
    hiddenMethods = DCM.hiddenMethods + ['double_reflect']
    hiddenParams = ['order', 'bragg', 'cryst1roll', 'cryst2roll',
                    'cryst2pitch', 'cryst2finePitch', 'cryst2perpTransl',
                    'cryst2longTransl', 'limPhysX2', 'limPhysY2', 'limOptX2',
                    'limOptY2', 'surface', 'material2', 'fixedOffset',
                    'braggOffset']

    def __init__(self, *args, **kwargs):
        r"""
        *t*: float
            Thickness in mm.

        *wedgeAngle*: float
            Relative angular misorientation of the back plane.

        *overEdge*: str
            Defaults to ``''`` (no bypass). Specify edges in the local
            coordinates of the entrance face, or ``'all'`` for all edges.

        """
        kwargs = self.__pop_kwargs(**kwargs)
        DCM.__init__(self, *args, **kwargs)
        self.cryst2perpTransl = -self.t
        self.cryst2pitch = self.wedgeAngle
        if isinstance(self.limPhysX, (list, tuple)):
            self.limPhysX2 = [-x for x in reversed(self.limPhysX)]
        else:
            self.limPhysX2 = self.limPhysX
        self.limPhysY2 = self.limPhysY
        if isinstance(self.limOptX, (list, tuple)):
            self.limOptX2 = [-x for x in reversed(self.limOptX)]
        else:
            self.limOptX2 = self.limOptX
        self.limOptY2 = self.limOptY
#        self.material2 = self.material

    def _resolve_material(self, mat):
        return raycing.normalize_ref(
            mat, self.bl, 'material', target='object')

    @property
    def t(self):
        return self._t

    @t.setter
    def t(self, t):
        self._t = 0 if t is None else t
        self.cryst2perpTransl = -self._t

    @property
    def limPhysX(self):
        return self._limPhysX

    @limPhysX.setter
    def limPhysX(self, limPhysX):
        if limPhysX is None:
            self._limPhysX = raycing.Limits([-raycing.maxHalfSizeOfOE,
                                             raycing.maxHalfSizeOfOE])
            self._limPhysX2 = raycing.Limits([-raycing.maxHalfSizeOfOE,
                                              raycing.maxHalfSizeOfOE])
#        elif isinstance(limPhysX, (list, tuple)): # np.arrays?
#            self._limPhysX = raycing.Limits(limPhysX)
#            self._limPhysX2 = raycing.Limits(
#                    [-x for x in reversed(limPhysX)])
        else:
            self._limPhysX = raycing.Limits(limPhysX)
            self._limPhysX2 = raycing.Limits(
                    [-x for x in reversed(limPhysX)])
        self.get_surface_limits()

    @property
    def limPhysY(self):
        return self._limPhysY

    @limPhysY.setter
    def limPhysY(self, limPhysY):
        if limPhysY is None:
            self._limPhysY = raycing.Limits([-raycing.maxHalfSizeOfOE,
                                             raycing.maxHalfSizeOfOE])
            self._limPhysY2 = raycing.Limits([-raycing.maxHalfSizeOfOE,
                                              raycing.maxHalfSizeOfOE])
        else:
            self._limPhysY = raycing.Limits(limPhysY)
            self._limPhysY2 = raycing.Limits(
                    [-x for x in reversed(limPhysY)])
        self.get_surface_limits()

    @property
    def material(self):
        m = self._material
        if raycing.is_sequence(m):
            return [self._resolve_material(x) for x in m]
        else:
            return self._resolve_material(m)

    @property
    def material2(self):
        m = self._material2
        if raycing.is_sequence(m):
            return [self._resolve_material(x) for x in m]
        else:
            return self._resolve_material(m)

    @material2.setter
    def material2(self, material2):
        self._material2 = material2

    @material.setter
    def material(self, material):
        self._material = material
        self._material2 = material

        mats = material if raycing.is_sequence(material) else (material,)

        for m in mats:
            mat = self._resolve_material(m)

            if mat is None:
                continue

            if mat.kind not in "plate lens FZP":
                try:
                    name = self.name
                except AttributeError:
                    name = self.__class__.__name__

                raycing.colorPrint(
                    'Warning: material of {0} is not of kind {1}!'
                    .format(name, "plate or lens or FZP"),
                    "YELLOW"
                )

    @property
    def wedgeAngle(self):
        return self._wedgeAngle

    @wedgeAngle.setter
    def wedgeAngle(self, wedgeAngle):
        self._wedgeAngle = raycing.auto_units_angle(wedgeAngle)
        self._wedgeAngleInit = copy.deepcopy(wedgeAngle)
        self.cryst2pitch = self._wedgeAngle

    def __pop_kwargs(self, **kwargs):
        self.t = kwargs.pop('t', 0)  # difference of z zeros in mm
        self.wedgeAngle = kwargs.pop('wedgeAngle', 0)
        return kwargs

    def assign_auto_material_kind(self, material):
        material.kind = 'plate'

    def rays_good(self, x, y, z, is2ndXtal=False):
        """Classify both faces in entrance coordinates. Exit x is reversed."""
        return super().rays_good(-x if is2ndXtal else x, y, z)

    @staticmethod
    def _get_surface_footprint(beam):
        good = (beam.state == 1) | (beam.state == 2)
        if not np.any(good):
            return None
        coordinates = np.vstack((beam.x[good], beam.y[good], beam.z[good]))
        return np.vstack((np.min(coordinates, axis=1),
                          np.max(coordinates, axis=1)))

    @raycing.append_to_flow_decorator
    def double_refract(self, beam=None, needLocal=True,
                       returnLocalAbsorbed=None):
        """
        Returns the refracted beam in global and two local (if *needLocal*
        is true) systems.

        .. note::
            ``needLocal`` is script-only and unavailable in the GUI.
            ``returnLocalAbsorbed`` is deprecated and unavailable in the GUI.

        *needLocal*: bool
            Script-only option. If False, avoids separate local-beam
            copies when only the global output is needed. The return
            tuple keeps the same length, but its local outputs must
            not be used as local-coordinate beams. xrtQook does not
            expose this option and ignores its value when importing
            layouts, using the default True.

        *returnLocalAbsorbed*: None, int
            --DEPRECATED--


        .. Returned values: beamGlobal, beamLocal1, beamLocal2
        """
#        kwArgsIn = {'needLocal': needLocal,
#                    'returnLocalAbsorbed': returnLocalAbsorbed}
#        if self.bl is not None:
#            if self.bl.flowSource != 'multiple_refract':
#                if raycing.is_valid_uuid(beam):
#                    kwArgsIn['beam'] = beam
#                    beam = self.bl.beamsDictU[beam]['beamGlobal']
#                else:
#                    kwArgsIn['beam'] = beam.parentId
#            self.bl.auto_align(self, beam)
#        self.material2 = self.material
#        self.cryst2perpTransl = -self.t
        if self.bl is not None:
            tmpFlowSource = self.bl.flowSource
            if self.bl.flowSource != 'multiple_refract':
                self.bl.flowSource = 'double_refract'

        gb, lb1, lb2 = self.double_reflect(
            beam=beam, needLocal=needLocal, fromVacuum2=False)

        # Only a miss on both faces can bypass the plate.
        over1 = lb1.state == 3
        over2 = gb.state == 3
        clipped = over1 ^ over2
        gb.state[clipped] = lb2.state[clipped] = self.lostNum
        if np.any(over1):
            rs.copy_beam(gb, beam, over1)

        if self.alarmLevel is not None:
            raycing.check_alarm(self, beam.state > 0, gb, incidentBeam=beam)

        if needLocal:
            footprints = [self._get_surface_footprint(lb)
                          for lb in (lb1, lb2)]
            self.footprint = footprints if all(
                footprint is not None for footprint in footprints) else []
        else:
            self.footprint = []

        if self.bl is not None:
            if self.bl.flowSource == 'double_refract':
                self.bl.flowSource = tmpFlowSource

#        if returnLocalAbsorbed is not None:
#            if returnLocalAbsorbed == 0:
#                absorbedLb = rs.Beam(copyFrom=lb2)
#                absorbedLb.absorb_intensity(beam)
#                lb2 = absorbedLb
#            elif returnLocalAbsorbed == 1:
#                absorbedLb = rs.Beam(copyFrom=lb1)
#                absorbedLb.absorb_intensity(beam)
#                lb1 = absorbedLb
#            elif returnLocalAbsorbed == 2:
#                absorbedLb = rs.Beam(copyFrom=lb2)
#                absorbedLb.absorb_intensity(lb1)
#                lb2 = absorbedLb
#        gb.parentId = self.uuid
#        lb1.parentId = self.uuid
#        lb2.parentId = self.uuid
        raycing.append_to_flow(self.double_refract, [gb, lb1, lb2],
                               inspect.currentframe())

#        if self.bl.flowSource != 'multiple_refract':
#            self.bl.flowU[self.uuid] = {'method': self.double_refract,
#                                        'kwArgsIn': kwArgsIn}
#            self.bl.beamsDictU[self.uuid] = {'beamGlobal': gb,
#                                             'beamLocal1': lb1,
#                                             'beamLocal2': lb2}

        return gb, lb1, lb2

    double_refract.hiddenParams = {'needLocal', 'returnLocalAbsorbed'}


class ParaboloidFlatLens(Plate):
    """Refractive lens or a stack of lenses (CRL) with one side
    as paraboloid and the other one flat."""

    hiddenMethods = Plate.hiddenMethods + ['double_refract']
    cl_plist = ("zmax", "focus")
    cl_local_z = """
    float local_z1(float8 cl_plist, float x, float y)
    {
        float res;
        res = 0.25 * (x * x + y * y) / cl_plist.s1;
        if  (res > cl_plist.s0) res = cl_plist.s0;
        return res;
    }

    float local_z2(float8 cl_plist, float x, float y)
    {
      return 0;
    }

    float local_z(float8 cl_plist, int i, float x, float y)
    {
        float res=0;
        if (i == 1)
            res = local_z1(cl_plist, x, y);
        if (i == 2)
            res = local_z2(cl_plist, x, y);
        return res;
    }"""
    cl_local_n = """
    float3 local_n1(float8 cl_plist, float x, float y)
    {
        float3 res;
        res.s0 = -x / (2*cl_plist.s1);
        res.s1 = -y / (2*cl_plist.s1);
        float z = (x*x + y*y) / (4*cl_plist.s1);
        if (z > cl_plist.s0)
        {
            res.s0 = 0;
            res.s1 = 0;
        }
        res.s2 = 1.;
        return normalize(res);
    }

    float3 local_n2(float8 cl_plist, float x, float y)
    {
      return (float3)(0.,0.,1.);
    }

    float3 local_n(float8 cl_plist, int i, float x, float y)
    {
        float3 res=0;
        if (i == 1)
            res = local_n1(cl_plist, x, y);
        if (i == 2)
            res = local_n2(cl_plist, x, y);
        return res;
    }"""

    def __init__(self, *args, **kwargs):
        r"""
        *focus*: float or 2-tuple (*focalDistance*, *E*)
            The focal distance of the of paraboloid in mm. It can also be
            calculated automatically for *focalDistance* at energy *E*. In this
            case, *nCRL* must be an integer. The paraboloid is then defined by
            the equation:

            .. math::
                z = (x^2 + y^2) / (4 * \mathit{focus})

            .. note::

                This is not the focal distance of the lens but of the
                parabola! The former also depends on the refractive index.
                *focus* is only a shape parameter!

        *pitch*: float
            the default value is set to π/2, i.e. to normal incidence.

        *zmax*: float
            If given, limits the *z* coordinate; the object becomes then a
            plate of the thickness *zmax* + *t* with a paraboloid hole at the
            origin.

        *nCRL*: int or 2-tuple (*focalDistance*, *E*)
            If used as CRL (a stack of several lenslets), the number of the
            lenslets nCRL is either given by the user directly or calculated
            for *focalDistance* at energy *E* and then rounded. The lenses are
            stacked along the local [0, 0, -1] direction with the step equal to
            *zmax* + *t* for curved-flat lenses or 2\ *\ *zmax* + *t* for
            double curved lenses. For propagation with *nCRL* > 1 please use
            :meth:`multiple_refract`.


        """
        kwargs = self.__pop_kwargs(**kwargs)
        Plate.__init__(self, *args, **kwargs)

    @property
    def nCRL(self):
        nCRL = getattr(self, '_nCRL', 1)
        if isinstance(nCRL, (list, tuple)):
            material = self.material
            if material is not None and hasattr(
                    material, 'get_refractive_index'):
                return max(int(round(self.get_nCRL(*nCRL))), 1)
            return 1
        return nCRL

    @nCRL.setter
    def nCRL(self, nCRL):
        if isinstance(nCRL, (int, float)):
            self._nCRL = max(int(round(nCRL)), 1)
        elif isinstance(nCRL, (list, tuple)):
            if isinstance(getattr(self, '_focus', None), (list, tuple)):
                self._focus = self.focus
            self._nCRL = tuple(nCRL)
        else:
            self._nCRL = 1
#            raise ValueError("wrong nCRL value!")

    @property
    def focus(self):
        focus = getattr(self, '_focus', 1.)
        if isinstance(focus, (list, tuple)):
            material = self.material
            if material is not None and hasattr(
                    material, 'get_refractive_index'):
                return self.get_focus(*focus)
            return 1.
        return focus

    @focus.setter
    def focus(self, focus):
        if isinstance(focus, (int, float)):
            self._focus = focus
        elif isinstance(focus, (list, tuple)):
            if isinstance(getattr(self, '_nCRL', None), (list, tuple)):
                self._nCRL = self.nCRL
            self._focus = tuple(focus)
        else:
            self._focus = 1.

    def __pop_kwargs(self, **kwargs):
        focus = kwargs.pop('focus', 1.)
        nCRL = kwargs.pop('nCRL', 1)
        if isinstance(focus, (list, tuple)) and isinstance(
                nCRL, (list, tuple)):
            print("'focus' and 'nCRL' cannot be both automatic")
            nCRL = 1
        self.focus = focus
        self.nCRL = nCRL

        self.zmax = kwargs.pop('zmax', None)
        kwargs['pitch'] = kwargs.get('pitch', np.pi/2)
        return kwargs

    def assign_auto_material_kind(self, material):
        material.kind = 'lens'

    def local_z1(self, x, y):
        """Determines the surface height of OE at (x, y) position."""
        z = (x**2 + y**2) / (4 * self.focus)
        if self.zmax is not None:
            z[z > self.zmax] = self.zmax
        return z

    def local_n1(self, x, y):
        """Determines the normal vector of OE at (x, y) position."""
        a = -x / (2*self.focus)  # -dz/dx
        b = -y / (2*self.focus)  # -dz/dy
        if self.zmax is not None:
            z = (x**2 + y**2) / (4*self.focus)
            if isinstance(a, np.ndarray):
                a[z > self.zmax] = 0
            if isinstance(b, np.ndarray):
                b[z > self.zmax] = 0
        c = np.ones_like(x)
        norm = (a**2 + b**2 + 1)**0.5
        return [a/norm, b/norm, c/norm]

    def local_z2(self, x, y):
        return np.zeros_like(y)

    def local_n2(self, x, y):
        a = np.zeros_like(y)
        b = np.zeros_like(y)
        c = np.ones_like(y)
        return [a, b, c]

    def local_z(self, x, y):
        return self.local_z1(x, y)  # returns the 1st surface

    def local_n(self, x, y):
        return self.local_n1(x, y)  # returns the 1st surface

    def get_nCRL(self, f, E):
        nCRL = 1
        if all([hasattr(self, val) for val in ['focus', 'material']]) and \
                (self.focus is not None) and (self.material is not None):
            if isinstance(self, DoubleParabolicCylinderLens):
                nFactor = 0.5  # or 1 if as staggered pairs
            elif isinstance(self, DoubleParaboloidLens):
                nFactor = 0.5
            elif isinstance(self, ParabolicCylinderFlatLens):
                nFactor = 1  # or 2 if as staggered pairs
            elif isinstance(self, ParaboloidFlatLens):
                nFactor = 1
            df = 1. - self.material.get_refractive_index(E).real
            nCRL = self.focus / (f*df) * (2*nFactor)
        return nCRL

    def get_focus(self, f, E):
        focus = 1.
        if all([hasattr(self, val) for val in ['nCRL', 'material']]) and \
                (self.nCRL is not None) and (self.material is not None):
            if isinstance(self, DoubleParabolicCylinderLens):
                nFactor = 0.5  # or 1 if as staggered pairs
            elif isinstance(self, DoubleParaboloidLens):
                nFactor = 0.5
            elif isinstance(self, ParabolicCylinderFlatLens):
                nFactor = 1  # or 2 if as staggered pairs
            elif isinstance(self, ParaboloidFlatLens):
                nFactor = 1
            df = 1. - self.material.get_refractive_index(E).real
            focus = (f*df) * self.nCRL / (2*nFactor)
        return focus

    @raycing.append_to_flow_decorator
    def multiple_refract(self, beam=None, needLocal=True,
                         returnLocalAbsorbed=None):
        """
        Sequentially applies the :meth:`double_refract` method to the stack of
        lenses, center of each of *nCRL* lens is shifted by *zmax* mm
        relative to the previous one along the beam propagation direction.
        Returned global beam emerges from the exit surface of the last lens,
        returned local beams correspond to the entrance surface of the first
        lens and the exit surface of the last lens.

        .. note::
            ``needLocal`` is script-only and unavailable in the GUI.
            ``returnLocalAbsorbed`` is deprecated and unavailable in the GUI.

        *needLocal*: bool
            Script-only option. If False, avoids separate local-beam
            copies when only the global output is needed. The return
            tuple keeps the same length, but its local outputs must
            not be used as local-coordinate beams. xrtQook does not
            expose this option and ignores its value when importing
            layouts, using the default True.

        *returnLocalAbsorbed*: None, 0 or 1
            --DEPRECATED--


        .. Returned values: beamGlobal, beamLocal1, beamLocal2
        """
        tmpFlowSource = self.bl.flowSource
        self.bl.flowSource = 'multiple_refract'

        # kwArgsIn = {'needLocal': needLocal,
        #             'returnLocalAbsorbed': returnLocalAbsorbed}
        # if self.bl is not None:
        #     if raycing.is_valid_uuid(beam):
        #         kwArgsIn['beam'] = beam
        #         beam = self.bl.beamsDictU[beam]['beamGlobal']
        #     else:
        #         kwArgsIn['beam'] = beam.parentId
        #     self.bl.auto_align(self, beam)
        if self.nCRL == 1:
            self.centerShift = np.zeros(3)

            lglobal, llocal1, llocal2 = self.double_refract(
                beam=beam, needLocal=needLocal,
                returnLocalAbsorbed=returnLocalAbsorbed)
            # self.bl.flowSource = tmpFlowSource
        else:
            # tmpFlowSource = self.bl.flowSource
            # self.bl.flowSource = 'multiple_refract'
            tempCenter = [c for c in self.center]
            beamIn = beam
            firstFootprint = None
            lastFootprint = None
            zmax = 5 if self.zmax is None else self.zmax
            if isinstance(self, (DoubleParaboloidLens,
                                 DoubleParabolicCylinderLens)):
                step = 2.*zmax + self.t
            else:
                step = zmax + self.t
            toward = [0, -step, 0]
            for ilens in range(self.nCRL):
                lglobal, tlocal1, tlocal2 = self.double_refract(
                    beam=beamIn, needLocal=needLocal)
                if len(self.footprint) >= 2:
                    if firstFootprint is None:
                        firstFootprint = self.footprint[0].copy()
                    lastFootprint = self.footprint[-1].copy()
                if self.zmax is not None:
                    toward = raycing.rotate_point(
                        [0, 0, 1], self.rotationSequence, self.pitch,
                        self.roll+self.positionRoll, self.yaw)
                    self.center[0] -= step * toward[0]
                    self.center[1] -= step * toward[1]
                    self.center[2] -= step * toward[2]
                beamIn = lglobal
                if ilens == 0:
                    llocal1 = tlocal1
            llocal2 = tlocal2
            if needLocal:
                llocal2.z += (self.nCRL - 1) * step
            self.footprint = [firstFootprint, lastFootprint] if all(
                footprint is not None for footprint in
                (firstFootprint, lastFootprint)) else []
            self.centerShift = step * np.array(toward)
            self.center = tempCenter

#            if returnLocalAbsorbed is not None:
#                if returnLocalAbsorbed == 0:
#                    absorbedLb = rs.Beam(copyFrom=llocal2)
#                    absorbedLb.absorb_intensity(beam)
#                    llocal2 = absorbedLb
#                elif returnLocalAbsorbed == 1:
#                    absorbedLb = rs.Beam(copyFrom=llocal1)
#                    absorbedLb.absorb_intensity(beam)
#                    llocal1 = absorbedLb
#                elif returnLocalAbsorbed == 2:
#                    absorbedLb = rs.Beam(copyFrom=llocal2)
#                    absorbedLb.absorb_intensity(llocal1)
#                    llocal2 = absorbedLb

            raycing.append_to_flow(self.multiple_refract,
                                   [lglobal, llocal1, llocal2],
                                   inspect.currentframe())

        self.bl.flowSource = tmpFlowSource

#        self.bl.flowU[self.uuid] = {'method': self.multiple_refract,
#                                    'kwArgsIn': kwArgsIn}
#        self.bl.beamsDictU[self.uuid] = {'beamGlobal': lglobal,
#                                         'beamLocal1': llocal1,
#                                         'beamLocal2': llocal2}

#        lglobal.parentId = self.uuid
#        llocal1.parentId = self.uuid
#        llocal2.parentId = self.uuid
        return lglobal, llocal1, llocal2

    multiple_refract.hiddenParams = {'needLocal', 'returnLocalAbsorbed'}


class ParabolicCylinderFlatLens(ParaboloidFlatLens):
    u"""Refractive lens or a stack of lenses (CRL) with one side
    as parabolic cylinder and the other one flat. The lenslets focalize in one
    direction and they are flat in their local *x* direction and curved in the
    local *y* direction."""

    cl_plist = ("zmax", "focus")
    cl_local_z = """
    float local_z1(float8 cl_plist, float x, float y)
    {
        float res;
        res = 0.25 * (x * x + y * y) / cl_plist.s1;
        if  (res > cl_plist.s0) res = cl_plist.s0;
        return res;
    }

    float local_z2(float8 cl_plist, float x, float y)
    {
      return 0;
    }

    float local_z(float8 cl_plist, int i, float x, float y)
    {
        float res=0;
        if (i == 1)
            res = local_z1(cl_plist, 0, y);
        if (i == 2)
            res = local_z2(cl_plist, 0, y);
        return res;
    }"""
    cl_local_n = """
    float3 local_n1(float8 cl_plist, float x, float y)
    {
        float3 res;
        res.s0 = -x / (2*cl_plist.s1);
        res.s1 = -y / (2*cl_plist.s1);
        float z = (x*x + y*y) / (4*cl_plist.s1);
        if (z > cl_plist.s0)
        {
            res.s0 = 0;
            res.s1 = 0;
        }
        res.s2 = 1.;
        return normalize(res);
    }

    float3 local_n2(float8 cl_plist, float x, float y)
    {
      return (float3)(0.,0.,1.);
    }

    float3 local_n(float8 cl_plist, int i, float x, float y)
    {
        float3 res;
        if (i == 1)
            res = local_n1(cl_plist, 0, y);
        if (i == 2)
            res = local_n2(cl_plist, 0, y);
        return res;
    }"""

    def local_z1(self, x, y):
        return super().local_z1(0, y)

    def local_n1(self, x, y):
        return super().local_n1(0, y)


class DoubleParaboloidLens(ParaboloidFlatLens):
    """Refractive lens or a stack of lenses (CRL) with two equal paraboloids
    from both sides."""

    cl_local_z = """
    float local_z(float8 cl_plist, int i, float x, float y)
    {
        float res;
        res = 0.25 * (x * x + y * y) / cl_plist.s1;
        if (res > cl_plist.s0) res = cl_plist.s0;
        return res;
    }"""
    cl_local_n = """
    float3 local_n(float8 cl_plist, int i, float x, float y)
    {
        float3 res;
        res.s0 = -x / (2*cl_plist.s1);
        res.s1 = -y / (2*cl_plist.s1);
        float z = (x*x + y*y) / (4*cl_plist.s1);
        if (z > cl_plist.s0)
        {
            res.s0 = 0;
            res.s1 = 0;
        }
        res.s2 = 1.;
        return normalize(res);
    }"""

    def local_z2(self, x, y):
        return self.local_z1(x, y)

    def local_n2(self, x, y):
        return self.local_n1(x, y)


class DoubleParabolicCylinderLens(ParabolicCylinderFlatLens):
    """Refractive lens or a stack of lenses (CRL) with two equal
    parabolic cylinders from both sides."""

    def local_z2(self, x, y):
        return self.local_z1(x, y)

    def local_n2(self, x, y):
        return self.local_n1(x, y)


# class ConvConcParaboloidLens(ParaboloidFlatLens):
#    def local_z2(self, x, y):
#        return -self.local_z1(x, y)
#
#    def local_n2(self, x, y):
#        n1 = self.local_n1(x, y)
#        return -n1[0], -n1[1], n1[2]

# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 13:21:08 2026

"""

import os
import copy
import queue
from ctypes import c_void_p
import numpy as np
from functools import partial
from multiprocessing import Process, Queue
from collections import OrderedDict, deque
from matplotlib.colors import hsv_to_rgb

from .._constants import (_DEBUG_, msg_start, msg_stop, msg_exit, MAXRAYS,
                          DEFAULT_SCENE_SETTINGS)
from .._utils import (generate_hsv_texture, create_qt_buffer, update_qt_buffer,
                      is_source, is_geometric_source, is_oe, is_plate,
                      is_aperture, is_screen,
                      is_dcm, snsc)
from ..ogl import CoordinateBox, Beam3D, OEMesh3D
from ..ogl.stage_meshes import stage_plates
from ..ogl.shadows import AssemblyShadows

from ...commons import qt
from ...commons import gl

from ....backends import raycing
from ....backends.raycing import (propagationProcess, renderOnlyArgSet,
                                  orientationArgSet, shapeArgSet)
from ....backends.raycing._flow_utils import limited_source_rays
from ....backends.raycing.stages import MOUNT_FIELDS, Stage, update_stage
from ....backends.raycing.epics import EpicsDevice, update_epics_readback
from ....backends.raycing import apertures as rapts
from ....backends.raycing import sources as rsources
from ....backends.raycing import screens as rscreens

__author__ = "Roman Chernikov, Konstantin Klementiev"
__date__ = "27 Jan 2026"


def _grid_cells(oe):
    if hasattr(oe, 'get_render_cells'):
        return oe.get_render_cells()
    ncols = 2*int(getattr(oe, 'nx', 0)) + 1
    nrows = 2*int(getattr(oe, 'nz', 0)) + 1
    dx, dz = getattr(oe, 'dx', 0), getattr(oe, 'dz', 0)
    px, pz = getattr(oe, 'px', 0), getattr(oe, 'pz', 0)
    xCenters = np.linspace(-1, 1, ncols) * px * int(getattr(oe, 'nx', 0))
    zCenters = np.linspace(-1, 1, nrows) * pz * int(getattr(oe, 'nz', 0))
    return [(xc - 0.5*dx, xc + 0.5*dx, zc - 0.5*dz, zc + 0.5*dz)
            for xc in xCenters for zc in zCenters]


def _grid_intervals(oe):
    cells = _grid_cells(oe)
    xIntervals = sorted({(cell[0], cell[1]) for cell in cells})
    zIntervals = sorted({(cell[2], cell[3]) for cell in cells})
    return xIntervals, zIntervals


def _grid_aperture_surfaces(oe):
    xIntervals, zIntervals = _grid_intervals(oe)
    surfaces = ['gridFrame:left', 'gridFrame:right',
                'gridFrame:bottom', 'gridFrame:top']
    for ix in range(len(xIntervals)-1):
        if xIntervals[ix+1][0] > xIntervals[ix][1]:
            surfaces.append(f'gridVBar:{ix}')
    for iz in range(len(zIntervals)-1):
        if zIntervals[iz+1][0] > zIntervals[iz][1]:
            surfaces.extend(
                f'gridHBar:{ix}:{iz}' for ix in range(len(xIntervals)))
    return surfaces


def _grid_beam_stop_surfaces(oe):
    return [f'gridCell:{i}' for i in range(len(_grid_cells(oe)))]


def _aperture_surfaces(oe):
    if isinstance(oe, rapts.GridBeamStop):
        return _grid_beam_stop_surfaces(oe)
    if isinstance(oe, rapts.GridAperture):
        return _grid_aperture_surfaces(oe)
    if isinstance(oe, rapts.DoubleBeamStop):
        return ['bottomSlit', 'topSlit']
    if isinstance(oe, rapts.RectangularBeamStop):
        return [0]
    if isinstance(oe, rapts.DoubleSlit):
        return list(oe.blades) + ['shade']
    return oe.blades


def _clear_surface_mesh(mesh3D):
    for nsIndex in list(mesh3D.vao_c):
        mesh3D.delete_contour(nsIndex)
    mesh3D.contourLengths.clear()
    mesh3D.contourVertices.clear()
    surfaceKeys = set(mesh3D.vao)
    for meshStoreName in ('ibo', 'vbo_vertices', 'vbo_normals',
                          'vbo_positions', 'vbo_colors'):
        surfaceKeys.update(getattr(mesh3D, meshStoreName))

    for nsIndex in surfaceKeys:
        vao = mesh3D.vao.get(nsIndex)
        if vao is not None:
            vao.destroy()
            gl.glGetError()
        for meshStoreName in ('ibo', 'vbo_vertices', 'vbo_normals',
                              'vbo_positions', 'vbo_colors'):
            buffer = getattr(mesh3D, meshStoreName).get(nsIndex)
            if buffer is not None:
                buffer.destroy()
                gl.glGetError()

    for meshStoreName in ('vao', 'ibo', 'vbo_vertices', 'vbo_normals',
                          'vbo_positions', 'vbo_colors'):
        getattr(mesh3D, meshStoreName).clear()
    mesh3D.arrLengths.clear()
    mesh3D.surfaceBounds.clear()


class xrtGlWidget(qt.QOpenGLWidget):
    rotationUpdated = qt.Signal(np.ndarray)
    scaleUpdated = qt.Signal(np.ndarray)
    offsetsUpdated = qt.Signal()
    beamUpdated = qt.Signal(tuple)
    colorsUpdated = qt.Signal()
    oePropsUpdated = qt.Signal(tuple)
    updateQookTree = qt.Signal(tuple)
    histogramUpdated = qt.Signal(tuple)
    openElViewer = qt.Signal(str)
    propagationComplete = qt.Signal(dict)
    accumulationStopped = qt.Signal()

    def __init__(self,
                 parent=None,
                 arrayOfRays=None,
                 modelRoot=None,
                 oesList=None,
                 b2els=None,
                 signal=None,
                 beamLayout=None,
                 epicsPrefix=None,
                 epicsMap={}):
        super().__init__(parent=parent)
        self.parent = parent
        self.hsvTex = generate_hsv_texture(512, s=1.0, v=1.0)
        self.QookSignal = signal

        self.beamline = raycing.BeamLine()
        self.loopRunning = False
        self.autoUpdate = True
        self.input_queue = Queue()
        self.output_queue = Queue()
        self.propagationPending = False

        self.needMeshUpdate = deque()
        self.needBeamUpdate = deque()
        self.deletionQueue = deque()

        for pName, pValue in DEFAULT_SCENE_SETTINGS.items():
            if pName in ['scaleVec', 'rotations', 'tmpOffset', 'tVec',
                         'coordOffset']:
                pValue = np.array(pValue)
            elif pName == 'rayFlag':
                pValue = set(pValue)
            setattr(self, pName, pValue)

        self.cameraTarget = qt.QVector3D(0., 0., 0.)

        self.showOeLabels = False
        self.enableBlending = True
        self.newColorAxis = True
        self.showVirtualScreen = False
        self.virtBeam = None
        self.virtDotsArray = None
        self.virtDotsColor = None
        self.vScreenForColors = False
        self.globalColorIndex = None
        self.isVirtScreenNormal = False
        self.vScreenManualSize = False
        self.vScreenSize = 0.5
        self.setMinimumSize(240, 400)

        self.setMouseTracking(True)
        self.surfCPOrder = 4
        self.oesToPlot = []
        self.labelsToPlot = []

        self.meshDict = OrderedDict()
        self.stagePlateMesh = None
        self.shadows = AssemblyShadows()
        self.beamBufferDict = OrderedDict()

        self.arrayOfRays = arrayOfRays
        self.segmentModel = modelRoot
        self.oesList = oesList
        self.beamsToElements = b2els

        if arrayOfRays is not None:
            self.renderingMode = 'static'
            self.epicsPrefix = None
            self.epicsMap = {}
            self.beamline.flow = arrayOfRays[0]
            for eluuid, elline in arrayOfRays[2].items():
                self.beamline.oesDict[elline[0].uuid] = elline
                for flowLine in arrayOfRays[0]:
                    beamDict = self.beamline.beamsDictU[eluuid] if \
                        eluuid in self.beamline.beamsDictU else {}
                    if flowLine[0] == eluuid:
                        if flowLine[0] != flowLine[2]:
                            if 'beamGlobal' not in beamDict:
                                beamDict['beamGlobal'] =\
                                    arrayOfRays[1][flowLine[1]]
                            if is_dcm(elline[0]):
                                if 'beamLocal2' not in beamDict:
                                    beamDict['beamLocal2'] =\
                                        arrayOfRays[1][flowLine[1]]
                            else:
                                if 'beamLocal' not in beamDict:
                                    beamDict['beamLocal'] =\
                                        arrayOfRays[1][flowLine[1]]
                        else:
                            if 'beamLocal1' not in beamDict:
                                beamDict['beamLocal1'] =\
                                    arrayOfRays[1][flowLine[1]]
                    elif flowLine[2] == eluuid:
                        if is_screen(elline[0]) or is_aperture(elline[0]):
                            beamDict['beamLocal'] = arrayOfRays[1][flowLine[3]]
                    self.beamline.beamsDictU[eluuid] = beamDict
        elif beamLayout is not None:
            self.renderingMode = 'dynamic'
            self.epicsPrefix = epicsPrefix
            self.epicsMap = epicsMap

            self.beamline.deserialize(beamLayout)
            self.beamline.flowSource = 'Qook'

            self.calc_process = Process(
                    target=propagationProcess,
                    args=(self.input_queue, self.output_queue,
                          epicsPrefix is not None),
                     kwargs={'output_policy': {
                         'epics_readbacks': epicsPrefix is not None}})
            self.calc_process.start()

            msg_init_bl = {
                    "command": "create",
                    "object_type": "beamline",
                    "kwargs": beamLayout
                    }
            self.input_queue.put(msg_init_bl)

            self._progressTimerSlot = partial(self.check_progress,
                                              self.output_queue)
            self.timer = qt.QTimer(self)
            self.timer.timeout.connect(self._progressTimerSlot)
            self.timer.start(10)  # Adjust the interval as needed

            with limited_source_rays(self.beamline,
                                     self.beamline.serializationRays):
                for oeid, meth in self.beamline.flowU.items():
                    oe = self.beamline.oesDict[oeid][0]
                    for func, fkwargs in meth.items():
                        getattr(oe, func)(**fkwargs)

        self.virtScreen = {'uuid': rscreens.Screen(
                            bl=self.beamline,
                            limPhysX=[-10, 10],
                            limPhysY=[-10, 10],
                            name="VirtualScreen").uuid,
                           'beamStart': None,
                           'beamEnd': None,
                           'beamPlane': None,
                           'offsetOn': False,
                           'offset': np.zeros(3),
                           'center': np.zeros(3)}

        self.oeContour = dict()
        self.slitEdges = dict()

        self.contourWidth = 2
        self.arrowSize = [0.4, 0.05, 0.025, 13]  # length, tip length, tip R
        self.labelLines = None
        self.labelLineVertexCount = 0

        self.prevMPos = [0, 0]
        self.prevWC = np.float32([0, 0, 0])
        self.coordinateGridLineWidth = 1
        self.cBoxLineWidth = 1
#        self.useScalableFont = False
        self.scalableFontType = "Sans-serif"
        self.scalableFontWidth = 1
        self.useFontAA = False

        self.cameraPos = qt.QVector3D(self.cameraDistance, 0, 0)
        self.upVec = qt.QVector3D(0., 0., 1.)

        self.mView = qt.QMatrix4x4()
        self.mView.lookAt(self.cameraPos,
                          self.cameraTarget,
                          self.upVec)

        self.orthoScale = 2.0 * self.cameraDistance * np.tan(
            np.radians(self.cameraAngle*0.5))

        self.mProj = qt.QMatrix4x4()
        self.mProj.setToIdentity()
        if self.perspectiveEnabled:
            self.mProj.perspective(self.cameraAngle, self.aspect, 0.01, 1000)
        else:
            halfHeight = self.orthoScale * 0.5
            halfWidth = halfHeight * self.aspect
            self.mProj.ortho(-halfWidth, halfWidth, -halfHeight, halfHeight,
                             0.01, 1000)

        self.mModScale = qt.QMatrix4x4()
        self.mModTrans = qt.QMatrix4x4()
        self.mModScale.scale(*(self.scaleVec/self.maxLen))
        self.mModTrans.translate(*(self.tVec-self.coordOffset))
        self.mMod = self.mModScale*self.mModTrans

        self.mModAx = qt.QMatrix4x4()
        self.mModAx.setToIdentity()

        self.fixProj = qt.QMatrix4x4()
        self.fixProj.perspective(self.cameraAngle*1.5, 1, 0.001, 1000)

        pModelT = np.identity(4)
        self.visibleAxes = np.argmax(np.abs(pModelT), axis=1)
#        self.signs = np.ones_like(pModelT)

        self.showHelp = False
        self.beamVAO = dict()
        self.uuidDict = dict()
        self.selectableOEs = {}
        self.selectedOE = 0
        self.isColorAxReady = False
        self.makeCurrent()
        if self.epicsPrefix is not None and self.renderingMode == 'dynamic':
            try:
                os.environ["EPICS_CAS_INTF_ADDR_LIST"] = "127.0.0.1"
                os.environ["EPICS_CAS_BEACON_ADDR_LIST"] = "127.0.0.1"
                os.environ["EPICS_CAS_AUTO_BEACON_ADDR_LIST"] = "NO"
                os.environ["EPICS_CA_ADDR_LIST"] = "127.0.0.1"
                os.environ["EPICS_CA_AUTO_ADDR_LIST"] = "NO"
                self.epicsInterface = EpicsDevice(
                        bl=self.beamline,
                        epicsPrefix=epicsPrefix,
                        epicsMap=epicsMap,
                        callback=self.update_beamline_async)
#                self.build_epics_device(epicsPrefix, softioc, builder,
#                                        asyncio_dispatcher)
            except ImportError:
                print("pythonSoftIOC not installed")
                self.epicsPrefix = None

        self.colorsUpdated.connect(self.getColorLimits)
        self.oePropsUpdated.connect(self.update_oe_transform)

    @property
    def colorAxis(self):
        return self._colorAxis

    @colorAxis.setter
    def colorAxis(self, colorAxis):
        funcStr = 'get_{}'.format(colorAxis)
        if hasattr(raycing, funcStr):
            self._colorAxis = colorAxis
            self.getColor = getattr(raycing, funcStr)

    @property
    def globalColors(self):
        return self._globalColors

    @globalColors.setter
    def globalColors(self, globalColors):
        self._globalColors = globalColors
        self.newColorAxis = True
        self.change_beam_colorax()
        if globalColors and self.parent is not None and hasattr(
                self.parent, 'colorControls'):
            self.parent._syncColorLimitControls()

    @property
    def renderPlateSides(self):
        return self._renderPlateSides

    @renderPlateSides.setter
    def renderPlateSides(self, renderPlateSides):
        self._renderPlateSides = bool(renderPlateSides)
        self.queue_mesh_update(predicate=is_plate)

    @property
    def oeThickness(self):
        return self._oeThickness

    @oeThickness.setter
    def oeThickness(self, oeThickness):
        self._oeThickness = oeThickness
        self.queue_mesh_update()

    @property
    def oeThicknessForce(self):
        return self._oeThicknessForce

    @oeThicknessForce.setter
    def oeThicknessForce(self, oeThicknessForce):
        self._oeThicknessForce = oeThicknessForce
        self.queue_mesh_update()

    @property
    def slitThicknessFraction(self):
        return self._slitThicknessFraction

    @slitThicknessFraction.setter
    def slitThicknessFraction(self, slitThicknessFraction):
        self._slitThicknessFraction = slitThicknessFraction
        self.queue_mesh_update(predicate=is_aperture)

    @property
    def apertureBladeWidth(self):
        return self._apertureBladeWidth

    @apertureBladeWidth.setter
    def apertureBladeWidth(self, apertureBladeWidth):
        self._apertureBladeWidth = apertureBladeWidth
        self.queue_mesh_update(predicate=is_aperture)

    @property
    def apertureDefaultSpan(self):
        return self._apertureDefaultSpan

    @apertureDefaultSpan.setter
    def apertureDefaultSpan(self, apertureDefaultSpan):
        self._apertureDefaultSpan = apertureDefaultSpan
        self.queue_mesh_update(predicate=is_aperture)

    @property
    def apertureThickness(self):
        return self._apertureThickness

    @apertureThickness.setter
    def apertureThickness(self, apertureThickness):
        self._apertureThickness = apertureThickness
        self.queue_mesh_update(predicate=is_aperture)

    @property
    def magnetShape(self):
        return self._magnetShape

    @magnetShape.setter
    def magnetShape(self, magnetShape):
        magnetShape = {} if magnetShape is None else magnetShape
        self._magnetShape = copy.deepcopy(magnetShape)
        self.queue_mesh_update(predicate=is_source)

    @property
    def autoSizeOe(self):
        return self._autoSizeOe

    @autoSizeOe.setter
    def autoSizeOe(self, autoSizeOe):
        self._autoSizeOe = autoSizeOe
        self.needMeshUpdate.extend(
            list(self.beamline.oesDict.keys()))

    def queue_mesh_update(self, oeuuid=None, predicate=None):
        if raycing.is_valid_uuid(oeuuid):
            self.needMeshUpdate.append(oeuuid)
        else:
            predicate = is_oe if predicate is None else predicate
            for oeid, oeLine in self.beamline.oesDict.items():
                if predicate(oeLine[0]) and\
                        oeid not in self.needMeshUpdate:
                    self.needMeshUpdate.append(oeid)

    def _refresh_mount_dependents(self, affected, *, notify_qook=True):
        if not affected:
            return
        self.beamline.sort_flow()
        if self.parent is not None:
            self.parent.updateTargets()
        for child_id, child in affected:
            if child_id in self.beamline.oesDict:
                self.queue_mesh_update(child_id)
            self.oePropsUpdated.emit((child_id, None, None))
            if notify_qook:
                self.updateQookTree.emit((child_id, {'mount': child.mount}))
        self.glDraw()

    def is_mat_in_oe(self, oe, matuuid):
        def mat_found(material):
            if material is None:
                return False
            if isinstance(material, dict):  # mostly type protection
                return any(mat_found(mat) for mat in material.values())
            if raycing.is_sequence(material):  # multiple surfaces
                return any(mat_found(mat) for mat in material)

            materialId = raycing.normalize_ref(
                material, self.beamline, 'material', target='uuid')
            return materialId == matuuid

        for attrName in ('material', 'material2'):  # for DCMs
            if mat_found(getattr(oe, attrName, None)):
                return True
        return False

    @property
    def invertColors(self):
        return self._invertColors

    @invertColors.setter
    def invertColors(self, invertColors):
        self._invertColors = invertColors
        self.set_scene_colors()

    async def update_beamline_async(self, oeid, argName, argValue):
        """Update from EPICS interface """
        self.update_beamline(oeid, {argName: argValue}, sender="epics")

    def request_propagation_once(self, accumulating=False, auto_align=None):
        if self.propagationPending:
            return
        process = getattr(self, 'calc_process', None)
        if process is None or not process.is_alive() or (
                accumulating and getattr(self.parent, 'scanRunning', False)):
            self.accumulationStopped.emit()
            return
        self.propagationPending = True
        if not self.loopRunning:
            self.input_queue.put(dict(msg_start, run=False))
            self.loopRunning = True
        if self.epicsPrefix is not None:
            self.epicsInterface.pv_records['AcquireStatus'].set(1)
        if hasattr(self, 'input_queue'):
            message = {
                "command": "run_once",
                "object_type": "beamline",
                "mode": "accumulate" if accumulating else "update",
            }
            if auto_align is not None:
                message.update(mode="scan", auto_align=bool(auto_align))
            self.input_queue.put(message)

    def set_auto_update(self, value, clear_beams=False):
        self.autoUpdate = bool(value)
        if clear_beams and self.autoUpdate:
            self.clear_beams()
        if hasattr(self, 'input_queue'):
            kwargs = {"value": int(self.autoUpdate)}
            if clear_beams and self.autoUpdate:
                kwargs["clear_beams"] = 1
            self.input_queue.put({
                        "command": "auto_update",
                        "object_type": "beamline",
                        "kwargs": kwargs
                        })

    def update_epics_record(self, oeid, kwargs, *, process=True):
        """Update EPICS record if the value was changed from Qook or Explorer
        """
        if self.epicsPrefix is not None:
            elementBase = self.epicsInterface.pv_map.get(oeid)
            if elementBase is not None:
                for key, val in kwargs.items():
                    if key == 'center':
                        for argVal, field in zip(val, ['x', 'y', 'z']):
                            record = elementBase.get(f'center.{field}')
                            if record is not None:
                                record.set(argVal, process=process)
                    elif key in ['limPhysX', 'limPhysY', 'limPhysX2',
                                 'limPhysY2']:
                        for argVal, field in zip(val, ['lmin', 'lmax']):
                            record = elementBase.get(f'{key}.{field}')
                            if record is not None:
                                record.set(argVal, process=process)
#                    elif key == 'opening':
#                        oeObj = self.beamline.oesDict[oeid][0]
#                        for argVal, field in zip(val, oeObj.kind):
#                            record = elementBase.get(f'opening.{field}')
#                            if record is not None:
#                                record.set(argVal, process=process)
                    elif key == 'blades':
                        for field, argVal in val.items():
                            record = elementBase.get(f'blades.{field}')
                            if record is not None:
                                record.set(argVal, process=process)
                    else:
                        record = elementBase.get(key)
                        if record is not None:
                            record.set(val, process=process)

    def update_beamline(self, oeid, kwargs, sender="gui"):  # one OE at a time
        materialRenameOnly = (oeid in self.beamline.materialsDict and
                              kwargs.keys() == {'name'})
        if (oeid is not None or '_object' in kwargs) and not materialRenameOnly:
            self.accumulationStopped.emit()
        stage = self.beamline.stagesDict.get(oeid)
        if stage is not None:
            command = 'create' if '_object' in kwargs else 'modify'
            update_pose = command == 'modify' and bool(
                kwargs.keys() - renderOnlyArgSet)
            if command == 'modify' and sender != 'Qook':
                update_stage(stage, kwargs)
            if update_pose:
                affected = [(oeid, stage)]
                affected.extend(self.beamline.iter_stage_dependents(
                    stage, include_stages=True))
                self._refresh_mount_dependents(
                    affected, notify_qook=sender != 'Qook')
            if self.parent is not None and (
                    command == 'create' or
                    kwargs.keys() & {'name', *MOUNT_FIELDS}):
                self.parent.updateStagesModel()
            if not update_pose:
                self.glDraw()
            if hasattr(self, 'input_queue'):
                self.input_queue.put({
                    'command': command, 'object_type': 'stage',
                    'uuid': oeid, 'kwargs': kwargs.copy(),
                    'sync_demand': sender != 'epics' and 'position' in kwargs})
            if command == 'modify' and sender != 'epics':
                updates = {key: val for key, val in kwargs.items()
                           if key != 'position'}
                self.update_epics_record(oeid, updates, process=False)
            return

        if '_object' in kwargs:  # only Qook can create new elements for now
            # new element
            if 'material' in kwargs['_object']:
                self.beamline.init_material_from_json(oeid, kwargs)
                message = {"command": "create",
                           "object_type": "mat",
                           "uuid": oeid,
                           "kwargs": kwargs.copy()
                           }
                if hasattr(self, 'input_queue'):
                    self.input_queue.put(message)
            elif 'figure' in kwargs['_object']:
                self.beamline.init_fe_from_json(oeid, kwargs)
                message = {"command": "create",
                           "object_type": "fe",
                           "uuid": oeid,
                           "kwargs": kwargs.copy()
                           }
                if hasattr(self, 'input_queue'):
                    self.input_queue.put(message)
            elif 'properties' in kwargs:
                if sender != 'Qook':  # Already called in Qook.update_beamline
                    self.beamline.init_oe_from_json(kwargs)
                if oeid not in self.needMeshUpdate:
                    self.needMeshUpdate.append(oeid)
                self.glDraw()
                if self.parent is not None:
                    self.parent.addElementToModel(oeid)
                try:
                    self.getMinMax()
                except:
                    pass

                self.maxLen = np.max(np.abs(
                        self.minmax[0, :] - self.minmax[1, :]))
                self.parent.updateMaxLenFromGL(self.maxLen)  # TODO: replace with signal

                message = {"command": "create",
                           "object_type": "oe",
                           "uuid": oeid,
                           "kwargs": kwargs.copy()
                           }

                if hasattr(self, 'input_queue'):
                    self.input_queue.put(message)

            elif 'parameters' in kwargs:  # update flow
                methStr = kwargs['_object'].split('.')[-1]
                if sender != 'Qook':  # Already called in Qook.update_beamline
                    self.beamline.update_flow_from_json(
                            oeid, {methStr: kwargs})
                    self.beamline.sort_flow()
                if self.parent is not None:
                    self.parent.updateTargets()
                message = {"command": "flow",
                           "uuid": oeid,
                           "kwargs": {methStr: kwargs.copy()}
                           }
                if hasattr(self, 'input_queue'):
                    self.input_queue.put(message)
                self.oePropsUpdated.emit((oeid, None, None))

            return

        changedArgs = []
        updatedArgs = OrderedDict()
        updObj = None
        for argName, argValue in list(kwargs.items()):
            if isinstance(argValue, str):
                try:
                    argValue = raycing.parametrize(argValue)
                except Exception as e:
                    if _DEBUG_:
                        raise
                    print("Property parsing failed:", argName, argValue, e)
                    return
                kwargs[argName] = argValue

            if oeid is None:
                if argName == 'Acquire' and str(argValue) == '1':
                    self.request_propagation_once()
                elif argName == 'AutoUpdate':
                    self.set_auto_update(argValue)
                return

            if oeid in self.beamline.oesDict:
                obj_type = "oe"
                elLine = self.beamline.oesDict.get(oeid)
                updObj = elLine[0]
            elif oeid in self.beamline.materialsDict:
                obj_type = "mat"
                updObj = self.beamline.materialsDict.get(oeid)
            elif oeid in self.beamline.fesDict:
                obj_type = "fe"
                updObj = self.beamline.fesDict.get(oeid)
            else:
                obj_type = None

            if obj_type is None:
                return

            argComps = argName.split('.')
            arg0 = argComps[0]
            if len(argComps) > 1 and arg0 == 'blades':
                field = argComps[-1]
                bladesValue = dict(getattr(updObj, 'blades', {}) or {})
                bladesValue[field] = argValue
                argValue = bladesValue
            elif len(argComps) > 1:  # compound args: center, limits, opening
                field = argComps[-1]
                if field == 'energy':
                    argValue = raycing.format_energy_input(argValue)
                else:
                    argIn = getattr(updObj, f'_{arg0}', None)
                    arrayValue = getattr(updObj,
                                         arg0) if argIn is None else argIn

                    # avoid writing string to numpy array
                    if isinstance(arrayValue, dict):
                        arrayValue = dict(arrayValue)
                        arrayValue[field] = argValue
                        argValue = arrayValue
                    else:
                        if hasattr(arrayValue, 'tolist'):
                            arrayValue = arrayValue.tolist()
                        elif isinstance(arrayValue, tuple):
                            arrayValue = list(arrayValue)

                        for fList in raycing.compoundArgs.values():
                            if field in fList:
                                idx = fList.index(field)
                                break
                        if arg0.startswith(('limPhys', 'limOpt')) and\
                                raycing.is_sequence(arrayValue[idx]):
                            cs = getattr(updObj, 'curSurface', 0)
                            surfaceValues = list(arrayValue[idx])
                            surfaceValues[cs] = argValue
                            arrayValue[idx] = surfaceValues
                        else:
                            arrayValue[idx] = argValue
                        argValue = arrayValue

            else:
                try:
                    refKind = raycing.ref_kind_for_arg(arg0)
                    if refKind is not None:
                        argValue = raycing.normalize_ref(
                            argValue, self.beamline, refKind, target='uuid')
                        kwargs[arg0] = argValue
                except Exception as e:
                    if _DEBUG_:
                        raise
                    print("Property reference failed:", argName, argValue, e)
                    return

            # updating local beamline tree here
            try:
                setattr(updObj, arg0, argValue)
            except Exception as e:
                if _DEBUG_:
                    raise
                print("Property assignment failed:", argName, argValue, e)
                return
            if arg0 not in changedArgs:
                changedArgs.append(arg0)
            initAttr = f'_{arg0}Init'
            if isinstance(argValue, (str, list, tuple)) and\
                    hasattr(updObj, initAttr):
                updatedArgs[arg0] = copy.deepcopy(
                    getattr(updObj, initAttr))
            elif sender == 'OEE' and argName == arg0 and\
                    isinstance(argValue, str):
                updatedArgs[arg0] = argValue
            else:
                updatedArgs[arg0] = getattr(updObj, arg0)
            if obj_type == "mat" and arg0 == "name":
                for matName, matId in list(
                        self.beamline.matnamesToUUIDs.items()):
                    if matId == oeid:
                        del self.beamline.matnamesToUUIDs[matName]
                self.beamline.matnamesToUUIDs[str(updObj.name)] = oeid
            elif obj_type == "mat" and arg0 in {'t', 'kind'}:
                self.queue_mesh_update(
                    predicate=lambda oe: self.is_mat_in_oe(oe, oeid))
                self.glDraw()
            elif obj_type == "oe" and arg0 == "name":
                for oeName, elId in list(self.beamline.oenamesToUUIDs.items()):
                    if elId == oeid:
                        del self.beamline.oenamesToUUIDs[oeName]
                self.beamline.oenamesToUUIDs[str(updObj.name)] = oeid
            elif obj_type == "fe" and arg0 == "name":
                for feName, feId in list(self.beamline.fenamesToUUIDs.items()):
                    if feId == oeid:
                        del self.beamline.fenamesToUUIDs[feName]
                self.beamline.fenamesToUUIDs[str(updObj.name)] = oeid

            if obj_type == "oe":
                meshUpdateQueued = False
                renderUpdateQueued = False
                if arg0.lower().startswith('center') or arg0 in (
                        'mount', 'mountOffset'):
                    flowOrder = tuple(self.beamline.flowU)
                    self.beamline.sort_flow()
                    if self.parent is not None and \
                            flowOrder != tuple(self.beamline.flowU):
                        print("Flow updated. Updating targets")
                        self.parent.updateTargets()

                skipUpdate = False
                if arg0 == 'center':
                    centerRaw = getattr(updObj, '_center', updObj.center)
                    skipUpdate = 'auto' in str(centerRaw)
                elif arg0 in ['pitch', 'bragg']:
                    rawValue = getattr(updObj, f'_{arg0}', None)
                    rawValueActual = getattr(updObj, f'_{arg0}Val', None)
                    skipUpdate = (rawValueActual is None and
                                  raycing.is_auto_align_value(rawValue))

                if arg0 in orientationArgSet and not skipUpdate:
                    self.meshDict[oeid].update_transformation_matrix()
                    self.getMinMax()
                    self.maxLen = np.max(np.abs(
                            self.minmax[0, :] - self.minmax[1, :]))
                    self.parent.updateMaxLenFromGL(self.maxLen)
                    renderUpdateQueued = True
                    if arg0 in ['pitch'] and hasattr(updObj, 'reset_pq'):
                        if oeid not in self.needMeshUpdate:
                            self.needMeshUpdate.append(oeid)
                        meshUpdateQueued = True
                elif arg0 in shapeArgSet or arg0 in (
                        'mount', 'mountOffset', 'renderOptions'):
                    if oeid not in self.needMeshUpdate:
                        self.needMeshUpdate.append(oeid)
                    meshUpdateQueued = True
                elif arg0 in {'material', 'material2'}:
                    if oeid not in self.needMeshUpdate:
                        self.needMeshUpdate.append(oeid)
                    meshUpdateQueued = True
                elif is_source(updObj) and (
                        arg0 in rsources.magneticStructureArgSet or
                        arg0 in rsources.sourceLimitsArgSet):
                    if oeid not in self.needMeshUpdate:
                        self.needMeshUpdate.append(oeid)
                    meshUpdateQueued = True
                elif arg0 in {'name'}:
                    if self.parent is not None:
                        self.parent.updateNames()

                if meshUpdateQueued or renderUpdateQueued or\
                        arg0 in renderOnlyArgSet:
                    self.glDraw()

                if arg0 in orientationArgSet or arg0 == 'name':
                    self.oePropsUpdated.emit((oeid, None, None))

                # updating the beamline model in the runner
            if self.epicsPrefix is not None and not materialRenameOnly:
                self.epicsInterface.pv_records['AcquireStatus'].set(1)

        if obj_type == 'mat' and set(changedArgs) - {'name'}:
            affected = dict(self.beamline.iter_crystal_dependents(
                oeid, include_mounted=True))
            self._refresh_mount_dependents(affected.items())

        dependentValues = raycing.get_dependent_arg_values(
            updObj, changedArgs) if updObj is not None else OrderedDict()
        for depField in ['material', 'material2', 'figureError']:
            dependentValues.pop(depField, None)
        if dependentValues:
            updatedArgs.update(dependentValues)
        for argName in updatedArgs:
            argValue = getattr(updObj, argName)
            refKind = raycing.ref_kind_for_arg(argName)
            if refKind is not None:
                argValue = raycing.normalize_ref(
                    argValue, self.beamline, refKind, target='display')
            self.oePropsUpdated.emit((oeid, argName, argValue))

        for diagName in getattr(updObj, 'fitDiagnostics', ()):
            self.oePropsUpdated.emit((oeid, diagName,
                                      getattr(updObj, diagName)))

        if updatedArgs and (sender == 'OEE' or dependentValues):
            if 'fileName' in changedArgs and hasattr(
                    updObj, 'materialsIndex'):
                updatedArgs['materialsIndex'] = updObj.materialsIndex
            self.updateQookTree.emit((oeid, updatedArgs))

        message = {"command": "modify",
                   "object_type": obj_type,
                   "uuid": oeid,
                   "kwargs": kwargs.copy()
                   }

        if hasattr(self, 'input_queue'):
            self.input_queue.put(message)

        if sender == "gui":
            self.update_epics_record(oeid, kwargs)

    def init_shaders(self):
        shaderBeam = qt.QOpenGLShaderProgram()
        shaderBeam.addShaderFromSourceCode(
                qt.QOpenGLShader.Vertex, Beam3D.vertex_source)
        shaderBeam.addShaderFromSourceCode(
                qt.QOpenGLShader.Geometry, Beam3D.geometry_source)
        shaderBeam.addShaderFromSourceCode(
                qt.QOpenGLShader.Fragment, Beam3D.fragment_source)
        gl.glGetError()
        if not shaderBeam.link():
            print("Linking Error", str(shaderBeam.log()))
            print('shaderBeam: Failed to link dummy renderer shader!')
        else:
            pass
#            print('\nshaderBeam: Done!')
        self.shaderBeam = shaderBeam
        gl.glGetError()
        shaderFootprint = qt.QOpenGLShaderProgram()
        shaderFootprint.addShaderFromSourceCode(
                qt.QOpenGLShader.Vertex, Beam3D.vertex_source_point)
        shaderFootprint.addShaderFromSourceCode(
                qt.QOpenGLShader.Fragment, Beam3D.fragment_source_point)
        gl.glGetError()
        if not shaderFootprint.link():
            print("Linking Error", str(shaderFootprint.log()))
            print('shaderFootprint: Failed to link dummy renderer shader!')
        else:
            pass
#            print('\nshaderFootprint: Done!')
        self.shaderFootprint = shaderFootprint
        gl.glGetError()
#        shaderHist = qt.QOpenGLShaderProgram()
#        shaderHist.addShaderFromSourceCode(
#                qt.QOpenGLShader.Compute, Beam3D.compute_source)
#        if not shaderHist.link():
#            print("Linking Error", str(shaderHist.log()))
#            print('shaderHist: Failed to link dummy renderer shader!')
#        self.shaderHist = shaderHist
#        print("shaderHist")

        shaderMesh = qt.QOpenGLShaderProgram()
        shaderMesh.addShaderFromSourceCode(
                qt.QOpenGLShader.Vertex, OEMesh3D.vertex_source)
        shaderMesh.addShaderFromSourceCode(
                qt.QOpenGLShader.Fragment, OEMesh3D.fragment_source)
        gl.glGetError()
        if not shaderMesh.link():
            print("Linking Error", str(shaderMesh.log()))
            print('shaderMesh: Failed to link dummy renderer shader!')
        else:
            pass
#            print('\nshaderMesh: Done!')
        self.shaderMesh = shaderMesh
        gl.glGetError()
        shaderMag = qt.QOpenGLShaderProgram()
        shaderMag.addShaderFromSourceCode(
                qt.QOpenGLShader.Vertex, OEMesh3D.vertex_magnet)
        shaderMag.addShaderFromSourceCode(
                qt.QOpenGLShader.Fragment, OEMesh3D.fragment_magnet)
        gl.glGetError()
        if not shaderMag.link():
            print("Linking Error", str(shaderMag.log()))
            print('shaderMag: Failed to link dummy renderer shader!')
        else:
            pass
#            print('\nshaderMag: Done!')
        self.shaderMag = shaderMag
        gl.glGetError()
        shaderTrajectory = qt.QOpenGLShaderProgram()
        shaderTrajectory.addShaderFromSourceCode(
                qt.QOpenGLShader.Vertex, OEMesh3D.vertex_trajectory)
        shaderTrajectory.addShaderFromSourceCode(
                qt.QOpenGLShader.Fragment, OEMesh3D.fragment_trajectory)
        gl.glGetError()
        if not shaderTrajectory.link():
            print("Linking Error", str(shaderTrajectory.log()))
            print('shaderTrajectory: Failed to link dummy renderer shader!')
        else:
            pass
#            print('\nshaderTrajectory: Done!')
        self.shaderTrajectory = shaderTrajectory
        gl.glGetError()
        shaderGeo = qt.QOpenGLShaderProgram()
        shaderGeo.addShaderFromSourceCode(
                qt.QOpenGLShader.Vertex, OEMesh3D.vertex_contour)
        shaderGeo.addShaderFromSourceCode(
                qt.QOpenGLShader.Fragment, OEMesh3D.fragment_contour)
        gl.glGetError()
        if not shaderGeo.link():
            print("Linking Error", str(shaderGeo.log()))
            print('shaderMag: Failed to link dummy renderer shader!')
        else:
            pass
#            print('\nshaderMag: Done!')
        self.shaderGeo = shaderGeo

        shaderContour = qt.QOpenGLShaderProgram()
        shaderContour.addShaderFromSourceCode(
            qt.QOpenGLShader.Vertex, OEMesh3D.vertex_contour)
        shaderContour.addShaderFromSourceCode(
            qt.QOpenGLShader.Fragment, OEMesh3D.fragment_contour)
        if not shaderContour.link():
            print('shaderContour: Failed to link:', shaderContour.log())
        self.shaderContour = shaderContour
        gl.glGetError()

    def init_coord_grid(self):
        self.cBox = CoordinateBox(self)
        shaderCoord = qt.QOpenGLShaderProgram()
        shaderCoord.addShaderFromSourceCode(
                qt.QOpenGLShader.Vertex, self.cBox.vertex_source)
        shaderCoord.addShaderFromSourceCode(
                qt.QOpenGLShader.Fragment, self.cBox.fragment_source)
        gl.glGetError()
        if not shaderCoord.link():
            print("Linking Error", str(shaderCoord.log()))
            print('Failed to link dummy renderer shader!')
        else:
            pass
#            print('\nshaderCoord: Done!')
        self.cBox.shader = shaderCoord
        gl.glGetError()
        shaderText = qt.QOpenGLShaderProgram()
        shaderText.addShaderFromSourceCode(
                qt.QOpenGLShader.Vertex, self.cBox.text_vertex_code)
        shaderText.addShaderFromSourceCode(
                qt.QOpenGLShader.Fragment, self.cBox.text_fragment_code)
        gl.glGetError()
        if not shaderText.link():
            print("Linking Error", str(shaderText.log()))
            print('Failed to link dummy renderer shader!')
        else:
            pass
#            print('\nshaderText: Done!')
        self.cBox.textShader = shaderText
        gl.glGetError()
        origShader = qt.QOpenGLShaderProgram()
        origShader.addShaderFromSourceCode(
                qt.QOpenGLShader.Vertex, self.cBox.orig_vertex_source)
        origShader.addShaderFromSourceCode(
                qt.QOpenGLShader.Fragment, self.cBox.orig_fragment_source)
        gl.glGetError()
        if not origShader.link():
            print("Linking Error", str(origShader.log()))
            print('Failed to link dummy renderer shader!')
        else:
            pass
#            print('\nshaderArrow: Done!')
        self.cBox.origShader = origShader
        self.cBox.prepare_grid()
        self.cBox.prepare_arrows(*self.arrowSize)  # in model space
        gl.glGetError()

    def generate_beam_texture(self, width):
        hsv_texture_data = generate_hsv_texture(width, s=1.0, v=1.0)

        self.beamTexture = qt.QOpenGLTexture(qt.QOpenGLTexture.Target1D)
        self.beamTexture.create()
        self.beamTexture.setSize(width)  # Width of the texture
        self.beamTexture.setFormat(qt.QOpenGLTexture.RGB8_UNorm)
        self.beamTexture.allocateStorage()

        # Upload data (convert numpy array to raw bytes)
        self.beamTexture.setData(
            qt.QOpenGLTexture.RGB,                 # Pixel format
            qt.QOpenGLTexture.UInt8,               # Pixel type
            hsv_texture_data.tobytes()          # Raw data as bytes
        )

    @staticmethod
    def _scan_ray_mask(state, ray_flags):
        mask = np.zeros(np.shape(state), dtype=bool)
        for flag in ray_flags:
            if flag == 0:
                mask |= state < 0
            elif flag == 4:
                mask |= state > 0
            else:
                mask |= state == flag
        return mask

    @staticmethod
    def do_hist1d(data, intensity, bins=256, limits=None):
        """Calculate the intensity-weighted 1D histogram for a beam field."""
        return np.histogram(data, bins=bins, range=limits, weights=intensity)

    @staticmethod
    def _scan_center_fwhm(data, weights):
        if not len(data) or np.sum(weights) <= 0:
            return None, None
        if np.min(data) == np.max(data):
            return float(data[0]), 0.
        hist, edges = xrtGlWidget.do_hist1d(data, weights)
        maximum = np.max(hist)
        if not np.isfinite(maximum) or maximum <= 0:
            return None, None
        half_maximum = maximum * 0.5
        above = np.flatnonzero(hist >= half_maximum)
        first, last = int(above[0]), int(above[-1])
        centers = (edges[:-1] + edges[1:]) * 0.5
        left = (edges[0] if first == 0 else np.interp(
            half_maximum,
            [hist[first-1], hist[first]],
            [centers[first-1], centers[first]]))
        right = (edges[-1] if last == len(hist)-1 else np.interp(
            half_maximum,
            [hist[last+1], hist[last]],
            [centers[last+1], centers[last]]))
        return float((left + right) * 0.5), float(right - left)

    def scan_target_values(self, targets):
        """Read selected beam statistics after scan propagation completes."""
        values = []
        beamline = self.beamline
        for target in targets:
            source = target['source']
            count = 1 if source in ('intensity', 'flux', 'power') else 2
            beam_tag = beamline.beamNamesDict.get(target['beam'])
            beam = (beamline.beamsDictU.get(beam_tag[0], {}).get(beam_tag[1])
                    if beam_tag is not None else None)
            if beam is None:
                values.extend([None] * count)
                continue
            mask = self._scan_ray_mask(beam.state, target['rayFlag'])
            intensity = np.asarray(beam.Jss + beam.Jpp)
            if source == 'intensity':
                values.append(float(np.sum(intensity[mask])))
            elif source in ('flux', 'power'):
                weighted = (intensity * beam.sourceWeight
                            if hasattr(beam, 'sourceWeight') else intensity)
                if source == 'power':
                    weighted = weighted * beam.E * raycing.SIE0
                values.append(float(np.sum(weighted[mask])))
            else:
                data = np.asarray(getattr(raycing, 'get_' + source)(beam))
                finite = mask & np.isfinite(data) & np.isfinite(intensity)
                values.extend(self._scan_center_fwhm(
                    data[finite], intensity[finite]))
        return values

    def build_histRGB(self, beam, limits=None, isScreen=False,
                      bins=[256, 256]):
        good = (beam.state == 1) | (beam.state == 2)
        if isScreen:
            x, y, z = beam.x[good], beam.z[good], beam.y[good]
        else:
            x, y, z = beam.x[good], beam.y[good], beam.z[good]

        if limits is None:
            limits = np.array([[np.min(x), np.max(x)],
                               [np.min(y), np.max(y)],
                               [np.min(z), np.max(z)]])
            beamLimits = [limits[0, :], limits[1, :]]
        else:
            beamLimits = [limits[:, 1], limits[:, 0]]

        flux = beam.Jss[good] + beam.Jpp[good]

#        cData = self.getColorData(beam, beamTag)[good]
        cData = self.getColor(beam)[good]
#        colorMin =
        cData01 = ((cData - self.colorMin) * 0.85 /
                   (self.colorMax - self.colorMin)).reshape(-1, 1)

        cDataHSV = np.dstack(
            (cData01, np.ones_like(cData01) * 0.85,
             flux.reshape(-1, 1)))
        cDataRGB = (hsv_to_rgb(cDataHSV)).reshape(-1, 3)

        hist2dRGB = np.zeros((bins[0], bins[1], 3), dtype=np.float64)
        hist2d = None
        if len(beam.x[good]) > 0:
            for i in range(3):  # over RGB components
                hist2dRGB[:, :, i], yedges, xedges = np.histogram2d(
                    y, x, bins=bins, range=beamLimits,
                    weights=cDataRGB[:, i])

        hist2dRGB /= np.max(hist2dRGB)
        hist2dRGB = np.uint8(hist2dRGB*255)

        return hist2d, hist2dRGB, limits

    def toggleLoop(self):
        if self.loopRunning:
            self.accumulationStopped.emit()
            self.input_queue.put(msg_stop)
            self.loopRunning = False
        else:
            self.input_queue.put(msg_start)
            self.loopRunning = True

    def check_progress(self, progress_queue):

        while not progress_queue.empty():
            msg = progress_queue.get()
            if 'error' in msg:
                print("Propagation stopped:", msg['error'])
                self.loopRunning = False
                self.propagationPending = False
                self.accumulationStopped.emit()
                if self.QookSignal is not None:
                    self.QookSignal.emit((
                        1., f"Propagation failed: {msg['error']}"))
                if getattr(self.parent, 'scanRunning', False):
                    self.parent.scanWaitingPropagation = False
                    self.parent.scanPaused = True
                continue
            if 'beam' in msg or 'progress' in msg:
                self.propagationPending = True
            if 'beam' in msg:
                for beamKey, beam in msg['beam'].items():
                    beamTag = (msg['sender_id'], beamKey)
                    beamDict = self.beamline.beamsDictU.get(beamTag[0])
                    if beamDict is None:
                        continue
                    beamDict[beamKey] = beam
                    if beam is None:
                        self.delete_beam_footprint(beamTag)
                        self.beamBufferDict.pop(beamTag, None)
                        self.newColorAxis = True
                    else:
                        self.needBeamUpdate.append(beamTag)
                    self.beamUpdated.emit((msg['sender_id'], beamKey))
            elif 'epics_readbacks' in msg and self.epicsPrefix is not None:
                for uuid, attr, value in msg['epics_readbacks']:
                    update_epics_readback(self.epicsInterface, uuid, attr, value)
                if msg.get('will_propagate'):
                    self.epicsInterface.pv_records['AcquireStatus'].set(1)
            elif 'histogram' in msg and self.epicsPrefix is not None:
                record = self.epicsInterface.pv_map.get(msg['sender_id'],
                                                        {}).get('image')
                if record is not None:
                    imgHist = np.flipud(msg['histogram'])
                    flatHist = imgHist.flatten()
                    recordLength = getattr(
                        self.epicsInterface, 'image_lengths', {}).get(
                            msg['sender_id'], getattr(record, '_nelm', None))
                    if recordLength is not None and\
                            len(flatHist) > recordLength:
                        print(
                            f"Skipping EPICS image update for "
                            f"{msg['sender_name']}: histogram has "
                            f"{len(flatHist)} pixels, waveform length is "
                            f"{recordLength}. Increase imageMaxLength when "
                            f"creating EpicsDevice.")
                    else:
                        record.set(flatHist)

            elif 'repeat' in msg:
                self.propagationPending = False
                print("Total repeats:", msg['repeat'])
                if self.epicsPrefix is not None:
                    self.epicsInterface.pv_records['AcquireStatus'].set(0)
                self.colorsUpdated.emit()
                if self.QookSignal is not None:
                    self.QookSignal.emit((1., "Propagation complete"))
                self.propagationComplete.emit(msg)
            elif 'pos_attr' in msg:
                oeLine = self.beamline.oesDict.get(msg['sender_id'])
                if oeLine is not None:
                    setattr(oeLine[0],
                            f"{msg['pos_attr']}" if msg['pos_attr'] in
                            ['footprint'] else f"_{msg['pos_attr']}Val",
                            msg['pos_value'])
                    if hasattr(oeLine[0], 'get_orientation'):
                        oeLine[0].get_orientation()
                if msg['pos_attr'] in ['footprint']:
                    if self.autoSizeOe:
                        self.needMeshUpdate.append(msg['sender_id'])
                else:
                    if self.epicsPrefix is not None:
                        update_epics_readback(
                            self.epicsInterface, msg['sender_id'],
                            msg['pos_attr'], msg['pos_value'])
                    self.oePropsUpdated.emit((msg['sender_id'],
                                              msg['pos_attr'],
                                              msg['pos_value']))
            elif 'diag_attr' in msg:
                if self.epicsPrefix is not None:
                    update_epics_readback(
                        self.epicsInterface, msg['sender_id'],
                        msg['diag_attr'], msg['diag_value'])
                self.oePropsUpdated.emit((msg['sender_id'],
                                          msg['diag_attr'],
                                          msg['diag_value']))
            elif 'progress' in msg and self.QookSignal is not None:
                if 'element_code' in msg:
                    state = "finished" if msg['finished'] else "running…"
                    label = "{}.{}() {}".format(
                        msg['sender_name'], msg['method'], state)
                    self.QookSignal.emit((
                        msg['progress'], label, msg['element_code']))
                else:
                    self.QookSignal.emit((
                        msg['progress'], "Running propagation"))

    def close_calc_process(self):
        self.accumulationStopped.emit()
        timer = getattr(self, 'timer', None)
        if timer is not None:
            timer.stop()
            try:
                timer.timeout.disconnect(getattr(self, '_progressTimerSlot',
                                                 None))
            except Exception:
                pass
            timer.deleteLater()
            self.timer = None

        if hasattr(self, 'calc_process') and\
                self.calc_process is not None:
            try:
                self.input_queue.put(msg_exit)
            except Exception:
                pass
            self.calc_process.join(timeout=1)
            if self.calc_process.is_alive():
                self.calc_process.terminate()
                self.calc_process.join()
            self.calc_process = None

        for queue_name in ['input_queue', 'output_queue']:
            queue_obj = getattr(self, queue_name, None)
            if queue_obj is None:
                continue
            try:
                queue_obj.close()
            except Exception:
                pass
            try:
                queue_obj.cancel_join_thread()
            except Exception:
                pass
            setattr(self, queue_name, None)

    def cleanup_gl_resources(self):
        if getattr(self, '_glResourcesCleaned', False):
            return
        if self.context() is None:
            return

        try:
            self.makeCurrent()
        except Exception:
            return

        try:
            for beamTag in list(self.beamBufferDict):
                self.delete_beam_footprint(beamTag)
                del self.beamBufferDict[beamTag]

            for meshId, mesh in list(self.meshDict.items()):
                if mesh is not None:
                    mesh.delete_mesh()
                del self.meshDict[meshId]

            self.shadows.destroy()
            if self.stagePlateMesh is not None:
                self.stagePlateMesh.delete_mesh()
                self.stagePlateMesh = None

            if hasattr(self, 'cBox') and self.cBox is not None:
                self.cBox.cleanup_gl_resources()
                self.cBox = None

            if hasattr(self, 'llVBO') and self.llVBO is not None:
                self.llVBO.destroy()
                self.llVBO = None

            if hasattr(self, 'labelvao') and self.labelvao is not None:
                self.labelvao.destroy()
                self.labelvao = None

            if hasattr(self, 'beamTexture') and self.beamTexture is not None:
                self.beamTexture.destroy()
                self.beamTexture = None

            self._glResourcesCleaned = True
        finally:
            self.doneCurrent()

#    def generate_hist_texture(self, oe, beam, is2ndXtal=False):
#        nsIndex = int(is2ndXtal)
#        if not hasattr(oe, 'mesh3D'):
#            return
#        meshObj = oe.mesh3D
#        lb = rsources.Beam(copyFrom=beam)
#
#        beamLimits = oe.footprint if hasattr(oe, 'footprint') else None
#
#        histAlpha, hist2dRGB, beamLimits = self.build_histRGB(
#                lb, beam, beamLimits[nsIndex])
#
#        texture = qt.QImage(hist2dRGB, 256, 256, qt.QImage.Format_RGB888)

#        texture.save(str(oe.name)+"_beam_hist.png")
#        if hasattr(meshObj, 'beamTexture'):
#            oe.beamTexture.setData(texture)
#        meshObj.beamTexture[nsIndex] = qg.QOpenGLTexture(texture)
#        meshObj.beamLimits[nsIndex] = beamLimits
#        self.glDraw()

    def init_beam_footprint(self, beam=None, beamTag=None):
        """beamTag: ('oeuuid', 'beamKey') """
        if beam is None:
            beam = self.beamline.beamsDictU[beamTag[0]][beamTag[1]]
            if beam is None:
                return

        data = np.column_stack((beam.x, beam.y, beam.z)).copy()
        dataColor = self.getColorData(beam, beamTag).copy()
#        dataColor = self.getColor(beam).copy()
        intensity = np.float32(beam.Jss+beam.Jpp).copy()

        vbo = {}

        vbo['position'] = create_qt_buffer(data)
        vbo['color'] = create_qt_buffer(dataColor)
        vbo['intensity'] = create_qt_buffer(intensity)
#        goodRays = np.where(((state > 0) & (intensity/self.iMax >
#                             self.cutoffI)))[0]

        oeObj = self.beamline.oesDict.get(beamTag[0])
        if oeObj is not None and hasattr(oeObj[0], 'lostNum'):
            lostRays = np.where(beam.state == oeObj[0].lostNum)[0]
        else:
            lostRays = np.array([])
        rayIndices = {
                1: np.where(beam.state == 1)[0],
                2: np.where(beam.state == 2)[0],
                3: np.where(beam.state == 3)[0],
                4: lostRays}
        goodRays = np.concatenate(
                [rayIndices[rayFlag] for rayFlag in (1, 2, 3)])
#        lowIntRays = np.where((intensity/self.iMax > self.cutoffI))[0]
#        if beamTag[0] == self.virtScreen:
#            print(data, dataColor, state, intensity, goodRays, len(goodRays))

        vbo['indices_by_flag'] = {}
        vbo['rayLen_by_flag'] = {}
        for rayFlag, rayIndex in rayIndices.items():
            vbo['indices_by_flag'][rayFlag] = create_qt_buffer(
                    beam.state.copy(), isIndex=True)
            update_qt_buffer(vbo['indices_by_flag'][rayFlag],
                             rayIndex.copy(), isIndex=True)
            vbo['rayLen_by_flag'][rayFlag] = len(rayIndex)

        gl.glGetError()
        vao = qt.QOpenGLVertexArrayObject()
        vao.create()
        vao.bind()

        vbo['position'].bind()
        gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
        gl.glEnableVertexAttribArray(0)  # Attribute 0: position
        vbo['position'].release()

        vbo['color'].bind()
        gl.glVertexAttribPointer(1, 1, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
        gl.glEnableVertexAttribArray(1)  # Attribute 1: colorAxis
        vbo['color'].release()

        vbo['intensity'].bind()
        gl.glVertexAttribPointer(2, 1, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
        gl.glEnableVertexAttribArray(2)  # Attribute 2: intensity
        vbo['intensity'].release()

        vao.release()

        vboStore = {}
        vboStore['beamLen'] = len(beam.x)

        vboStore['vbo'] = vbo
        vboStore['vao'] = vao

        if not hasattr(beam, 'iMax'):
            beam.iMax = np.max(beam.Jss[goodRays] + beam.Jpp[goodRays]) if\
                len(goodRays) > 0 else 0

        vboStore['iMax'] = beam.iMax

        self.beamBufferDict[beamTag] = vboStore

    def delete_beam_footprint(self, beamTag):
        beamBuffer = self.beamBufferDict.get(beamTag)
        if beamBuffer is None:
            return

        vbo = beamBuffer.get('vbo')
        if vbo is not None:
            self._clear_input_segment_buffers(vbo)
            for buffKey in ['position', 'color',
                            'intensity']:
                buff = vbo.get(buffKey)
                if buff is not None:
                    buff.destroy()
                    gl.glGetError()
                buff = None
            for buff in vbo.get('indices_by_flag', {}).values():
                if buff is not None:
                    buff.destroy()
                    gl.glGetError()
            vbo.clear()

        vao = beamBuffer.get('vao')
        if vao is not None:
            vao.destroy()
            gl.glGetError()
#            vao.clear()

        beamBuffer.clear()

    def _stencil_id(self, objuuid):
        for stencilNum, owner in self.selectableOEs.items():
            if owner == objuuid:
                return stencilNum
        # Zero is reserved for the background of the 8-bit stencil buffer.
        for stencilNum in range(1, 256):
            if stencilNum not in self.selectableOEs:
                self.selectableOEs[stencilNum] = objuuid
                return stencilNum
        return 0

    def rebuild_selectable_oes(self):
        self.selectableOEs.clear()
        self.selectedOE = 0
        for oeuuid in self.beamline.oesDict:
            mesh = self.meshDict.get(oeuuid)
            if mesh is not None:
                mesh.stencilNum = self._stencil_id(oeuuid)

    def delete_all_oe_buffers(self, oeid):
        for beamTag in list(self.beamBufferDict):
            if beamTag[0] == oeid:
                self.delete_beam_footprint(beamTag)
                del self.beamBufferDict[beamTag]

    def clear_beams(self):
        progress_queue = getattr(self, 'output_queue', None)
        if progress_queue is not None:
            while True:
                try:
                    progress_queue.get_nowait()
                except (queue.Empty, EOFError, OSError):
                    break
        self.needBeamUpdate.clear()
        for beamTag in list(self.beamBufferDict):
            self.delete_beam_footprint(beamTag)
            del self.beamBufferDict[beamTag]
        for beamDict in self.beamline.beamsDictU.values():
            for beamKey in beamDict:
                beamDict[beamKey] = None

#        mesh = self.meshDict.get(oeid)
#        if mesh is not None:
#            mesh.delete_mesh()
#            del self.meshDict[oeid]  # what about mesh.oe?

    def delete_object(self, objuuid):  # TODO: to be triggered by a signal after deleting the buffers
        self.accumulationStopped.emit()
        try:
            objType = None
            if objuuid in self.beamline.oesDict:
                mesh = self.meshDict.get(objuuid)
                if mesh is not None:
                    mesh.delete_mesh()
                del self.meshDict[objuuid]
                self.beamline.delete_oe_by_id(objuuid)
                if self.parent is not None:
                    self.parent.updateTargets()
                objType = "oe"
            elif objuuid in self.beamline.materialsDict:
                affected = self.beamline.delete_mat_by_id(objuuid)
                self._refresh_mount_dependents(affected.items())
                objType = "mat"
            elif objuuid in self.beamline.fesDict:
                self.beamline.delete_fe_by_id(objuuid)
                objType = "fe"
            elif objuuid in self.beamline.stagesDict:
                affected = self.beamline.delete_stage_by_id(objuuid)
                if self.parent is not None:
                    self.parent.updateStagesModel()
                self._refresh_mount_dependents(affected)
                if not affected:
                    self.glDraw()
                objType = "stage"

            if objType is not None:
                stencilNum = next(
                    (number for number, owner in self.selectableOEs.items()
                     if owner == objuuid), None)
                if stencilNum is not None:
                    del self.selectableOEs[stencilNum]
                    if self.selectedOE == stencilNum:
                        self.selectedOE = 0
                message = {"command": "delete",
                           "object_type": objType,
                           "uuid": objuuid
                           }

                if hasattr(self, 'input_queue'):
                    self.input_queue.put(message)
        except Exception as e:
            print(e)

    def update_beam_footprint(self, beam=None, beamTag=None):
        if beam is None:
            beam = self.beamline.beamsDictU[beamTag[0]][beamTag[1]]
            if beam is None:
                return

        if self.beamBufferDict.get(beamTag) is None:
            self.init_beam_footprint(beam, beamTag)
            return

        beamvbo = self.beamBufferDict[beamTag]['vbo']
        self._clear_input_segment_buffers(beamvbo)
        data = np.dstack((beam.x, beam.y, beam.z)).copy()
        dataColor = self.getColorData(beam, beamTag)
        intensity = np.float32(beam.Jss+beam.Jpp).copy()
        oeObj = self.beamline.oesDict.get(beamTag[0])
        if oeObj is not None and hasattr(oeObj[0], 'lostNum'):
            lostRays = np.where(beam.state == oeObj[0].lostNum)[0]
        else:
            lostRays = np.array([])
        rayIndices = {
                1: np.where(beam.state == 1)[0],
                2: np.where(beam.state == 2)[0],
                3: np.where(beam.state == 3)[0],
                4: lostRays}
        goodRays = np.concatenate(
                [rayIndices[rayFlag] for rayFlag in (1, 2, 3)])
        update_qt_buffer(beamvbo['position'], data)
        update_qt_buffer(beamvbo['color'], dataColor)
        update_qt_buffer(beamvbo['intensity'], intensity)
        for rayFlag, rayIndex in rayIndices.items():
            update_qt_buffer(beamvbo['indices_by_flag'][rayFlag],
                             rayIndex.copy(), isIndex=True)
            beamvbo['rayLen_by_flag'][rayFlag] = len(rayIndex)

        beam.iMax = np.max(beam.Jss[goodRays] + beam.Jpp[goodRays]) if\
            len(goodRays) > 0 else 0

        self.beamBufferDict[beamTag]['iMax'] = beam.iMax
        self.beamBufferDict[beamTag]['beamLen'] = len(beam.x)

    @staticmethod
    def _clear_input_segment_buffers(vbo):
        for branch in vbo.pop('input_segments', {}).values():
            for buffer in branch['indices_by_flag'].values():
                buffer.destroy()

    def _input_segment_buffers(self, beamTag, target, targetVbo, indices):
        branches = targetVbo.setdefault('input_segments', {})
        if beamTag not in branches:
            sourceIndex, targetIndex = indices
            beam = self.beamline.beamsDictU[target[0]][target[1]]
            states = beam.state[targetIndex]
            offset = targetIndex.start if isinstance(targetIndex, slice) else 0
            if isinstance(sourceIndex, slice):
                sourceIndex = np.arange(len(states), dtype=np.uint32)
            element = self.beamline.oesDict[target[0]][0]
            buffers = {}
            lengths = {}
            for flag in (1, 2, 3, 4):
                state = getattr(element, 'lostNum', None) if flag == 4 else flag
                if state is not None:
                    selected = sourceIndex[states == state]
                    if len(selected):
                        buffers[flag] = create_qt_buffer(selected, isIndex=True)
                        lengths[flag] = len(selected)
            branches[beamTag] = {'indices_by_flag': buffers,
                                 'rayLen_by_flag': lengths, 'offset': offset}
        return branches[beamTag]

    def render_beam(self, beamTag, model, view, projection, target=None,
                    inputIndices=None):
        """beam: ('oeuuid', 'beamKey') """
        shader =\
            self.shaderBeam if target is not None else self.shaderFootprint
        beamBuffers = self.beamBufferDict.get(beamTag)
        targetBuffers = self.beamBufferDict.get(target)
        targetvbo = None

        if beamBuffers is None:
            return

        beamvbo = beamBuffers.get('vbo')
        beamvao = beamBuffers.get('vao')

        if targetBuffers is not None:
            targetvbo = self.beamBufferDict[target].get('vbo')

        if beamvbo is None:
            print("No VBO")
            return

        if target is not None and targetvbo is None:
            return

        if inputIndices is not None:
            sourceIndex, targetIndex = inputIndices
            sourceLength = beamBuffers['beamLen']
            if isinstance(sourceIndex, slice):
                if sourceLength != targetIndex.stop - targetIndex.start:
                    return
            elif len(sourceIndex) and sourceIndex[-1] >= sourceLength:
                return

        shader.bind()

        beamvao.bind()

        indexOwner = targetvbo if target is not None else beamvbo
        offset = None
        if inputIndices is not None:
            indexOwner = self._input_segment_buffers(
                beamTag, target, targetvbo, inputIndices)
            firstVertex = int(indexOwner['offset'])
            if firstVertex:
                offset = c_void_p(
                    firstVertex * 3 * np.dtype(np.float32).itemsize)
        if target is not None:
            targetvbo['position'].bind()
            gl.glVertexAttribPointer(3, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, offset)
            gl.glEnableVertexAttribArray(3)

        modelStart = copy.deepcopy(model)
        modelEnd = copy.deepcopy(model)

        if self.renderingMode == 'dynamic':
            oeuuid = beamTag[0]
            oeIndex = int(beamTag[1] == 'beamLocal2')
            oeOrientation = self.meshDict[oeuuid].transMatrix[oeIndex]
            if 'Global' not in beamTag[1]:
                modelStart *= oeOrientation

            if target is not None:
                enduuid = target[0]
                modelEnd = copy.deepcopy(model)
                oeIndex = int(target[1] == 'beamLocal2')
                oeOrientation = self.meshDict[enduuid].transMatrix[oeIndex]
                if 'Global' not in target[1]:
                    modelEnd *= oeOrientation

        shader.setUniformValue("modelStart", modelStart)
        if target is not None:
            shader.setUniformValue("modelEnd", modelEnd)

        if self.beamTexture is not None:
            self.beamTexture.bind(0)
            shader.setUniformValue("hsvTexture", 0)

        mPV = projection*view

        shader.setUniformValue("mPV", mPV)

        if self.globalColors:
            colorMin, colorMax = self.colorMin, self.colorMax
            shader.setUniformValue(
                        "colorMinMax", qt.QVector2D(colorMin, colorMax))
        else:
            colorMin = beamBuffers.get('colorMin', 0)
            colorMax = beamBuffers.get('colorMax', 0)
            shader.setUniformValue(
                        "colorMinMax",
                        qt.QVector2D(colorMin, colorMax))
        selColorMin = getattr(self, 'selColorMin', colorMin)
        selColorMax = getattr(self, 'selColorMax', colorMax)
        try:
            finiteSelection = all(np.isfinite([selColorMin, selColorMax]))
        except TypeError:
            finiteSelection = False

        if finiteSelection:
            if selColorMin > selColorMax:
                selColorMin, selColorMax = selColorMax, selColorMin
            useColorSelection = int(
                selColorMin > colorMin or selColorMax < colorMax)
        else:
            selColorMin, selColorMax = colorMin, colorMax
            useColorSelection = 0

        if not self.globalColors:
            useColorSelection = 0

        shader.setUniformValue(
                "colorSelMinMax", qt.QVector2D(selColorMin, selColorMax))
        shader.setUniformValue("useColorSelection", useColorSelection)
        shader.setUniformValue("cutoffI", float(self.cutoffI))
        shader.setUniformValue("gridMask", qt.QVector4D(1, 1, 1, 1))
        shader.setUniformValue("gridProjection", qt.QVector4D(0, 0, 0, 0))

        shader.setUniformValue(
                "pointSize",
                float(self.pointSize if target is None else self.lineWidth))
        shader.setUniformValue(
                "opacity",
                float(self.pointOpacity if target is None else
                      self.lineOpacity))
        shader.setUniformValue(
                "iMax",
                float(self.iMax if self.globalNorm else beamBuffers['iMax']))

        if target is not None and self.lineWidth > 0:
            gl.glLineWidth(min(self.lineWidth, 1.))

        if target is not None and self.lineProjectionWidth > 0:
            gl.glLineWidth(min(self.lineProjectionWidth, 1.))

        activeFlags = set(self.rayFlag)
        if self.showLostRays:
            activeFlags.add(4)
        activeFlags = sorted(activeFlags & {1, 2, 3, 4})
        for rayFlag in activeFlags:
            arrLen = indexOwner['rayLen_by_flag'].get(rayFlag, 0)
            if arrLen <= 0:
                continue

            indexOwner['indices_by_flag'][rayFlag].bind()

            gl.glDrawElements(gl.GL_POINTS,  arrLen,
                              gl.GL_UNSIGNED_INT, None)

            for dim in range(3):
                if self.projectionsVisibility[dim] > 0:
                    gridMask = [1.]*4
                    gridMask[dim] = 0.
                    gridProjection = [0.]*4
                    gridProjection[dim] = -self.aPos[dim] *\
                        self.cBox.axPosModifier[dim]
                    shader.setUniformValue(
                            "gridMask",
                            qt.QVector4D(*gridMask))
                    shader.setUniformValue(
                            "gridProjection",
                            qt.QVector4D(*gridProjection))
                    shader.setUniformValue(
                            "pointSize",
                            float(self.pointProjectionSize if target is None
                                  else self.lineProjectionWidth))
                    shader.setUniformValue(
                            "opacity",
                            float(self.pointProjectionOpacity if target is None
                                  else self.lineProjectionOpacity))

                    gl.glDrawElements(gl.GL_POINTS,  arrLen,
                                      gl.GL_UNSIGNED_INT, None)

            indexOwner['indices_by_flag'][rayFlag].release()
            shader.setUniformValue("gridMask", qt.QVector4D(1, 1, 1, 1))
            shader.setUniformValue("gridProjection", qt.QVector4D(0, 0, 0, 0))
            shader.setUniformValue(
                    "pointSize",
                    float(self.pointSize if target is None else
                          self.lineWidth))
            shader.setUniformValue(
                    "opacity",
                    float(self.pointOpacity if target is None else
                          self.lineOpacity))

        if target is not None:
            targetvbo['position'].release()

        beamvao.release()

        shader.release()
        if self.beamTexture is not None:
            self.beamTexture.release()

    @staticmethod
    def _trajectory_sigma(value):
        if value is None:
            return 0.
        if isinstance(value, (list, tuple, np.ndarray)):
            value = np.asarray(value).ravel()
            if value.size == 0:
                return 0.
            value = value[0]
        try:
            return abs(float(value))
        except (TypeError, ValueError):
            return 0.

    def get_trajectory_shifts(self, source):
        if not self.trajectoryWithEmittance:
            return []

        envelopeSize = self._trajectory_sigma(
            getattr(self, 'electronEnvelopeSize', 1.))
        sigmaX = envelopeSize * self._trajectory_sigma(
            getattr(source, 'dx', 0.))
        sigmaZ = envelopeSize * self._trajectory_sigma(
            getattr(source, 'dz', 0.))
        shifts = []
        if sigmaX > 0:
            shifts.extend([[-sigmaX, 0., 0.], [sigmaX, 0., 0.]])
        if sigmaZ > 0:
            shifts.extend([[0., 0., -sigmaZ], [0., 0., sigmaZ]])
        return shifts

    def get_trajectory_envelope_radii(self, source):
        if not self.trajectoryWithEmittance:
            return None

        envelopeSize = self._trajectory_sigma(
            getattr(self, 'electronEnvelopeSize', 1.))
        sigmaX = envelopeSize * self._trajectory_sigma(
            getattr(source, 'dx', 0.))
        sigmaZ = envelopeSize * self._trajectory_sigma(
            getattr(source, 'dz', 0.))
        if sigmaX <= 0 or sigmaZ <= 0:
            return None
        return sigmaX, sigmaZ

    def getColorData(self, beam, beamTag):
        """beamTag: ('oeuuid', 'beamKey') """
        if beamTag[1].startswith('beamLoc')\
                and self.renderingMode == 'dynamic'\
                and self.globalColors:
            oe = self.beamline.oesDict[beamTag[0]][0]
            beamGlo = rsources.Beam(copyFrom=beam)
            is2ndXtal = beamTag[1] == 'beamLocal2'
            if self.globalColors:
                if is_screen(oe):
                    raycing.virgin_local_to_global(
                            self.beamline, beamGlo, oe.center)
                elif hasattr(oe, 'local_to_global'):
                    oe.local_to_global(
                            beamGlo, is2ndXtal=is2ndXtal)
            colorData = self.getColor(beamGlo)
        else:
            colorData = self.getColor(beam)

        return colorData.copy()

    def change_beam_colorax(self):
        if self.newColorAxis:
            newColorMax = -1e20
            newColorMin = 1e20
        else:
            newColorMax = self.colorMax
            newColorMin = self.colorMin

        for oeuuid, beamDict in self.beamline.beamsDictU.items():
            for beamKey, beam in beamDict.items():

                vboStore = self.beamBufferDict.get((oeuuid, beamKey))
                if vboStore is None:
                    continue

                good = (beam.state == 1) | (beam.state == 2)

                colorax = self.getColorData(beam, (oeuuid, beamKey))

                update_qt_buffer(vboStore['vbo']['color'], colorax.copy())

                if self.globalColors:
                    newColorMax = max(np.max(
                        colorax[good]),
                        newColorMax) if len(colorax[good]) else newColorMax
                    newColorMin = min(np.min(
                        colorax[good]),
                        newColorMin) if len(colorax[good]) else newColorMin
                else:
                    newColorMax = np.max(
                            colorax[good]) if len(
                                    colorax[good]) else newColorMax
                    newColorMin = np.min(
                            colorax[good]) if len(
                                    colorax[good]) else newColorMin

                if newColorMin == newColorMax:
                    if newColorMax == 0:
                        colorMinLoc, colorMaxLoc = -0.1, 0.1
                    else:
                        colorMinLoc = newColorMin * 0.99
                        colorMaxLoc = newColorMax * 1.01
                else:
                    colorMinLoc = newColorMin
                    colorMaxLoc = newColorMax

                vboStore['colorMin'] = colorMinLoc
                vboStore['colorMax'] = colorMaxLoc

        if self.newColorAxis:
            if newColorMin != self.colorMin:
                self.colorMin = newColorMin
                self.selColorMin = self.colorMin
            if newColorMax != self.colorMax:
                self.colorMax = newColorMax
                self.selColorMax = self.colorMax

        if self.colorMin == self.colorMax:
            if self.colorMax == 0:  # and self.colorMin == 0 too
                self.colorMin, self.colorMax = -0.1, 0.1
            else:
                self.colorMin = self.colorMax * 0.99
                self.colorMax *= 1.01

#        if False:  # Updating textures with histograms
#            for oeuuid, beamDict in self.beamline.beamsDictU.items():
#                for beamKey, beam in beamDict:
#                    self.generate_hist_texture(beam, (oeuuid, beamKey))

        self.isColorAxReady = True

    def updateCutOffI(self, cutOff):
        for beamName, beam in self.beamsDict.items():
            if not hasattr(beam, 'vbo'):
                # 3D beam object not initialized
                continue
            intensity = np.float32(beam.Jss+beam.Jpp)
            goodRays = np.uint32(np.where(((
                    (beam.state == 1) | (beam.state == 2)) &
                    (intensity/self.iMax > self.cutoffI)))[0])
            beam.vbo['goodLen'] = len(goodRays)

            beam.vbo['indices'].bind()
            beam.vbo['indices'].write(0, goodRays, goodRays.nbytes)
            beam.vbo['indices'].release()

    def init_oe_surface(self, oeuuid):
        oeLine = self.beamline.oesDict.get(oeuuid)
        mesh3D = None

        if oeLine is not None:
            oeToPlot = oeLine[0]
        else:
            return

        useAutoSize = self.autoSizeOe and not (
            oeuuid == self.virtScreen['uuid'] and self.vScreenManualSize)

        if is_oe(oeToPlot) or is_screen(oeToPlot):
            if oeuuid not in self.meshDict:
                mesh3D = OEMesh3D(oeToPlot, self)  # need to pass context

            is2ndXtalOpts = [False]
            if is_dcm(oeToPlot):
                is2ndXtalOpts.append(True)

            for is2ndXtal in is2ndXtalOpts:
                try:
                    mesh3D.prepare_surface_mesh(nsIndex=int(is2ndXtal),
                                                autoSize=useAutoSize)
                    mesh3D.isEnabled = True
                except Exception:
                    mesh3D.isEnabled = False

        elif is_aperture(oeToPlot):
            if oeuuid not in self.meshDict:
                mesh3D = OEMesh3D(oeToPlot, self)  # need to pass context
            for blade in _aperture_surfaces(oeToPlot):
                try:
                    mesh3D.prepare_surface_mesh(blade)
                    mesh3D.isEnabled = True
                except Exception:
                    mesh3D.isEnabled = False

        else:  # must be the source
            try:
                mesh3D = self.meshDict.get(oeuuid, OEMesh3D(oeToPlot, self))
                if is_geometric_source(oeToPlot):
                    mesh3D.prepare_geometric_source(shape=self.geomSrcParam)
                else:
                    mesh3D.prepare_magnets(shape=self.magnetShape)
                mesh3D.isEnabled = True
            except Exception:
                mesh3D.isEnabled = False

        mesh3D.stencilNum = self._stencil_id(oeuuid)
        self.meshDict[oeuuid] = mesh3D

    def update_oe_transform(self, posData):
        oeid, pName, pValue = posData
        if pName is None:  # notification for derived inspector diagnostics
            return
        if oeid == self.virtScreen['uuid'] and pName in ['center', 'x', 'z']:
            return
        if pName in ['center']:
            try:
                self.getMinMax()
                self.maxLen = np.max(np.abs(
                        self.minmax[0, :] - self.minmax[1, :]))
                self.parent.updateMaxLenFromGL(self.maxLen)
            except TypeError:
                print("Cannot find limits")
        if pName in raycing.orientationArgSet:
            mesh = self.meshDict.get(oeid)
            if mesh is not None:  # TODO: may miss initial positioning
                mesh.update_transformation_matrix()

        self.glDraw()

    def update_oe_surface(self, oeuuid):
        oeToPlot = self.meshDict[oeuuid].oe
        useAutoSize = self.autoSizeOe and not (
            oeuuid == self.virtScreen['uuid'] and self.vScreenManualSize)
        if is_source(oeToPlot):
            try:
                if is_geometric_source(oeToPlot):
                    self.meshDict[oeuuid].prepare_geometric_source(
                            shape=self.geomSrcParam, updateMesh=True)
                else:
                    self.meshDict[oeuuid].prepare_magnets(updateMesh=True)
            except Exception as e:
                print(e)
                print("Update failed, disabling mesh for", oeuuid)
                self.meshDict[oeuuid].isEnabled = False
        elif is_aperture(oeToPlot):
            try:
                mesh3D = self.meshDict[oeuuid]
                _clear_surface_mesh(mesh3D)
                for blade in _aperture_surfaces(oeToPlot):
                    mesh3D.prepare_surface_mesh(nsIndex=blade,
                                                autoSize=useAutoSize)
                mesh3D.isEnabled = True
            except Exception as e:
                print(e)
                print("Update failed, disabling mesh for", oeuuid)
                self.meshDict[oeuuid].isEnabled = False
        else:
            for surfIndex in self.meshDict[oeuuid].vao.keys():
                try:
                    self.meshDict[oeuuid].prepare_surface_mesh(
                            nsIndex=surfIndex, updateMesh=True,
                            autoSize=useAutoSize)
                    self.meshDict[oeuuid].isEnabled = True
                except Exception as e:
                    print(e)
                    print("Update failed, disabling mesh for", oeuuid)
                    self.meshDict[oeuuid].isEnabled = False


#    def eulerToQ(self, rotMatrXYZ):
#        hPitch = np.radians(rotMatrXYZ[0][0]) * 0.5
#        hRoll = np.radians(rotMatrXYZ[1][0]) * 0.5
#        hYaw = np.radians(rotMatrXYZ[2][0]) * 0.5
#
#        cosPitch = np.cos(hPitch)
#        sinPitch = np.sin(hPitch)
#        cosRoll = np.cos(hRoll)
#        sinRoll = np.sin(hRoll)
#        cosYaw = np.cos(hYaw)
#        sinYaw = np.sin(hYaw)
#
#        return [cosPitch*cosRoll*cosYaw - sinPitch*sinRoll*sinYaw,
#                sinRoll*sinYaw*cosPitch + sinPitch*cosRoll*cosYaw,
#                sinRoll*cosPitch*cosYaw - sinPitch*sinYaw*cosRoll,
#                sinYaw*cosPitch*cosRoll + sinPitch*sinRoll*cosYaw]

#    def qToVec(self, quat):
#        angle = 2 * np.arccos(quat[0])
#        q2v = np.sin(angle * 0.5)
#        qbt1 = quat[1] / q2v if q2v != 0 else 0
#        qbt2 = quat[2] / q2v if q2v != 0 else 0
#        qbt3 = quat[3] / q2v if q2v != 0 else 0
#        return [np.degrees(angle), qbt1, qbt2, qbt3]

#    def rotateZYX(self):
#        if self.isEulerian:
#            gl.glRotatef(*self.rotations[0])
#            gl.glRotatef(*self.rotations[1])
#            gl.glRotatef(*self.rotations[2])
#        else:
#            gl.glRotatef(*self.rotationVec)

    def updateQuats(self):
        cR = self.cameraDistance
        azimuth = np.radians(self.rotations[0])
        elevation = np.radians(self.rotations[1])

        cosel = np.cos(elevation)
        sinel = np.sin(elevation)
        cosaz = np.cos(azimuth)
        sinaz = np.sin(azimuth)

        self.cameraPos = qt.QVector3D(
                cR * cosel * cosaz,
                cR * cosel * sinaz,
                cR * sinel)
        # Use the tangent towards increasing elevation as camera up.
        # This stays perpendicular to the view direction at both poles.
        self.upVec = qt.QVector3D(-sinel * cosaz, -sinel * sinaz, cosel)
        self.mView.setToIdentity()
        self.mView.lookAt(self.cameraPos, self.cameraTarget,
                          self.upVec)

        pModel = np.array(self.mView.data()).reshape(4, 4)[:-1, :-1]
        newVisAx = np.argmax(pModel, axis=0)
        if len(np.unique(newVisAx)) == 3:
            self.visibleAxes = newVisAx
        self.update_coord_grid()

    def update_coord_grid(self):
        cBox = getattr(self, 'cBox', None)
        if cBox is None:
            return

        makeCurrent = True
        if hasattr(qt, 'QOpenGLContext'):
            makeCurrent = qt.QOpenGLContext.currentContext() != self.context()

        if makeCurrent:
            self.makeCurrent()
        try:
            cBox.update_grid()
        finally:
            if makeCurrent:
                self.doneCurrent()

    def vecToQ(self, vec, alpha):
        """ Quaternion from vector and angle"""
        return np.insert(vec*np.sin(alpha*0.5), 0, np.cos(alpha*0.5))

    def rotateVecQ(self, vec, q):
        qn = np.copy(q)
        qn[1:] *= -1
        return self.quatMult(self.quatMult(
            q, self.vecToQ(vec, np.pi*0.25)), qn)[1:]

    def setPointSize(self, pSize):
        self.pointSize = pSize
        self.glDraw()

    def setLineWidth(self, lWidth):
        self.lineWidth = lWidth
        self.glDraw()

    def populateVerticesArray(self, segmentsModelRoot):
        pass

    def getMinMax(self):
        mins = np.array([1e20, 1e20, 1e20])
        maxs = -1 * mins

        for oeid, elline in self.beamline.oesDict.items():
            if oeid == self.virtScreen['uuid'] and \
                    len(self.beamline.oesDict) > 1:
                continue
            elCenter = elline[0].center
            for ic, coord in enumerate(elCenter):
                if isinstance(coord, str):
                    elCenter[ic] = 0
            mins = np.vstack((mins, elCenter))
            maxs = np.vstack((maxs, elCenter))
            beamDict = self.beamline.beamsDictU.get(oeid)
            if beamDict is not None:
                for beamkey, beam in self.beamline.beamsDictU[oeid].items():
                    if beamkey.startswith('beamGlo') and beam is not None:
                        good = (beam.state == 1) | (beam.state == 2)
                        good &= (np.isfinite(beam.x) & np.isfinite(beam.y) &
                                 np.isfinite(beam.z))
                        bx, by, bz = beam.x[good], beam.y[good], beam.z[good]
                        if len(bx) == 0:
                            continue
                        mins = np.vstack((mins, np.array([np.min(bx),
                                                          np.min(by),
                                                          np.min(bz)])))
                        maxs = np.vstack((maxs, np.array([np.max(bx),
                                                          np.max(by),
                                                          np.max(bz)])))
        mins = np.min(mins, axis=0)
        maxs = np.max(maxs, axis=0)
        self.minmax = np.vstack((mins, maxs))
        for dim in range(3):
            if self.minmax[0, dim] == self.minmax[1, dim]:
                self.minmax[0, dim] -= 100.  # TODO: configurable
                self.minmax[1, dim] += 100.
        return self.minmax

    def updateGlobalIntensity(self, newIMax):
        # TODO: consider decreasing globals
        if newIMax > self.iMax:
            self.iMax = newIMax

    def updateColorLimits(self, colorMin, colorMax):
        # TODO: consider decreasing globals
        if colorMin < self.colorMin:
            self.colorMin = colorMin
        if colorMax > self.colorMax:
            self.colorMax = colorMax
        if self.parent is not None:
            self.parent.changeColorAxis(None, newLimits=True)

    def getColorLimits(self):
        self.iMax = -1e20
        rebuildColorLimits = self.newColorAxis or not all(np.isfinite(
            [self.colorMin, self.colorMax])) or self.colorMin >= self.colorMax

        if rebuildColorLimits:
            newColorMax = -1e20
            newColorMin = 1e20
            if self.selColorMin is None:
                self.selColorMin = newColorMin
            if self.selColorMax is None:
                self.selColorMax = newColorMax
        else:
            newColorMax = self.colorMax
            newColorMin = self.colorMin

        for oeuuid, beamDict in self.beamline.beamsDictU.items():
            if oeuuid == self.virtScreen['uuid']:
                continue
            for beamKey, startBeam in beamDict.items():
                if startBeam is None:
                    continue
                good = (startBeam.state == 1) | (startBeam.state == 2)

                if len(startBeam.state[good]) > 0:
                    startBeam.iMax = np.max(startBeam.Jss[good] +
                                            startBeam.Jpp[good])
                    self.iMax = max(self.iMax, startBeam.iMax)
                    if rebuildColorLimits:
                        colorax = self.getColorData(startBeam,
                                                    (oeuuid, beamKey))
                        newColorMax = max(np.max(colorax[good]), newColorMax)
                        newColorMin = min(np.min(colorax[good]), newColorMin)

        if rebuildColorLimits:
            if newColorMin != self.colorMin:
                self.colorMin = newColorMin
                self.selColorMin = self.colorMin
            if newColorMax != self.colorMax:
                self.colorMax = newColorMax
                self.selColorMax = self.colorMax

            if self.colorMin == self.colorMax:
                if self.colorMax == 0:
                    self.colorMin, self.colorMax = -0.1, 0.1
                else:
                    self.colorMin = self.colorMax * 0.99
                    self.colorMax *= 1.01

        self.newColorAxis = False
        if self.parent is not None:
            self.parent.changeColorAxis(None, newLimits=rebuildColorLimits)
        if not rebuildColorLimits:
            self.glDraw()

    def modelToWorld(self, coords, dimension=None):
        self.maxLen = self.maxLen if self.maxLen != 0 else 1.
        if dimension is None:
            return np.float32(((coords + self.tVec) * self.scaleVec) /
                              self.maxLen)
        else:
            return np.float32(((coords[dimension] + self.tVec[dimension]) *
                              self.scaleVec[dimension]) / self.maxLen)

    def worldToModel(self, coords):
        return np.float32(coords * self.maxLen / self.scaleVec - self.tVec)

    def drawText(self, coord, text, noScalable=False, alignment=None,
                 useCaption=False):
        pass

    def set_scene_colors(self):
        colorTable = 'invertedColors' if self.invertColors else 'normalColors'
        if hasattr(self, 'sceneColors'):
            for colorKey, colorValue in self.sceneColors[colorTable].items():
                setattr(self, colorKey, colorValue)

    def quatMult(self, qf, qt):
        return [qf[0]*qt[0]-qf[1]*qt[1]-qf[2]*qt[2]-qf[3]*qt[3],
                qf[0]*qt[1]+qf[1]*qt[0]+qf[2]*qt[3]-qf[3]*qt[2],
                qf[0]*qt[2]-qf[1]*qt[3]+qf[2]*qt[0]+qf[3]*qt[1],
                qf[0]*qt[3]+qf[1]*qt[2]-qf[2]*qt[1]+qf[3]*qt[0]]

    def drawLocalAxes(self, oe, is2ndXtal):
        pass  # keep it here

    def initializeGL(self):
        gl.glGetError()
#        gl.glEnable(gl.GL_STENCIL_TEST)
        gl.glEnable(gl.GL_PROGRAM_POINT_SIZE)
        gl.glEnable(gl.GL_MULTISAMPLE)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFuncSeparate(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA,
                               gl.GL_ZERO, gl.GL_ONE)
        gl.glGetError()
#        gl.glEnable(gl.GL_POINT_SMOOTH)
#        gl.glHint(gl.GL_POINT_SMOOTH_HINT, gl.GL_NICEST)
        print("Compiling shaders...", end='')
        self.init_shaders()
        gl.glGetError()
        self.init_coord_grid()  # We let coordBox have it's own shaders
        gl.glGetError()
        self.generate_beam_texture(512)
        gl.glGetError()
        print(" Done!")

        try:
            for oeuuid, beamDict in self.beamline.beamsDictU.items():
                for beamKey, startBeam in beamDict.items():
                    good = (startBeam.state == 1) | (startBeam.state == 2)
                    if len(startBeam.state[good]) > 0:
                        self.init_beam_footprint(startBeam, (oeuuid, beamKey))
        except AttributeError:
            pass

        self.getMinMax()
        self.maxLen = np.max(np.abs(self.minmax[0, :] - self.minmax[1, :]))
        self.parent.updateMaxLenFromGL(self.maxLen)
        self.newColorAxis = False
        self.labelLines = np.zeros((4, 3), dtype=np.float32)
        self.llVBO = create_qt_buffer(self.labelLines)
        self.labelvao = qt.QOpenGLVertexArrayObject()
        self.labelvao.create()
        self.labelvao.bind()
        self.llVBO.bind()
        gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
        gl.glEnableVertexAttribArray(0)
        self.llVBO.release()
        self.labelvao.release()

        for oeuuid in self.beamline.oesDict:
            self.init_oe_surface(oeuuid)

        self.getColorLimits()

        gl.glViewport(*self.viewPortGL)
        pModel = np.array(self.mView.data()).reshape(4, 4)[:-1, :-1]
        newVisAx = np.argmax(pModel, axis=0)
        if len(np.unique(newVisAx)) == 3:
            self.visibleAxes = newVisAx
        self.update_coord_grid()
        self.toggleLoop()

    def render_contours(self, contours, model, stage_contours=()):
        if not self.showContours:
            return
        depthTest = gl.glIsEnabled(gl.GL_DEPTH_TEST)
        depthMask = gl.glGetBooleanv(gl.GL_DEPTH_WRITEMASK)
        lineWidth = gl.glGetFloatv(gl.GL_LINE_WIDTH)
        try:
            gl.glEnable(gl.GL_DEPTH_TEST)
            gl.glDepthMask(gl.GL_FALSE)
            widthRange = gl.glGetFloatv(gl.GL_SMOOTH_LINE_WIDTH_RANGE
                                       if gl.glIsEnabled(gl.GL_LINE_SMOOTH)
                                       else gl.GL_ALIASED_LINE_WIDTH_RANGE)
            gl.glLineWidth(float(np.clip(self.contourWidth, *widthRange)))
            for index, transform, stencil in stage_contours:
                self.stagePlateMesh.render_contour(
                    transform, self.mView, self.mProj, self.shaderContour,
                    oeIndex=index,
                    isSelected=stencil != 0 and stencil == self.selectedOE)
            for mesh, kind, index in contours:
                isSelected = self.selectedOE > 0 and\
                    mesh.stencilNum == self.selectedOE
                if kind == 'surface':
                    mesh.render_contour(
                        model*mesh.surface_orientation(index), self.mView,
                        self.mProj, self.shaderContour, oeIndex=index,
                        isSelected=isSelected)
                elif kind == 'geometric':
                    mesh.render_contour(
                        model*mesh.transMatrix[0], self.mView, self.mProj,
                        self.shaderContour, scale=mesh.geometric_source_scale(
                            self.scaleVec, self.geomSrcParam),
                        isSelected=isSelected)
                else:
                    for arrayDef in mesh.magnet_arrays:
                        roll = qt.QMatrix4x4()
                        roll.rotate(arrayDef.get('roll', 0.), 0, 1, 0)
                        mesh.render_contour(
                            model*mesh.transMatrix[0]*roll, self.mView,
                            self.mProj, self.shaderContour,
                            oeIndex=arrayDef['nsIndex'], isSelected=isSelected)
        finally:
            gl.glLineWidth(float(lineWidth))
            gl.glDepthMask(bool(depthMask))
            if not depthTest:
                gl.glDisable(gl.GL_DEPTH_TEST)

    def _shadow_casters(self, stages):
        if not self.showShadows or not self.beamline.stagesDict:
            return
        for i, (_, index, pose) in enumerate(stages):
            yield i, self.stagePlateMesh, index, pose
        for uuid, mesh in self.meshDict.items():
            if mesh is None or not mesh.isEnabled:
                continue
            if getattr(mesh.oe, 'mount', None) is None:
                continue
            item = self.parent.getItem(uuid, 'surface')
            if item is None or item.checkState() != qt.Qt.Checked:
                continue
            if is_aperture(mesh.oe):
                indices = _aperture_surfaces(mesh.oe)
            elif is_oe(mesh.oe) and not is_plate(mesh.oe):
                indices = (0, 1) if is_dcm(mesh.oe) else (0,)
            else:
                continue
            for index in indices:
                if index not in mesh.surfaceBounds or mesh.vao.get(index) is None:
                    continue
                matrix = mesh.surface_orientation(index)
                pose = np.array(matrix.data()).reshape(4, 4, order='F')
                yield (mesh, index), mesh, index, pose

    def paintGL(self):
        def makeCenterStr(centerList, prec):
            retStr = '('
            for dim in centerList:
                retStr += '{0:.{1}f}, '.format(dim, prec)
            return retStr[:-2] + ')'

        try:
            self.frameBufferGL = gl.glGetIntegerv(gl.GL_VIEWPORT)
            gl.glClearColor(*self.bgColor, 1.0)

            gl.glClear(gl.GL_COLOR_BUFFER_BIT |
                       gl.GL_DEPTH_BUFFER_BIT |
                       gl.GL_STENCIL_BUFFER_BIT)

            self.mProj.setToIdentity()
            if self.perspectiveEnabled:
                self.mProj.perspective(
                        self.cameraAngle, self.aspect, 0.01, 1000)
            else:
                halfHeight = self.orthoScale * 0.5
                halfWidth = halfHeight * self.aspect
                self.mProj.ortho(-halfWidth, halfWidth,
                                 -halfHeight, halfHeight,
                                 0.01, 1000)

            self.mModScale.setToIdentity()
            self.mModTrans.setToIdentity()
            self.mModScale.scale(*(self.scaleVec/self.maxLen))
            self.mModTrans.translate(*(self.tVec-self.coordOffset))
            self.mMod = self.mModScale*self.mModTrans

            mMMLoc = self.mMod * self.mModLocal

            vpMat = self.mProj * self.mView * mMMLoc

            gl.glStencilOp(gl.GL_KEEP, gl.GL_KEEP, gl.GL_REPLACE)
            gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)

            if self.enableAA:
                gl.glEnable(gl.GL_LINE_SMOOTH)
                gl.glHint(gl.GL_LINE_SMOOTH_HINT, gl.GL_NICEST)
#                gl.glEnable(gl.GL_POLYGON_SMOOTH)
#                gl.glHint(gl.GL_POLYGON_SMOOTH_HINT, gl.GL_NICEST)

            if self.enableBlending:
                gl.glEnable(gl.GL_MULTISAMPLE)
                gl.glEnable(gl.GL_BLEND)
                gl.glBlendFuncSeparate(
                    gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA,
                    gl.GL_ZERO, gl.GL_ONE)
#                gl.glEnable(gl.GL_POINT_SMOOTH)
#                gl.glHint(gl.GL_POINT_SMOOTH_HINT, gl.GL_NICEST)

#            if self.linesDepthTest:
#                gl.glDepthMask(gl.GL_FALSE)
            if not self.linesDepthTest:
                gl.glDepthMask(gl.GL_TRUE)

            gl.glEnable(gl.GL_DEPTH_TEST)
            gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)
#            gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_LINE)
#            model = self.segmentModel.model()

            while self.needMeshUpdate:  # TODO: process one element per call?
                elementId = self.needMeshUpdate.popleft()

                gl.glGetError()
                newMesh = self.meshDict.get(elementId) is None

                if newMesh:
                    self.init_oe_surface(elementId)
                else:
                    self.update_oe_surface(elementId)

            while self.needBeamUpdate:  # TODO: process one element per call?
                beamTag = self.needBeamUpdate.popleft()
                self.update_beam_footprint(beamTag=beamTag)

            while self.deletionQueue:
                oeid = self.deletionQueue.popleft()
                self.delete_all_oe_buffers(oeid)

            stages = []
            stage_contours = []
            active_cradles = set()
            if self.beamline.stagesDict:
                for stage, index, pose in stage_plates(
                        self.beamline, self.meshDict):
                    item = self.parent.getItem(stage.uuid, 'surface')
                    if item is None or item.checkState() != qt.Qt.Checked:
                        continue
                    if self.stagePlateMesh is None:
                        self.stagePlateMesh = OEMesh3D(None, self)
                    if index not in self.stagePlateMesh.vao:
                        self.stagePlateMesh.prepare_stage_plate(index)
                    if isinstance(index, tuple):
                        active_cradles.add(index)
                    stages.append((stage, index, pose))
            if self.stagePlateMesh is not None:
                self.stagePlateMesh.discard_unused_cradles(active_cradles)

            shadows = self.shadows.prepare(self._shadow_casters(stages))
            gl.glEnable(gl.GL_STENCIL_TEST)
            for i, (stage, index, pose) in enumerate(stages):
                stencilNum = self._stencil_id(stage.uuid)
                gl.glStencilFunc(gl.GL_ALWAYS, stencilNum, 0xff)
                isSelected = stencilNum != 0 and stencilNum == self.selectedOE
                model = mMMLoc * qt.QMatrix4x4(*pose.ravel())
                self.stagePlateMesh.render_surface(
                    model, self.mView, self.mProj, index,
                    isSelected=isSelected,
                    shader=self.shaderMesh,
                    material=stage.renderOptions['color'],
                    lightMatrix=shadows.get(i))
                if self.showContours:
                    stage_contours.append((index, model, stencilNum))

            visibleContours = []

            for oeuuid, mesh3D in self.meshDict.items():
                item = self.parent.getItem(oeuuid, 'surface')
                if item is None or item.checkState() != 2:
                    continue

                oeToPlot = mesh3D.oe

                if is_oe(oeToPlot):
                    is2ndXtalOpts = [False]
                    if is_dcm(oeToPlot):
                        is2ndXtalOpts.append(True)

                    for is2ndXtal in is2ndXtalOpts:
                        if mesh3D.isEnabled:
                            oeNum = mesh3D.stencilNum
                            isSelected = oeNum != 0 and oeNum == self.selectedOE
                            gl.glStencilFunc(gl.GL_ALWAYS, oeNum, 0xff)
                            try:
                                mesh3D.render_surface(
                                    mMMLoc, self.mView,
                                    self.mProj, int(is2ndXtal),
                                    isSelected=isSelected,
                                    shader=self.shaderMesh,
                                    lightMatrix=shadows.get(
                                        (mesh3D, int(is2ndXtal))))
                                if self.showContours:
                                    visibleContours.append((
                                        mesh3D, 'surface', int(is2ndXtal)))
                            except Exception as e:
                                print(e)
                elif is_aperture(oeToPlot):
                    for blade in _aperture_surfaces(oeToPlot):
                        if mesh3D.isEnabled:
                            oeNum = mesh3D.stencilNum
                            isSelected = oeNum != 0 and oeNum == self.selectedOE
                            gl.glStencilFunc(gl.GL_ALWAYS, oeNum, 0xff)
                            try:
                                mesh3D.render_surface(
                                    mMMLoc, self.mView,
                                    self.mProj, blade, isSelected=isSelected,
                                    shader=self.shaderMesh,
                                    lightMatrix=shadows.get((mesh3D, blade)))
                                if self.showContours:
                                    visibleContours.append((
                                        mesh3D, 'surface', blade))
                            except Exception as e:
                                print(e)
                elif is_source(oeToPlot):
                    if mesh3D.isEnabled:
                        oeNum = mesh3D.stencilNum
                        isSelected = oeNum != 0 and oeNum == self.selectedOE
                        gl.glStencilFunc(gl.GL_ALWAYS, oeNum, 0xff)
                        try:
                            if is_geometric_source(oeToPlot):
                                mesh3D.render_geometric_source(
                                    mMMLoc, self.mView, self.mProj,
                                    scale=self.scaleVec,
                                    shape=self.geomSrcParam,
                                    isSelected=isSelected,
                                    shader=self.shaderGeo)
                                if self.showContours:
                                    visibleContours.append((
                                        mesh3D, 'geometric', 0))
                            else:
                                mesh3D.render_magnets(
                                    mMMLoc, self.mView, self.mProj,
                                    shape=self.magnetShape,
                                    isSelected=isSelected,
                                    shader=self.shaderMag)
                                if self.showContours:
                                    visibleContours.append((
                                        mesh3D, 'magnet', 0))
                        except Exception as e:
                            print(e)

            if not self.linesDepthTest:
                gl.glDepthMask(gl.GL_FALSE)
            else:
                gl.glDisable(gl.GL_DEPTH_TEST)
            # Screens are semi-transparent, DepthMask must be OFF

            for oeuuid, mesh3D in self.meshDict.items():
                item = self.parent.getItem(oeuuid, 'surface')
                if item is None or item.checkState() != 2:
                    if not (self.showVirtualScreen and
                            oeuuid == self.virtScreen['uuid']):
                        continue

                if is_screen(mesh3D.oe):
                    is2ndXtal = False
                    if mesh3D.isEnabled:  # TODO: Looks like double check
                        oeNum = mesh3D.stencilNum
                        isSelected = oeNum != 0 and oeNum == self.selectedOE
                        gl.glStencilFunc(gl.GL_ALWAYS, oeNum, 0xff)
                        try:
                            mesh3D.render_surface(
                                    mMMLoc, self.mView,
                                    self.mProj, int(is2ndXtal),
                                    isSelected=isSelected,
                                    shader=self.shaderMesh)
                            if self.showContours:
                                visibleContours.append((
                                    mesh3D, 'surface', int(is2ndXtal)))
                        except Exception as e:
                            print(e)

            gl.glStencilFunc(gl.GL_ALWAYS, 0, 0xff)
            gl.glDisable(gl.GL_STENCIL_TEST)
            if visibleContours or stage_contours:
                self.render_contours(visibleContours, mMMLoc, stage_contours)

            if self.pointsDepthTest:
                gl.glEnable(gl.GL_DEPTH_TEST)
            else:
                gl.glDisable(gl.GL_DEPTH_TEST)

            # RENDER FOOTPRINTS

            for oeuuid, beamDict in self.beamline.beamsDictU.items():
                item = self.parent.getItem(oeuuid, 'footprint')
                if item is None or item.checkState() != 2:
                    if not (self.showVirtualScreen and
                            oeuuid == self.virtScreen['uuid']):
                        continue

                for bField, bObj in beamDict.items():
                    if bField == 'beamGlobal' and {
                            'beamLocal', 'beamLocal1'} & beamDict.keys():
                        continue

                    beamTag = (oeuuid, bField)
#                    if oeuuid == self.virtScreen:
#                        print("Plotting virtual screen", bField)
                    try:
                        self.render_beam(beamTag, mMMLoc,
                                         self.mView, self.mProj, target=None)
                    except Exception as e:
                        print(e)

            gl.glEnable(gl.GL_DEPTH_TEST)

            # RENDER BEAMS

            if self.renderingMode == 'dynamic':
                for eluuid, operations in self.beamline.flowU.items():
                    for kwargset in operations.values():
                        sources = raycing.beam_input_ids(kwargset.get('beam'))
                        for sourceuuid in sources:
                            item = self.parent.getItem(sourceuuid, 'beam',
                                                       eluuid)
                            if item is None or item.checkState() != 2:
                                continue

                            beamStartDict = self.beamline.beamsDictU.get(
                                    sourceuuid)
                            beamEndDict = self.beamline.beamsDictU.get(eluuid)
                            startField = None
                            endField = None

                            if beamStartDict is None or beamEndDict is None:
                                continue

                            if 'beamLocal' in beamStartDict:
                                startField = 'beamLocal'
                            elif 'beamLocal2' in beamStartDict:
                                startField = 'beamLocal2'
                            elif 'beamGlobal' in beamStartDict:
                                startField = 'beamGlobal'

                            if 'beamLocal' in beamEndDict:
                                endField = 'beamLocal'
                            elif 'beamLocal1' in beamEndDict:
                                endField = 'beamLocal1'
                            elif 'beamGlobal' in beamEndDict:
                                endField = 'beamGlobal'

                            endBeam = beamEndDict.get(endField)
                            if endBeam is None:
                                continue
                            indices = getattr(
                                endBeam, '_inputRayIndices', {}).get(sourceuuid)
                            if len(sources) > 1 and indices is None:
                                continue
                            beamStart = (sourceuuid, startField)
                            beamEnd = (eluuid, endField)
                            try:
                                self.render_beam(beamStart, mMMLoc,
                                                 self.mView, self.mProj,
                                                 target=beamEnd,
                                                 inputIndices=indices)
                            except Exception as e:
                                print(e)

                            if self.showInternalBeam and\
                                    'beamLocal2' in beamStartDict:
                                try:
                                    self.render_beam(
                                            (sourceuuid, 'beamLocal1'),
                                            mMMLoc, self.mView, self.mProj,
                                            target=(sourceuuid, 'beamLocal2'))
                                except Exception as e:
                                    print(e)

            else:
                for flowLine in self.beamline.flow:
                    sourceuuid = flowLine[0]
                    eluuid = flowLine[2]
                    item = self.parent.getItem(sourceuuid, 'beam', eluuid)
                    if item is None or item.checkState() != 2:
                        continue
                    if eluuid not in [None, sourceuuid]:
                        elObj = self.beamline.oesDict[eluuid][0]
                        startField = 'beamGlobal'
                        if is_dcm(elObj):
                            endField = 'beamLocal1'
                        elif is_screen(elObj) or is_aperture(elObj):
                            endField = 'beamLocal'
                        else:
                            endField = 'beamGlobal'

                        beamStart = (sourceuuid, startField)
                        beamEnd = (eluuid, endField)
                        try:
                            self.render_beam(beamStart, mMMLoc,
                                             self.mView, self.mProj,
                                             target=beamEnd)
                        except Exception as e:
                            print(e)

            if self.showElectronTrajectory:
                if self.lineWidth > 0:
                    gl.glLineWidth(min(self.lineWidth, 1.))
                for oeuuid, mesh3D in self.meshDict.items():
                    if not is_source(mesh3D.oe):
                        continue
                    if not mesh3D.isEnabled or not hasattr(
                            mesh3D, 'trajectory'):
                        continue
                    shifts = self.get_trajectory_shifts(mesh3D.oe)
                    envelopeRadii = self.get_trajectory_envelope_radii(
                        mesh3D.oe)
                    try:
                        mesh3D.render_trajectory(
                            mMMLoc, self.mView, self.mProj, shifts=shifts,
                            envelopeRadii=envelopeRadii,
                            envelopeStep=self.electronEnvelopeStep,
                            shader=self.shaderTrajectory)
                    except Exception as e:
                        print(e)

            self.cBox.textShader.bind()
            self.cBox.vaoText.bind()
            gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)

            # RENDER LABELS

            labelScale = 0.04 * self.cBox.fontScale
            sclY = self.cBox.characters[124][1][1] * labelScale /\
                float(self.viewPortGL[3])
            labelGap = 0.1
            labelPadding = 0.5 * sclY
            labelBounds = []
            labelLines = []
            gl.glDisable(gl.GL_DEPTH_TEST)

            def label_intersects(bounds, existingBounds):
                xmin, ymin, xmax, ymax = bounds
                for bminx, bminy, bmaxx, bmaxy in existingBounds:
                    if not (xmin > bmaxx or ymin > bmaxy or
                            xmax < bminx or ymax < bminy):
                        return True
                return False

            def padded_bounds(bounds):
                xmin, ymin, xmax, ymax = bounds[:4]
                return (xmin - labelPadding, ymin - labelPadding,
                        xmax + labelPadding, ymax + labelPadding)

            label_objects = [mesh.oe for mesh in self.meshDict.values()]
            label_objects.extend(self.beamline.stagesDict.values())
            for oeToPlot in label_objects:
                item = self.parent.getItem(oeToPlot.uuid, 'label')
                if item is None or item.checkState() != qt.Qt.Checked:
                    continue

                oeCenter = oeToPlot.center
                if any([isinstance(val, str) for val in oeCenter]):
                    continue

                oeString = oeToPlot.name
                oeCenterStr = makeCenterStr(oeToPlot.center,
                                            self.labelCoordPrec)
                oeLabel = '  {0}: {1}mm'.format(
                    oeString, oeCenterStr)

                oeClip = vpMat*qt.QVector4D(*oeCenter, 1)
                if oeClip.w() <= 0:
                    continue
                oePos = oeClip.toVector3DAffine()
                if not np.all(np.isfinite([oePos.x(), oePos.y(),
                                           oePos.z()])):
                    continue
                if not (-1.5 <= oePos.x() <= 1.5 and
                        -1.5 <= oePos.y() <= 1.5):
                    continue

                anchor = qt.QVector3D(oePos.x(), oePos.y(), 0.0)
                labelPos = None
                labelMetrics = None
                labelBox = None
                labelAlignment = None
                maxLane = 3*(len(labelBounds)+1)
                for lane in range(maxLane):
                    laneSign = 0 if lane == 0 else 1 if lane % 2 else -1
                    laneOffset = ((lane + 1) // 2) * laneSign * 2*sclY
                    for side in (1, -1):
                        labelAlignment = (
                                'right' if side > 0 else 'left', 'middle')
                        candidate = anchor + qt.QVector3D(
                                side*labelGap, laneOffset, 0.0)
                        metrics = self.cBox.text_bounds(
                                candidate, oeLabel, alignment=labelAlignment,
                                scale=labelScale)
                        if metrics is None:
                            continue
                        bounds = padded_bounds(metrics)
                        if not label_intersects(bounds, labelBounds):
                            labelPos = candidate
                            labelMetrics = metrics
                            labelBox = bounds
                            break
                    else:
                        continue
                    break

                if labelPos is None:
                    continue

                try:
                    self.cBox.render_text(
                        labelPos, oeLabel, alignment=labelAlignment,
                        scale=labelScale,
                        textColor=qt.QVector3D(*self.textColor))
                    xmin, ymin, xmax, _ = labelMetrics[:4]
                    underlineY = ymin - 0.35*sclY
                    stemX = xmin if side > 0 else xmax
                    labelLines.extend((
                        [anchor.x(), anchor.y(), 0.0],
                        [stemX, underlineY, 0.0],
                        [xmin, underlineY, 0.0],
                        [xmax, underlineY, 0.0]))
                    labelBounds.append(labelBox)
                except Exception as e:
                    print(e)
            self.cBox.textShader.release()
            self.cBox.vaoText.release()

            if labelLines:
                labelLines = np.asarray(labelLines, dtype=np.float32)
                self.labelLineVertexCount = len(labelLines)
                update_qt_buffer(self.llVBO, labelLines)

                self.cBox.shader.bind()
                self.cBox.shader.setUniformValue("lineOpacity", 0.85)
                self.cBox.shader.setUniformValue("lineColor",
                                                 qt.QVector3D(*self.textColor))
                self.labelvao.bind()
                self.cBox.shader.setUniformValue(
                        "pvm", qt.QMatrix4x4())
                gl.glLineWidth(min(self.cBoxLineWidth, 1.))
                gl.glDrawArrays(gl.GL_LINES, 0, self.labelLineVertexCount)
                self.labelvao.release()
                self.cBox.shader.release()

            # RENDER LOCAL AXES

            axes_meshes = []
            for oeuuid, mesh3D in self.meshDict.items():
                item = self.parent.getItem(oeuuid, 'axes')
                if item is not None and item.checkState() == qt.Qt.Checked:
                    axes_meshes.append(mesh3D)

            stage_states = {}
            stage_axes = []
            stage_motion = {}
            for stage in self.beamline.stagesDict.values():
                axes = self.parent.getItem(stage.uuid, 'axes')
                if axes is not None and axes.checkState() == qt.Qt.Checked:
                    stage_axes.append(stage.evaluate(stage_states).globalPose)
                motion = self.parent.getItem(stage.uuid, 'motion')
                if motion is not None and motion.checkState() == qt.Qt.Checked:
                    stage_motion[stage] = stage.evaluate(stage_states)

            if stage_motion:
                self.cBox.render_stage_motion(
                    stage_motion, mMMLoc, self.mView, self.mProj, self.arrowSize)

            if axes_meshes or stage_axes:
                self.cBox.origShader.bind()
                self.cBox.vao_arrow.bind()
                self.cBox.origShader.setUniformValue("lineOpacity", 0.85)
                gl.glLineWidth(min(self.cBoxLineWidth, 1.))
                locTransforms = []
                alphas = []

                for mesh3D in axes_meshes:
                    oeToPlot = mesh3D.oe

                    is2ndXtalOpts = [False]
                    if is_dcm(oeToPlot):
                        is2ndXtalOpts.append(True)

                    for is2ndXtal in is2ndXtalOpts:
                        try:
                            if is2ndXtal:
                                trMat =\
                                    mesh3D.transMatrix[int(is2ndXtal)].data()
                                oeCenter = [trMat[12], trMat[13], trMat[14]]
                            else:
                                oeCenter = list(oeToPlot.center)

                            alpha = getattr(oeToPlot, 'alpha', None)
                            mat = getattr(oeToPlot, 'material', None)
                            hkl = getattr(mat, 'hkl', None)

                            if any([isinstance(val, str) for val in oeCenter]):
                                continue

                            oePos = (mMMLoc*qt.QVector4D(*oeCenter,
                                                         1)).toVector3DAffine()
                            oeNorm = mesh3D.transMatrix[int(is2ndXtal)]

                            ltr = self.cBox.render_local_axes(
                                    mMMLoc*oeNorm, oePos, self.mView,
                                    self.mProj, self.cBox.origShader,
                                    is_screen(oeToPlot) or is_aperture(
                                            oeToPlot), alpha)
                            locTransforms.append(ltr)
                            if alpha is not None:
                                alphas.append((ltr, alpha,
                                              ''.join(map(str, hkl))))

                        except Exception as e:
                            print(e)

                for pose in stage_axes:
                    stage_matrix = qt.QMatrix4x4(*pose.matrix.ravel())
                    stage_pos = (mMMLoc * qt.QVector4D(
                        *pose.center, 1)).toVector3DAffine()
                    locTransforms.append(self.cBox.render_local_axes(
                        mMMLoc * stage_matrix, stage_pos, self.mView, self.mProj,
                        self.cBox.origShader, False))
                self.cBox.vao_arrow.release()
                self.cBox.origShader.release()

                self.cBox.textShader.bind()
                self.cBox.vaoText.bind()
                gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)
                gl.glDisable(gl.GL_DEPTH_TEST)
    #            labelPos = qt.QVector3D(0.05, 0, 0) + qt.QVector3D(0, 0, 0.4)
                drl = 0.025
                arl = self.arrowSize[0] + drl
                for transform in locTransforms:
                    axPos = self.mProj * self.mView * transform
                    for label, labelPos, labelColor in zip(
                            ["x", "y", "z"],
                            [[arl, 0, 0], [0, arl, 0], [0, 0, arl]],
                            [[0.4, 0.4, 1], [0.1, 1, 0.1], [1, 0.0, 0.0]]):
                        self.cBox.render_text(
                            (axPos*qt.QVector4D(*labelPos,
                                                1)).toVector3DAffine(),
                            label, alignment=('right', 'top'),
                            scale=0.052*self.cBox.fontScale,
                            textColor=qt.QVector3D(0, 0, 0))
                        self.cBox.render_text(
                            (axPos*qt.QVector4D(*labelPos,
                                                1)).toVector3DAffine(),
                            label, alignment=('right', 'top'),
                            scale=0.05*self.cBox.fontScale,
                            textColor=qt.QVector3D(*labelColor))

                for alphaTuple in alphas:
                    mAlpha = qt.QMatrix4x4()
                    mAlpha.rotate(-np.degrees(alphaTuple[1]), 1, 0, 0)
                    axPos = self.mProj * self.mView * alphaTuple[0] * mAlpha
                    labelPos = [0, 0, arl]
                    self.cBox.render_text(
                        (axPos*qt.QVector4D(*labelPos, 1)).toVector3DAffine(),
                        '[{}]'.format(alphaTuple[-1]),
                        alignment=('left', 'top'),
                        scale=0.052*self.cBox.fontScale,
                        textColor=qt.QVector3D(0, 0, 0))
                    self.cBox.render_text(
                        (axPos*qt.QVector4D(*labelPos, 1)).toVector3DAffine(),
                        '[{}]'.format(alphaTuple[-1]),
                        alignment=('left', 'top'),
                        scale=0.05*self.cBox.fontScale,
                        textColor=qt.QVector3D(1, 1, 0))

                self.cBox.textShader.release()
                self.cBox.vaoText.release()

            # RENDER GRID ON SCREENS

#            self.cBox.shader.bind()
#            self.cBox.shader.setUniformValue("lineColor",
#                                             qt.QVector3D(0.0, 1.0, 1.0))
#
#            for oeuuid, mesh3D in self.meshDict.items():
#                continue
#                item = self.parent.getItem(oeuuid, 'surface')
#                if item is None or item.checkState() != 2:
#                    continue
#
#                if is_screen(mesh3D.oe):
#                    mesh3D.grid_vbo['vertices'].bind()
#                    gl.glVertexAttribPointer(
#                            0, 3, gl.GL_FLOAT, gl.GL_FALSE, 0, None)
#                    gl.glEnableVertexAttribArray(0)
#                    oeOrientation = mesh3D.transMatrix[0]
#                    grMod = mMMLoc*oeOrientation
#                    pvm = self.mProj*self.mView*grMod
#                    self.cBox.shader.setUniformValue("pvm", pvm)
#                    self.cBox.shader.setUniformValue("lineOpacity", 0.3)
#                    gl.glLineWidth(1.)
#                    gl.glDrawArrays(gl.GL_LINES, 0,
#                                    mesh3D.grid_vbo['gridLen'])
#                    mesh3D.grid_vbo['vertices'].release()
#
#            self.cBox.shader.release()

            # RENDER COORDINATE BOX

            if not self.linesDepthTest:
                gl.glDepthMask(gl.GL_TRUE)
            gl.glEnable(gl.GL_DEPTH_TEST)
            if self.drawGrid:
                self.cBox.render_grid(self.mModAx, self.mView, self.mProj)

            if self.enableAA:
                gl.glDisable(gl.GL_LINE_SMOOTH)
            self.eCounter = 0

            # RENDER DIRECTIONAL AXES WIDGET

            gl.glViewport(0, 0, int(0.2*self.viewPortGL[-1]),
                          int(0.2*self.viewPortGL[-1]))
            gl.glClear(gl.GL_DEPTH_BUFFER_BIT)

            self.cBox.origShader.bind()
            self.cBox.vao_arrow.bind()
            self.cBox.origShader.setUniformValue("lineOpacity", 0.85)
            gl.glLineWidth(min(self.cBoxLineWidth, 1.))

            fixView = qt.QMatrix4x4()
            fixView.lookAt(self.cameraPos/self.cameraDistance,
                           self.cameraTarget,
                           self.upVec)

            self.cBox.render_local_axes(
                    None, None, fixView, self.fixProj,
                    self.cBox.origShader, False)

            self.cBox.vao_arrow.release()
            self.cBox.origShader.release()

            self.cBox.textShader.bind()
            self.cBox.vaoText.bind()
            gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)
            gl.glDisable(gl.GL_DEPTH_TEST)
#            labelPos = qt.QVector3D(0.05, 0, 0) + qt.QVector3D(0, 0, 0.4)
            arl = self.arrowSize[0]
            for label, labelPos, labelColor in zip(
                    ["x", "y", "z"],
                    [[arl, 0, 0], [0, arl, 0], [0, 0, -arl]],
                    [[0.5, 0.5, 1], [0.3, 1, 0.3], [1, 0.3, 0.3]]):
                self.cBox.render_text(
                    (fixView * self.fixProj *
                     qt.QVector4D(*labelPos, 0)).toVector3D(),
                    label, alignment=('right', 'top'),
                    scale=0.041*self.cBox.fontScale,
                    textColor=qt.QVector3D(0, 0, 0))
                self.cBox.render_text(
                    (fixView * self.fixProj *
                     qt.QVector4D(*labelPos, 0)).toVector3D(),
                    label, alignment=('right', 'top'),
                    scale=0.04*self.cBox.fontScale,
                    textColor=qt.QVector3D(*labelColor))

            self.cBox.textShader.release()
            self.cBox.vaoText.release()

        except Exception as e:
            if _DEBUG_:
                raise
            print("paintGL failed:", e)
            return
        finally:
            self.shadows.release()

        if self.parent is not None:
            self.parent.tryPostPropagationActions()

    def resizeGL(self, widthInPixels, heightInPixels):
        self.viewPortGL = [0, 0, widthInPixels, heightInPixels]
        gl.glViewport(*self.viewPortGL)
        self.aspect = np.float32(widthInPixels)/np.float32(heightInPixels)

        self.mProj.setToIdentity()
        if self.perspectiveEnabled:
            self.mProj.perspective(self.cameraAngle, self.aspect, 0.01, 1000)
        else:
            halfHeight = self.orthoScale * 0.5
            halfWidth = halfHeight * self.aspect
            self.mProj.ortho(-halfWidth, halfWidth, -halfHeight, halfHeight,
                             0.01, 1000)

    def populateVScreen(self):
        pass

    def createVScreen(self):
        try:
            if self.virtScreen is None:
                self.virtScreen['uuid'] = rscreens.Screen(
                    bl=self.beamline).uuid
            self.positionVScreen()
        except:  # analysis:ignore
            if _DEBUG_:
                raise
            else:
                self.clearVScreen()

    def positionVScreen(self, cntr=None):
        def as_point(point):
            if point is None:
                return None
            try:
                point = np.asarray(point, dtype=float)
            except (TypeError, ValueError):
                return None
            if point.shape != (3,) or not np.all(np.isfinite(point)):
                return None
            return point

        def normalized_vector(vector):
            vector = as_point(vector)
            if vector is None:
                return None
            norm = np.linalg.norm(vector)
            if not np.isfinite(norm) or norm <= 1e-12:
                return None
            return vector / norm

        def find_nearest_line(p1, p2):
            p1 = as_point(p1)
            p2 = as_point(p2)
            center = as_point(cntr)
            if p1 is None or p2 is None or center is None:
                return None, None
            beam0 = p2 - p1
            beamLen2 = np.dot(beam0, beam0)
            if not np.isfinite(beamLen2) or beamLen2 <= 1e-12:
                return None, None
            # Finding the projection of the VScreen.center on
            # segments
            t = np.dot(center-p1, beam0) / beamLen2
            t = np.clip(t, 0.0, 1.0)
            cProjTmp = p1 + t * beam0
            delta = cProjTmp - center
            tmpDist = np.dot(delta, delta)
            if not np.isfinite(tmpDist):
                return None, None
            return tmpDist, cProjTmp

        def beamCM(beam, tmatr=None, indices=slice(None)):
            if beam is None:
                return None
            try:
                state = beam.state[indices]
                good = (state == 1) | (state == 2)
                if not np.any(good):
                    return None
                cm = np.array([np.mean(beam.x[indices][good]),
                               np.mean(beam.y[indices][good]),
                               np.mean(beam.z[indices][good])], dtype=float)
                if not np.all(np.isfinite(cm)):
                    return None
                if tmatr is not None:
                    cm4 = tmatr * qt.QVector4D(cm[0], cm[1], cm[2], 1.0)
                    cm = np.array([cm4.x(), cm4.y(), cm4.z()], dtype=float)
            except Exception:
                return None

            return as_point(cm)

        def get_trans_matrix(eluuid):
            mesh = self.meshDict.get(eluuid)
            if mesh is None:
                return None
            try:
                return mesh.transMatrix[0]
            except (AttributeError, IndexError, TypeError):
                return None

        def make_vscreen_axes(bStart, bEnd):
            bStart = as_point(bStart)
            bEnd = as_point(bEnd)
            if bStart is None or bEnd is None:
                return None
            direction = normalized_vector(bEnd - bStart)
            if direction is None:
                return None
            screenZ = np.array([0.0, 0.0, 1.0])
            screenZ = normalized_vector(
                    screenZ - np.dot(screenZ, direction) * direction)
            if screenZ is None:
                screenZ = np.array([1.0, 0.0, 0.0])
                screenZ = normalized_vector(
                        screenZ - np.dot(screenZ, direction) * direction)
            if screenZ is None:
                return None
            screenX = normalized_vector(np.cross(direction, screenZ))
            if screenX is None:
                return None
            screenY = normalized_vector(np.cross(screenZ, screenX))
            if screenY is None:
                return None
            return screenX, screenY, screenZ

        if self.virtScreen is None:
            return
        if cntr is None:
            mLoc = self.mMod * self.mModLocal
            mLocInv, ok = mLoc.inverted()
            if not ok:
                return
            orgLoc = mLocInv * qt.QVector3D(0.0, 0.0, 0.0)
            cntr = np.array([orgLoc.x(), orgLoc.y(), orgLoc.z()])
        cntr = as_point(cntr)
        if cntr is None:
            return
        dist = np.inf
        cProj = None

        if self.renderingMode == 'dynamic':
            beamsDictU = getattr(self.beamline, 'beamsDictU', {})
            oesDict = getattr(self.beamline, 'oesDict', {})
            for eluuid, operations in list(
                    getattr(self.beamline, 'flowU', {}).items()):
                if not isinstance(operations, dict):
                    continue
                beamDict = beamsDictU.get(eluuid)
                tm = get_trans_matrix(eluuid)
                if beamDict is None or tm is None:
                    continue
                for kwargset in list(operations.values()):
                    if not isinstance(kwargset, dict) or\
                            'beam' not in kwargset:
                        continue

                    sources = raycing.beam_input_ids(kwargset['beam'])
                    p1 = None

                    if 'beamLocal1' in beamDict:
                        beamStart = beamDict.get('beamLocal1')
                        beamEnd = beamDict.get('beamGlobal')
                        p1 = beamCM(beamStart, tm)
                        p2 = beamCM(beamEnd)
                        if p1 is not None and p2 is not None:
                            tmpDist, cProjTmp = find_nearest_line(p1, p2)
                            if tmpDist is not None and tmpDist < dist:
                                oeLine = oesDict.get(eluuid)
                                if not oeLine:
                                    continue
                                oeobj = oeLine[0]
                                if not hasattr(oeobj, 'local_to_global'):
                                    continue
                                try:
                                    beamLocalCopy = rsources.Beam(
                                            copyFrom=beamStart)
                                    beamToExpose = oeobj.local_to_global(
                                            beamLocalCopy, returnBeam=True)
                                except Exception:
                                    continue
                                dist = tmpDist
                                bStartCenter = p1
                                bEndCenter = p2
                                cProj = cProjTmp

                    beamEnd = beamDict.get(
                            'beamLocal1', beamDict.get('beamLocal', None))
                    mapping = getattr(beamEnd, '_inputRayIndices', {})
                    for source in sources:
                        beamStart = beamsDictU.get(source, {}).get('beamGlobal')
                        pair = mapping.get(source)
                        if len(sources) > 1 and pair is None:
                            continue
                        startIndex, endIndex = pair or (slice(None), slice(None))
                        bStart0 = beamCM(beamStart, indices=startIndex)
                        bEnd0 = beamCM(beamEnd, tm, endIndex)
                        if bStart0 is None or bEnd0 is None:
                            continue
                        tmpDist, cProjTmp = find_nearest_line(bStart0, bEnd0)
                        if tmpDist is not None and tmpDist < dist:
                            dist = tmpDist
                            beamToExpose = (rsources.Beam(copyFrom=beamStart)
                                            .filter_by_index(startIndex)
                                            if pair is not None else beamStart)
                            bStartCenter = bStart0
                            bEndCenter = bEnd0
                            cProj = cProjTmp

            if cProj is not None:
                scrId = self.virtScreen.get('uuid')
                screenLine = oesDict.get(scrId)
                if not screenLine or beamToExpose is None:
                    return
                vScreenAxes = make_vscreen_axes(bStartCenter, bEndCenter)
                if vScreenAxes is None:
                    return
                screenX, screenY, screenZ = vScreenAxes
                screenObj = screenLine[0]
                oldCenter = copy.copy(screenObj.center)
                oldX = copy.copy(screenObj._xInit)
                oldZ = copy.copy(screenObj._zInit)
                screenObj.center = cProj
                screenObj.set_orientation(screenX, screenZ)
                screenX = normalized_vector(screenObj.x)
                screenY = normalized_vector(screenObj.y)
                screenZ = normalized_vector(screenObj.z)
                if screenX is None or screenY is None or screenZ is None:
                    screenObj.center = oldCenter
                    screenObj.set_orientation(oldX, oldZ)
                    return
                try:
                    exBeam = raycing.inspect.unwrap(screenObj.expose)(
                            screenObj,
                            beam=beamToExpose)
                except Exception:
                    screenObj.center = oldCenter
                    screenObj.set_orientation(oldX, oldZ)
                    return
                if hasattr(beamToExpose, 'iMax'):  # TODO: check
                    exBeam.iMax = beamToExpose.iMax
                else:
                    exBeam.iMax = getattr(self, 'iMax', 0)

                screenMesh = self.meshDict.get(scrId)
                if screenMesh is not None:
                    try:
                        screenMesh.update_transformation_matrix()
                    except Exception:
                        screenObj.center = oldCenter
                        screenObj.set_orientation(oldX, oldZ)
                        return

                self.virtScreen['center'] = cProj
                self.virtScreen['beamStart'] = bStartCenter
                self.virtScreen['beamEnd'] = bEndCenter
                self.virtScreen['beamPlane'] = screenX
                self.virtScreen['beamDirection'] = screenY
                self.oePropsUpdated.emit((scrId, 'center', cProj))
                self.oePropsUpdated.emit((scrId, 'x', screenObj.x))
                self.oePropsUpdated.emit((scrId, 'z', screenObj.z))
                self.beamline.beamsDictU[scrId] = {'beamLocal': exBeam}
                virtBeamTag = (scrId, 'beamLocal')
#                self.update_beam_footprint(beam=exBeam, beamTag=virtBeamTag)
                self.beamUpdated.emit(virtBeamTag)
                if virtBeamTag not in self.needBeamUpdate:
                    self.needBeamUpdate.append(virtBeamTag)
#                self.virtScreen.beamToExpose = beamStart0
#
#        if self.isVirtScreenNormal:
#            vsX = [self.virtScreen.beamToExpose.b[0],
#                   -self.virtScreen.beamToExpose.a[0], 0]
#            vsY = [self.virtScreen.beamToExpose.a[0],
#                   self.virtScreen.beamToExpose.b[0],
#                   self.virtScreen.beamToExpose.c[0]]
#            vsZ = np.cross(vsX/np.linalg.norm(vsX),
#                           vsY/np.linalg.norm(vsY))
#        else:
#            vsX = 'auto'
#            vsZ = 'auto'
#        self.virtScreen.set_orientation(vsX, vsZ)
#        try:
#            self.virtBeam = self.virtScreen.expose_global(
#                self.virtScreen.beamToExpose)
#        except:  # analysis:ignore
#            self.clearVScreen()

    def toggleVScreen(self):
        self.showVirtualScreen = not self.showVirtualScreen
        if self.showVirtualScreen:
            self.positionVScreen()
        self.glDraw()

    def clearVScreen(self):
        self.showVirtualScreen = False

    def switchVScreenTilt(self):
        self.isVirtScreenNormal = not self.isVirtScreenNormal
        self.positionVScreen()
        self.glDraw()

    def getPlanePoint(self, mX, mY, plane_pt, plane_n):
        def getProjRay():
            x_ndc = (2 * mX) / xView - 1
#            y_ndc = 1 - (2 * mY) / yView
            y_ndc = 2 * mY / yView - 1
            nearN = qt.QVector4D(x_ndc, y_ndc, -1.0, 1.0)
            farN = qt.QVector4D(x_ndc, y_ndc, 1.0, 1.0)

            mLoc = self.mMod * self.mModLocal
            vp = self.mProj * self.mView * mLoc
            inv, ok = vp.inverted()
            if not ok:
                return qt.QVector3D(), qt.QVector3D(0, 0, -1)

            nW4 = inv * nearN
            fW4 = inv * farN
            nW = qt.QVector3D(nW4.x()/nW4.w(), nW4.y()/nW4.w(),
                              nW4.z()/nW4.w())
            fW = qt.QVector3D(fW4.x()/fW4.w(), fW4.y()/fW4.w(),
                              fW4.z()/fW4.w())

            rd = (fW - nW).normalized()
            return (np.array([nW.x(), nW.y(), nW.z()]),
                    np.array([rd.x(), rd.y(), rd.z()]))

        xView = self.viewPortGL[2]
        yView = self.viewPortGL[3]

        r0, rd = getProjRay()
        denom = np.dot(rd, plane_n)
        if abs(denom) < 1e-6:
            return None
        t = np.dot(plane_pt - r0, plane_n) / denom
        return r0 + rd * t

    def mouseMoveEvent(self, mEvent):
        xView = self.viewPortGL[2]
        yView = self.viewPortGL[3]
        mouseX = mEvent.x()
        mouseY = yView - mEvent.y()
        self.makeCurrent()
        try:
            ctrlOn = bool(int(mEvent.modifiers()) & int(qt.Qt.ControlModifier))
            altOn = bool(int(mEvent.modifiers()) & int(qt.Qt.AltModifier))
            shiftOn = bool(int(mEvent.modifiers()) & int(qt.Qt.ShiftModifier))

            dx = mouseX - self.prevMPos[0]
            dy = mouseY - self.prevMPos[1]

            xs = 2 * dx / xView
            ys = 2 * dy / yView
            xsn = xs * np.tan(np.radians(60))
            ysn = ys * np.tan(np.radians(60))
            xm = xsn * self.cameraDistance / 3.5
            ym = ysn * self.cameraDistance / 3.5

            self.prevMPos[0] = mouseX
            self.prevMPos[1] = mouseY

            try:
                frameBufferGL = getattr(
                    self, 'frameBufferGL', self.viewPortGL)
                xScale = float(frameBufferGL[2]) / xView
                yScale = float(frameBufferGL[3]) / yView
                readX = int(frameBufferGL[0] + mouseX*xScale)
                readY = int(frameBufferGL[1] + mouseY*yScale) - 1
                outStencil = gl.glReadPixels(
                        readX, readY, 1, 1, gl.GL_STENCIL_INDEX,
                        gl.GL_UNSIGNED_INT)
            except OSError:
                return
            overOE = np.squeeze(np.array(outStencil))

            if mEvent.buttons() == qt.Qt.LeftButton:
                if mEvent.modifiers() == qt.Qt.NoModifier:
                    sensitivity = 120
                    self.rotations[0] -= sensitivity*self.aspect*xs
                    self.rotations[1] -= sensitivity*ys

                    if self.rotations[0] < -180:
                        self.rotations[0] += 360

                    if self.rotations[0] > 180:
                        self.rotations[0] -= 360

                    if self.rotations[1] >= 90:
                        self.rotations[1] = 90.

                    if self.rotations[1] <= -90:
                        self.rotations[1] = -90.

                    self.rotationUpdated.emit(self.rotations)

                elif shiftOn or (altOn and not ctrlOn):
                    az, el = self.rotations
                    mouse_h = np.array([-snsc(az, 45), snsc(az, -45), 0])
                    psgn = -snsc(el, 45)
                    mouse_v = np.array([psgn*snsc(az, -45), psgn*snsc(az, 45),
                                        snsc(el, -45)])
                    if altOn and not shiftOn:
                        depth = np.cross(mouse_h, mouse_v)
                        length = np.linalg.norm(depth)
                        depth_sign = -1 if el > 0 else 1
                        shifts = depth_sign * ym * depth / length if length else\
                            np.zeros(3)
                    else:
                        shifts = xm * mouse_h + ym * mouse_v

                    self.set_view_offsets(
                        tVec=self.tVec + shifts*self.maxLen/self.scaleVec,
                        redraw=False)

                elif ctrlOn and self.showVirtualScreen:
                    tPlane = self.virtScreen['beamStart']
                    nPlane = self.virtScreen['beamPlane']
                    if tPlane is not None and nPlane is not None:
                        pPlane = self.getPlanePoint(
                                mouseX, mouseY, tPlane, nPlane)
                    else:
                        pPlane = None
                    if pPlane is not None:
                        if self.virtScreen['offsetOn']:
                            self.virtScreen['offset'] =\
                                pPlane - self.virtScreen['center']
                            self.virtScreen['offsetOn'] = False
                        self.positionVScreen(
                                pPlane - self.virtScreen['offset'])

                self.glDraw()
            else:
                objuuid = self.selectableOEs.get(int(overOE))
                stage = self.beamline.stagesDict.get(objuuid)
                oeEntry = self.beamline.oesDict.get(objuuid)
                if stage is not None:
                    tooltip = str(stage.name)
                    if isinstance(stage, Stage):
                        tooltip += (f"\n{stage.axis}: {stage.position:.3f} "
                                    f"{stage.positionUnit}")
                    qt.QToolTip.showText(mEvent.globalPos(), tooltip, self)
                elif oeEntry is not None:
                    oe = oeEntry[0]
                    try:
                        oePitchStr = np.degrees(
                            oe.pitch + (oe.bragg if hasattr(oe, 'bragg')
                                        else 0)) if hasattr(oe, 'pitch') else 0
                    except TypeError:
                        oePitchStr = 0

                    try:
                        tooltipStr = "{0}\n[x, y, z]: [{1:.3f}, {2:.3f}, {3:.3f}]mm\n[p, r, y]: ({4:.3f}, {5:.3f}, {6:.3f})\u00B0".format(
                                oe.name, *oe.center,
                                oePitchStr,
                                np.degrees(oe.roll+oe.positionRoll)
                                if is_oe(oe) else 0,
                                np.degrees(oe.yaw)
                                if hasattr(oe, 'yaw') else 0)
                    except ValueError:
                        tooltipStr = str(oe.name)
                    qt.QToolTip.showText(mEvent.globalPos(), tooltipStr, self)
                else:
                    qt.QToolTip.hideText()
                if overOE != self.selectedOE:
                    self.selectedOE = int(overOE)
                    self.glDraw()
        finally:
            self.doneCurrent()

    def highlightOE(self, objid=None):
        self.selectedOE = next(
            (number for number, owner in self.selectableOEs.items()
             if owner == objid), 0)
        self.glDraw()

    def mouseDoubleClickEvent(self, mdcevent):
        objuuid = self.selectableOEs.get(self.selectedOE)
        if objuuid is not None:
            self.openElViewer.emit(objuuid)

    def mousePressEvent(self, mpevent):
        mouseX = mpevent.x()
        mouseY = self.viewPortGL[3] - mpevent.y()

        if mpevent.button() == qt.Qt.LeftButton:
            self.prevMPos[:] = [mouseX, mouseY]

        ctrlOn = bool(int(mpevent.modifiers()) & int(qt.Qt.ControlModifier))
        self.virtScreen['offsetOn'] = ctrlOn
        super().mousePressEvent(mpevent)

    def wheelEvent(self, wEvent):
        ctrlOn = bool(int(wEvent.modifiers()) & int(qt.Qt.ControlModifier))
        altOn = bool(int(wEvent.modifiers()) & int(qt.Qt.AltModifier))
        tpad = False

        if qt.QtName == "PyQt4":
            deltaA = wEvent.delta()
        else:
            deltaA = wEvent.angleDelta().y() + wEvent.angleDelta().x()
            tpad = wEvent.pixelDelta().y() > 0

        if deltaA > 0:
            if altOn:
                scrId = self.virtScreen['uuid']
                scrLine = self.beamline.oesDict.get(scrId)
                if scrLine is not None:
                    scrObj = scrLine[0]
                    self.vScreenManualSize = True
                    scrObj.limPhysX *= 1.1
                    scrObj.limPhysY *= 1.1
                if scrId not in self.needMeshUpdate:
                    self.needMeshUpdate.append(scrId)
            elif ctrlOn and not tpad:
                self.cameraDistance *= 0.9
            else:
                self.scaleVec *= 1.1
        else:
            if altOn:
                scrId = self.virtScreen['uuid']
                scrLine = self.beamline.oesDict.get(scrId)
                if scrLine is not None:
                    scrObj = scrLine[0]
                    self.vScreenManualSize = True
                    scrObj.limPhysX *= 0.9
                    scrObj.limPhysY *= 0.9
                self.needMeshUpdate.append(scrId)  # TODO: check for duplicates
            elif ctrlOn and not tpad:
                self.cameraDistance *= 1.1
            else:
                self.scaleVec *= 0.9

        if ctrlOn:
            self.orthoScale = 2.0 * self.cameraDistance * np.tan(
                np.radians(self.cameraAngle*0.5))
            self.updateQuats()
        else:
            self.scaleUpdated.emit(self.scaleVec)

        self.update_coord_grid()
        self.glDraw()

    def set_view_offsets(self, *, tVec=None, coordOffset=None, redraw=True):
        """Set offsets in the current view coordinate frame, in mm."""
        updates = {}
        for name, value in (('tVec', tVec),
                            ('coordOffset', coordOffset)):
            if value is None:
                continue
            try:
                value = np.asarray(value, dtype=float)
            except (TypeError, ValueError, OverflowError):
                return False
            if value.shape != (3,) or not np.all(np.isfinite(value)):
                return False
            with np.errstate(over='ignore', invalid='ignore'):
                value = value.astype(np.float32)
            if not np.all(np.isfinite(value)):
                return False
            updates[name] = value.copy()

        if not updates:
            return True
        for name, value in updates.items():
            setattr(self, name, value)

        self.update_coord_grid()
        self.offsetsUpdated.emit()
        if redraw:
            self.glDraw()
        return True

    def glDraw(self):
        self.update()

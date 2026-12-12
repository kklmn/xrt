# -*- coding: utf-8 -*-

import time
import logging
import queue

from ._sets_units import (
    derivedArgSet, renderOnlyArgSet, compoundArgs, diagnosticArgs)
from ._flow_utils import parametrize, format_energy_input, beam_input_ids
from .singletons import is_sequence

from .beamline import BeamLine, _DEBUG_
from .stages import update_stage


logger = logging.getLogger(__name__)


DEFAULT_OUTPUT_POLICY = {
    'beams': True,
    'histograms': True,
    'auto_properties': True,
    'footprints': True,
    'diagnostics': True,
    'progress': True,
    'epics_readbacks': False,
}


def propagationProcess(q_in, q_out, with_epics_histograms=False,
                       output_policy=None):
    handler = MessageHandler(with_epics_histograms=with_epics_histograms,
                             output_policy=output_policy)
    repeats = 0
    while True:
        try:
            message = q_in.get_nowait()
#            print("MH", message)
        except queue.Empty:
            pass
        else:
            try:
                reply = handler.process_message(message)
                if reply is not None:
                    q_out.put(reply)
            except Exception as e:
                if _DEBUG_:
                    raise
                print("Propagation command failed:", message.get("command"), e)
                handler.needUpdate = False
                handler.stop = True
                q_out.put({"error": str(e)})
#            time.sleep(0.1)
        if handler.exit:
            break

        if handler.stop:
            time.sleep(0.01)
#            continue
        elif handler.needUpdate:
            if handler.mode != 'scan':
                handler.bl.autoAlignEnabled = (
                    handler.mode != 'accumulate' or repeats == 0)
            started = True if handler.startEl is None else False
            flowLen = len(handler.bl.flowU)
            flowCounter = 0
            propagationFailed = False

            for oeid, meth in handler.bl.flowU.items():
                if not started:  # Skip until the modified element
                    if handler.startEl == oeid:
                        started = True
                    else:
                        continue
                oeLine = handler.bl.oesDict.get(oeid)
                if oeLine is None:
                    print("Cannot find element", oeid)
                    continue
                else:
                    oe = oeLine[0]

                for func, fkwargs in meth.items():
                    if handler.output_policy.get('progress'):
                        q_out.put({
                            "status": 0,
                            "progress": flowCounter / flowLen,
                            "element_code": oeLine[-1],
                            "sender_name": oe.name,
                            "method": func,
                            "finished": False,
                        })
                    try:
                        method = getattr(oe, func)
                        call_kwargs = handler.prepare_method_kwargs(fkwargs)
                        method(**call_kwargs)
                    except Exception as e:
                        if _DEBUG_:
                            raise
                        print("Propagation failed:", oe.name, func, e)
                        q_out.put({"error": f"{oe.name}.{func}: {e}"})
                        propagationFailed = True
                        break
                    flowCounter += 1
                    if handler.output_policy.get('progress'):
                        q_out.put({
                            "status": 0,
                            "progress": flowCounter / flowLen,
                            "element_code": oeLine[-1],
                            "sender_name": oe.name,
                            "method": func,
                            "finished": True,
                        })
                    if handler.output_policy.get('auto_properties'):
                        autoAttrs = derivedArgSet
                    else:
                        autoAttrs = ()

                    for autoAttr in autoAttrs:
                        # 'center', 'pitch', 'bragg', 'R', 'r', 'Rm', 'Rs'
                        if (hasattr(oe, f'_{autoAttr}') and hasattr(
                                oe, f'_{autoAttr}Val')):
                            if True:  # getattr(oe, f'_{autoAttr}') != getattr(
                                # oe, f'_{autoAttr}Val'):
                                msg_autopos_update = {
                                        'pos_attr': autoAttr,
                                        'pos_value': getattr(
                                                oe, autoAttr, None),
                                        'sender_name': oe.name,
                                        'sender_id': oe.uuid,
                                        'status': 0}
                                q_out.put(msg_autopos_update)

                    if handler.output_policy.get('footprints'):
                        for autoAttr in ['footprint']:
                            if (hasattr(oe, autoAttr) and len(
                                    getattr(oe, autoAttr)) > 0):
                                msg_autopos_update = {
                                        'pos_attr': autoAttr,
                                        'pos_value': getattr(
                                                oe, autoAttr, None),
                                        'sender_name': oe.name,
                                        'sender_id': oe.uuid,
                                        'status': 0}
                                q_out.put(msg_autopos_update)

                    if handler.output_policy.get('diagnostics'):
                        for diagAttrName in diagnosticArgs:
                            if hasattr(oe, diagAttrName):
                                diagAttrValue = getattr(
                                    oe, diagAttrName, None)
                                if diagAttrValue is not None:
                                    msg_diagparam_update = {
                                            'diag_attr': diagAttrName,
                                            'diag_value': diagAttrValue,
                                            'sender_name': oe.name,
                                            'sender_id': oe.uuid,
                                            'status': 0}
                                    q_out.put(msg_diagparam_update)

                    if handler.output_policy.get('beams'):
                        msg_beam = {'beam': handler.bl.beamsDictU[oe.uuid],
                                    'sender_name': oe.name,
                                    'sender_id': oe.uuid,
                                    'status': 0}
                        q_out.put(msg_beam)
                    # TODO: histDict
                    if handler.output_policy.get('histograms') and\
                            hasattr(oe, 'expose') and hasattr(oe, 'image'):
                        msg_hist = {'histogram': oe.image,
                                    'sender_name': oe.name,
                                    'sender_id': oeid,
                                    'status': 0}
                        q_out.put(msg_hist)
                if propagationFailed:
                    break

            if propagationFailed:
                handler.needUpdate = False
                handler.startEl = None
                handler.stop = True
                continue

            handler.bl.forceAlign = False
            q_out.put({"status": 0, "repeat": repeats})
            handler.needUpdate = False
            handler.startEl = None
            time.sleep(0.01)

#            handler.stop = True
            repeats += 1
        else:
            time.sleep(0.1)


class MessageHandler:
    def __init__(self, bl=None, with_epics_histograms=False,
                 output_policy=None):
        self.bl = bl
        self.stop = True
        self.needUpdate = False
        self.autoUpdate = True
        self.mode = 'update'
        self.startEl = None
        self.exit = False
        self.with_epics_histograms = with_epics_histograms
        self.output_policy = DEFAULT_OUTPUT_POLICY.copy()
        if output_policy is not None:
            self.output_policy.update(output_policy)

    def prepare_method_kwargs(self, kwargs):
        if not self.with_epics_histograms or 'withHistogram' not in kwargs:
            return kwargs

        kwargs = kwargs.copy()
        kwargs['withHistogram'] = True
        return kwargs

    def _compound_value(self, element, arg, field, value):
        if field == 'energy':
            return format_energy_input(value)
        if arg == 'blades':
            blades = dict(getattr(element, 'blades', {}) or {})
            blades[field] = value
            return blades

        argIn = getattr(element, f'_{arg}', None)
        arrayValue = getattr(element, arg, None) if argIn is None else argIn

        if isinstance(arrayValue, dict):
            arrayValue = dict(arrayValue)
            arrayValue[field] = value
            return arrayValue
        if hasattr(arrayValue, 'tolist'):
            arrayValue = arrayValue.tolist()
        elif isinstance(arrayValue, (tuple, list)):
            arrayValue = list(arrayValue)

        for fList in compoundArgs.values():
            if field in fList:
                index = fList.index(field)
                if arg.startswith(('limPhys', 'limOpt')) and\
                        is_sequence(arrayValue[index]):
                    cs = getattr(element, 'curSurface', 0)
                    surfaceValues = list(arrayValue[index])
                    surfaceValues[cs] = value
                    arrayValue[index] = surfaceValues
                else:
                    arrayValue[index] = value
                return arrayValue
        return value

    def handle_create(self, message):
        objuuid = message.get("uuid")

        object_type = message.get("object_type")
        kwargs = message.get("kwargs", {})

        if object_type == 'beamline':
            self.bl = BeamLine()
            self.bl.deserialize(kwargs)
            self.bl.flowSource = 'Qook'
        elif object_type == 'oe':
            self.bl.init_oe_from_json(kwargs)
        elif object_type == 'mat':
            self.bl.init_material_from_json(objuuid, kwargs)
        elif object_type == 'fe':
            self.bl.init_fe_from_json(objuuid, kwargs)
        elif object_type == 'stage':
            try:
                self.bl.init_stage_from_json(objuuid, kwargs)
            except (AttributeError, ImportError, KeyError, TypeError,
                    ValueError, OverflowError) as error:
                logger.warning('Stage %s could not be created: %s', objuuid, error)

        if self.autoUpdate:
            if object_type in ['oe']:
                self.needUpdate = True
                self.startEl = objuuid

    def _epics_readback_message(self, elements, demand_uuid=None):
        from .epics.records import MOTOR_FIELDS, POSE_FIELDS
        from .stages import Stage

        readbacks = []
        motor_attrs = tuple(dict.fromkeys(attr for _, attr, _, _ in MOTOR_FIELDS))
        for uuid, element in elements:
            if isinstance(element, Stage):
                values = {attr: getattr(element, attr) for attr in motor_attrs}
                readbacks.append((
                    uuid, 'stage_motor',
                    (element.positionUnit, values, uuid == demand_uuid)))
            if getattr(element, 'mount', None) is not None:
                for attr in POSE_FIELDS:
                    value = getattr(element, attr, None)
                    if value is not None:
                        readbacks.append((uuid, attr, value))
        return {
            'epics_readbacks': readbacks,
            'will_propagate': self.needUpdate and not self.stop,
        }

    def handle_modify(self, message):
#        print(message)
        objuuid = message.get("uuid")
        object_type = message.get("object_type")
        kwargs = message.get("kwargs", {})
        modified_kwargs = kwargs.copy()
        if object_type == 'oe':
            eLine = self.bl.oesDict.get(objuuid)

            if eLine is not None:
                element = eLine[0]
                for key, value in kwargs.items():
                    if isinstance(value, str):
                        if key == 'mount':
                            value = None if value == 'None' else value
                        else:
                            value = parametrize(value)
                    args = key.split('.')
                    arg = args[0]
                    if len(args) > 1:
                        field = args[-1]
                        value = self._compound_value(
                            element, arg, field, value)

                    setattr(element, arg, value)
                    if arg == 'name':
                        for oeName, elId in list(
                                self.bl.oenamesToUUIDs.items()):
                            if elId == objuuid:
                                del self.bl.oenamesToUUIDs[oeName]
                        self.bl.oenamesToUUIDs[str(element.name)] = objuuid
                    if (arg.lower().startswith('center') or
                            arg in ('mount', 'mountOffset')):
                        self.bl.sort_flow()

                if self.autoUpdate:
                    self.needUpdate = True
                    if len(kwargs) == 1 and (kwargs.keys() & renderOnlyArgSet):
                        self.needUpdate = False
                if hasattr(element, 'propagate') and \
                        objuuid in self.bl.flowU:
                    kwargs = list(self.bl.flowU[objuuid].values())[0]
                    sources = beam_input_ids(kwargs.get('beam'))
                    modifiedEl = next((eid for eid in self.bl.flowU
                                       if eid in sources), objuuid)
                else:
                    modifiedEl = objuuid

                if not (len(modified_kwargs) == 1 and
                        (modified_kwargs.keys() & renderOnlyArgSet)):
                    self._set_start_element(modifiedEl)
                if (self.output_policy.get('epics_readbacks') and
                        getattr(element, 'mount', None) is not None and
                        modified_kwargs.keys() & {
                            'mount', 'mountOffset', 'positionRoll',
                            'rotationSequence'}):
                    return self._epics_readback_message(((objuuid, element),))
        elif object_type == 'stage':
            stage = self.bl.stagesDict.get(objuuid)
            if stage is None:
                return
            update_stage(stage, kwargs)

            if kwargs.keys() - renderOnlyArgSet - {'uuid', 'bl'}:
                affected = self.bl.iter_stage_dependents(stage)
                self._restart_from_dependents(affected)
                if self.output_policy.get('epics_readbacks'):
                    elements = [(objuuid, stage)]
                    elements.extend(self.bl.iter_stage_dependents(
                        stage, include_stages=True))
                    demand_uuid = objuuid if message.get('sync_demand') else None
                    return self._epics_readback_message(elements, demand_uuid)
        elif object_type == 'mat':
            # element = self.bl.materialsDict.get(objuuid)
            # We reinstantiate the material object instead of updating. Single-
            # property update not supported yet for materials.
            # object will use the same uuid

#            if objuuid in self.bl.materialsDict:
#                del self.bl.materialsDict[objuuid]
#            self.bl.init_material_from_json(objuuid, kwargs)
#
            matObj = self.bl.materialsDict.get(objuuid)
            if matObj is not None:
                for key, value in kwargs.items():
                    setattr(matObj, key, value)
                    if key == 'name':
                        for matName, matId in list(
                                self.bl.matnamesToUUIDs.items()):
                            if matId == objuuid:
                                del self.bl.matnamesToUUIDs[matName]
                        self.bl.matnamesToUUIDs[str(matObj.name)] = objuuid

            if not kwargs.keys() - {'name'}:
                return

            direct = dict(self._iter_material_oes(objuuid))
            affected = dict(self.bl.iter_crystal_dependents(
                objuuid, include_mounted=True))
            self._restart_from_dependents({**direct, **affected}.items())
            if affected and self.output_policy.get('epics_readbacks'):
                return self._epics_readback_message(affected.items())
        elif object_type == 'fe':
            self.startEl = None
            feObj = self.bl.fesDict.get(objuuid)
            if feObj is not None:
                for key, value in kwargs.items():
                    args = key.split('.')
                    arg = args[0]
                    if len(args) > 1:
                        field = args[-1]
                        value = self._compound_value(
                            feObj, arg, field, value)

                    setattr(feObj, arg, value)
                    if arg == 'name':
                        for feName, feId in list(
                                self.bl.fenamesToUUIDs.items()):
                            if feId == objuuid:
                                del self.bl.fenamesToUUIDs[feName]
                        self.bl.fenamesToUUIDs[str(feObj.name)] = objuuid

            for oeid, oeLine in self.bl.oesDict.items():
                oeObj = oeLine[0]
                for prop in ["_figureError"]:
                    try:
                        if self.bl._ref_contains(
                                getattr(oeObj, prop, None),
                                'figureError', objuuid):
                            self.startEl = oeid
                            break
                    except AttributeError:
                        pass

            if self.autoUpdate and self.startEl is not None:
                self.needUpdate = True

    def handle_flow(self, message):
        oeuuid = message.get('uuid')
        kwargs = message.get('kwargs')
        previous = {
            source for params in self.bl.flowU.get(oeuuid, {}).values()
            for source in beam_input_ids(params.get('beam'))}
        self.bl.update_flow_from_json(oeuuid, kwargs)
        if self.autoUpdate:
            self.bl.sort_flow()
            self.needUpdate = True
            current = {
                source for params in self.bl.flowU.get(oeuuid, {}).values()
                for source in beam_input_ids(params.get('beam'))}
            affected = previous.symmetric_difference(current) | {oeuuid}
            self.startEl = next((eid for eid in self.bl.flowU
                                 if eid in affected), oeuuid)

    def handle_delete(self, message):
        objuuid = message.get("uuid")
        object_type = message.get("object_type")
        if object_type == "oe":
            flowIds = list(self.bl.flowU)
            try:
                nextEl = flowIds[flowIds.index(objuuid) + 1]
            except (ValueError, IndexError):
                nextEl = None
            self.bl.delete_oe_by_id(objuuid)
            if self.autoUpdate and nextEl is not None:
                self.needUpdate = True
                self.startEl = nextEl
        elif object_type == "mat":
            direct = dict(self._iter_material_oes(objuuid))
            affected = self.bl.delete_mat_by_id(objuuid)
            self._restart_from_dependents({**direct, **affected}.items())
            if affected and self.output_policy.get('epics_readbacks'):
                return self._epics_readback_message(affected.items())
        elif object_type == "fe":
            self.startEl = None
            for oeid, oeLine in self.bl.oesDict.items():
                oeObj = oeLine[0]
                for prop in ["_figureError"]:
                    try:
                        if self.bl._ref_contains(
                                getattr(oeObj, prop, None),
                                'figureError', objuuid):
                            self.startEl = oeid
                            break
                    except AttributeError:
                        pass
            self.bl.delete_fe_by_id(objuuid)

            if self.autoUpdate and self.startEl is not None:
                self.needUpdate = True

        elif object_type == 'stage':
            affected = self.bl.delete_stage_by_id(objuuid)
            self._restart_from_dependents(affected)

    def handle_start(self, message):
        print("Starting processing loop.")
        self.stop = False
        self.startEl = None
        if message.get('run', True):
            self.needUpdate = True

    def handle_exit(self, message):
        print("Exiting.")
        self.exit = True

    def handle_run_once(self, message):
        print("Starting processing loop.")
        self.stop = False
        self.needUpdate = True
        self.mode = message.get('mode', 'update')
        if self.mode == 'scan':
            self.bl.autoAlignEnabled = bool(message.get('auto_align', True))
        if self.mode == 'accumulate':
            self.startEl = None
        startEl = message.get('start_el')
        if startEl is not None:
            self.startEl = startEl

    def handle_auto_update(self, message):
        # print("Starting processing loop.")
        kwargs = message.get('kwargs') or {}
        auto_update = kwargs.get('value')
        clear_beams = kwargs.get('clear_beams')

        if bool(auto_update):
            if clear_beams and self.bl is not None:
                for beamDict in self.bl.beamsDictU.values():
                    for beamKey in beamDict:
                        beamDict[beamKey] = None
            self.needUpdate = True
            self.startEl = None

        self.autoUpdate = bool(auto_update)

    def handle_stop(self, message):
        print("Stopping processing loop.")
        self.stop = True

    def _iter_material_oes(self, matid):
        for oeid, (element, *_) in self.bl.oesDict.items():
            for prop in ('_material', '_material2'):
                try:
                    if self.bl._ref_contains(
                            getattr(element, prop, None), 'material', matid):
                        yield oeid, element
                        break
                except AttributeError:
                    pass

    def _restart_from_dependents(self, affected):
        affected = list(affected)
        if not affected:
            return
        self.bl.sort_flow()
        for oeid, element in affected:
            if oeid not in self.bl.flowU:
                continue
            if hasattr(element, 'propagate'):
                # Apertures can mark the upstream rays lost in place.
                args = next(iter(self.bl.flowU[oeid].values()), {})
                oeid = args.get('beam', oeid)
            self._set_start_element(oeid)
        if self.autoUpdate and self.startEl is not None:
            self.needUpdate = True

    def _set_start_element(self, oeid):
        keys = list(self.bl.flowU.keys())
        if oeid not in keys:
            return
        if self.startEl is None or self.startEl not in keys:
            self.startEl = oeid
        elif keys.index(oeid) < keys.index(self.startEl):
            self.startEl = oeid

    def process_message(self, message):
        # Build a dispatch dictionary mapping commands to methods.
        command_handlers = {
            "create": self.handle_create,
            "modify": self.handle_modify,
            "delete": self.handle_delete,
            "start": self.handle_start,
            "stop": self.handle_stop,
            "exit": self.handle_exit,
            "flow": self.handle_flow,
            "run_once": self.handle_run_once,
            "auto_update": self.handle_auto_update,
        }

        command = message.get("command")
        handler = command_handlers.get(command)
        if handler:
            if command in ('create', 'modify', 'delete', 'flow', 'auto_update',
                           'start'):
                self.mode = 'update'
            # print(message)
            return handler(message)
        else:
            print(f"Unknown command: {command}")

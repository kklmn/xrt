# -*- coding: utf-8 -*-

import sys
import time
import warnings
# import os
import numpy as np
# from itertools import compress
from collections import OrderedDict
from contextlib import contextmanager
from functools import wraps
import re
import inspect
import ast
import uuid
import importlib

from matplotlib.colors import hsv_to_rgb
if sys.version_info < (3, 1):
    from inspect import getargspec
else:
    from inspect import getfullargspec as getargspec

from .singletons import is_sequence
from ._sets_units import (
    allBeamFields, orientationArgSet, shapeArgSet, derivedArgSet,
    calculatedArgSet,
    renderOnlyArgSet, compoundArgs, dependentArgGroups, diagnosticArgs,
    allUnitsAng,
    allUnitsAngStr, allUnitsLen, allUnitsLenStr, allUnitsEnergy,
    allUnitsEnergyStr, allUnitsEmittance, allUnitsEmittanceStr,
    allUnitsCurrent, allUnitsCurrentStr, lengthUnitParams)

basestring = (str, bytes)
_ENERGY_UNIT_RE = re.compile(
    r'^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*'
    r'(meV|keV|MeV|GeV|eV)\s*$')

safe_globals = {
    'np': np,
    '__builtins__': {}  # Disable built-in functions
}


def _class_from_string(objStr):
    moduleName, className = str(objStr).rsplit('.', 1)
    module = importlib.import_module(moduleName)
    return getattr(module, className)


def get_argument_editor_hint(objRef, argName):
    if objRef is None:
        return None
    if argName == 'mountOffset':
        from .stages import Pose
        defaults = Pose().as_dict()
        return {
            'editor': 'dict',
            'title': 'Mount offset',
            'fixedKeys': tuple(defaults),
            'fieldDefaults': defaults,
            'fieldInputTypes': {
                'center': 'sequence:float',
                'pitch': 'angle',
                'roll': 'angle',
                'yaw': 'angle',
                },
            'valueHint': {'type': 'parameter'},
            'validator': Pose,
            'preserveNone': True,
            }
    try:
        if isinstance(objRef, str):
            objRef = _class_from_string(objRef)
        defaults = getattr(objRef, '_renderOptionDefaults', None)
        if argName == 'renderOptions' and defaults is not None:
            return {
                'editor': 'dict',
                'title': 'Rendering options',
                'fixedKeys': tuple(defaults),
                'fieldDefaults': defaults,
                'fieldInputTypes': {key: ('float', 'None') for key in defaults
                                    if key not in ('color', 'style')},
                'fieldChoices': ({'style': ('None', 'mask', 'blades')}
                                 if 'style' in defaults else {}),
                'valueHint': {'type': 'parameter'},
                'renderOptions': True,
                'default': {},
                }
        hintFunc = getattr(objRef, 'get_argument_editor_hint', None)
        if hintFunc is None:
            return None
        hint = hintFunc(argName)
    except Exception:
        return None
    return hint if isinstance(hint, dict) else None


def get_dependent_arg_values(obj, changedArgs):
    """Return authoritative values coupled to the changed arguments."""
    if isinstance(changedArgs, basestring):
        changedArgs = (changedArgs,)
    changedArgs = set(changedArgs)
    dependentNames = []
    for group in dependentArgGroups:
        if changedArgs.intersection(group):
            for argName in group:
                if argName not in dependentNames:
                    dependentNames.append(argName)
    values = OrderedDict()
    for argName in dependentNames:
        try:
            values[argName] = getattr(obj, argName)
        except AttributeError:
            pass
    return values


class NameAsString(ast.NodeTransformer):
    """Replace unknown names with string literals."""
    def __init__(self, allowed_names):
        self.allowed_names = allowed_names

    def visit_Name(self, node):
        if node.id in self.allowed_names:
            return node
        return ast.Constant(node.id)


def normalize_mu(value):
    """Normalize Greek mu to U+00B5 micro sign in a string."""
    if isinstance(value, str):
        return value.replace('\u03bc', '\u00b5')
    return value


def auto_units_angle(angle, defaultFactor=1., aliases=None):
    if isinstance(angle, basestring):
        angle = normalize_mu(angle)
        angleText = angle.strip()
        angleLow = angleText.lower()
        if aliases is not None:
            for alias, aliasValue in aliases.items():
                if angleLow.startswith(alias):
                    return aliasValue
        if len(re.findall("auto", angle)) > 0:
            return angle
        unitText = angleText.replace('\u00b5rad', 'urad')
        unitText = re.sub(r'degrees?$', 'deg', unitText)
        unitText = re.sub(r'radians?$', 'rad', unitText)
        for unit in sorted(allUnitsAng, key=len, reverse=True):
            if unitText.endswith(unit):
                magnitude = unitText[:-len(unit)].strip()
                return float(magnitude) * allUnitsAng[unit]
        try:
            return float(angleText) * defaultFactor
        except ValueError:
            print("Could not identify the units")
            return angle
    elif angle is None or isinstance(angle, (list, tuple)):
        return angle
    else:
        return angle * defaultFactor


def parse_energy_string(value):
    if not isinstance(value, basestring):
        return None

    match = _ENERGY_UNIT_RE.match(value.strip())
    if match is None:
        return None

    magnitude, unit = match.groups()
    return float(magnitude) * allUnitsEnergy[unit]


def auto_units_angle_with_energy(angle):
    if isinstance(angle, basestring):
        angle = angle.strip()
        if ('auto' in angle.lower()) or (parse_energy_string(angle) is not None):
            return angle
    return auto_units_angle(angle)


def is_auto_align_value(value):
    return isinstance(value, (basestring, list, tuple))


def get_auto_align_energy(value):
    if isinstance(value, (list, tuple)):
        return float(value[-1])
    return parse_energy_string(value)


def format_energy_input(value):
    return f"{float(value):g} eV"


def warn_deprecated_list_auto_align(param_name):
    warnings.warn(
        "Using {0}=[energy] for automatic alignment is deprecated and will "
        "be removed in future versions. Use {0}='8000 eV' or {0}='auto' "
        "instead.".format(param_name),
        FutureWarning,
        stacklevel=3)


def append_to_flow(meth, bOut, frame):
    oe = meth.__self__
    if oe.bl is None:
        return
    if oe.bl.flowSource != 'legacy':
        return
    argValues = inspect.getargvalues(frame)
    fdoc = re.findall(r"Returned values:.*", meth.__doc__)
    if fdoc:
        fdoc = fdoc[0].replace("Returned values: ", '').split(',')
        if 'needNewGlobal' in argValues.args[1:]:
            if argValues.locals['needNewGlobal']:
                fdoc.insert(0, 'beamGlobal')

    kwArgsIn = OrderedDict()
    kwArgsOut = OrderedDict()
    for arg in argValues.args[1:]:
        if str(arg) == 'beam':
            beam = argValues.locals[arg]
            if oe.bl._layoutLoaded:
                # Shared layout inputs may be temporary copies. prepare_flow
                # resolves names by the identity of the stored output beam.
                parent = getattr(beam, 'parentId', None)
                beam = oe.bl.beamsDictU.get(parent, {}).get('beamGlobal', beam)
            kwArgsIn[arg] = id(beam)
        else:
            kwArgsIn[arg] = argValues.locals[arg]

    for outstr, outbm in zip(list(fdoc), bOut):
        kwArgsOut[outstr.strip()] = id(outbm)

    oe.bl.flow.append([oe.uuid, meth.__func__, kwArgsIn, kwArgsOut])


def beam_input_ids(value):
    if isinstance(value, str) and value.startswith(('[', '(')):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
    if isinstance(value, (list, tuple)):
        return tuple(item for item in value if item not in (None, 'None'))
    return () if value in (None, 'None') else (value,)


def append_to_flow_decorator(func):
    @wraps(func)
    def wrapper(self, *args, **kwargsIn):
        methStr = func.__name__

        sig = inspect.signature(func)
        # Older screen layouts may contain this now detector-only option.
        if ('withHistogram' in kwargsIn and
                'withHistogram' not in sig.parameters and
                not any(p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values())):
            kwargsIn.pop('withHistogram')
        bound_args = sig.bind(self, *args, **kwargsIn)
        bound_args.apply_defaults()

        kwargs = {k: v for k, v in bound_args.arguments.items() if k != 'self'}

        beamIn = None
        if 'beam' in kwargs:
            beamIn = 'beam'
#        elif 'wave' in kwargs:
#            beamIn = 'wave'
        elif 'accuBeam' in kwargs:
            beamIn = 'accuBeam'

        toGlobal = kwargs.get('toGlobal', True)
        bl = getattr(self, 'bl', None)
        resolve = bl is not None and not bl.flowSource.endswith('refract')
        beamId = None
        inputIndices = None
        sharedInput = False
        inPlaceAperture = (methStr == 'propagate' and
                           'needNewGlobal' in kwargs and
                           not kwargs['needNewGlobal'])

        if beamIn:
            beamArg = kwargs[beamIn]
            beamType = 'beamGlobal' if toGlobal else 'beamLocal'
            multiple = isinstance(beamArg, (list, tuple))
            inputs = beamArg if multiple else (beamArg,)
            beams = []
            parentIds = []
            for item in inputs:
                if resolve and is_valid_uuid(item):
                    parentIds.append(item)
                    beams.append(bl.beamsDictU.get(item, {}).get(beamType))
                else:
                    parentIds.append(getattr(item, 'parentId', None))
                    beams.append(item)
            if multiple and not all(i is None for i in parentIds):
                beamId = list(parentIds)
            elif not multiple:
                beamId = parentIds[0]
            beam = None
            if beams and all(item is not None for item in beams):
                if len(beams) > 1:
                    from .sources.beams import merge_beams
                    beam, mapping = merge_beams(beams)
                    inputIndices = dict(zip(parentIds, mapping))
                else:
                    beam = beams[0]
                    if resolve and is_valid_uuid(inputs[0]):
                        users = sum(parentIds[0] in beam_input_ids(
                            operation.get('beam'))
                            for operations in bl.flowU.values()
                            for operation in operations.values())
                        sharedInput = users > 1
                        if sharedInput and not inPlaceAperture:
                            from .sources.beams import Beam
                            beam = Beam(copyFrom=beam)
            kwargs[beamIn] = beam
            if resolve and beam is not None and methStr != 'shine':
                if bl.flowSource == 'Qook' and (
                        inputIndices is not None or sharedInput or
                        (methStr == 'propagate' and kwargs.get('needNewGlobal'))):
                    # Qook's representative ray is for alignment only when
                    # the propagated indices carry physical ray identities.
                    from .sources.beams import Beam
                    if len(beam.state):
                        bl.auto_align(self, Beam(copyFrom=beam))
                else:
                    bl.auto_align(self, beam)

            if kwargs[beamIn] is None and methStr not in ['shine',
                                                          'prepare_wave']:
                beamStore = getattr(
                    getattr(self, 'bl', None), 'beamsDictU', None)
                beamOut = {} if beamStore is None else beamStore.get(
                    self.uuid, {})
                if not beamOut:
                    if methStr == 'propagate' and kwargs.get('needNewGlobal'):
                        beamOut = {'beamGlobal': None, 'beamLocal': None}
                    elif methStr in ['propagate', 'expose']:
                        beamOut = {'beamLocal': None}
                    elif methStr in ['double_reflect', 'double_refract',
                                     'multiple_refract']:
                        beamOut = {'beamGlobal': None,
                                   'beamLocal1': None,
                                   'beamLocal2': None}
                    else:
                        beamOut = {'beamGlobal': None, 'beamLocal': None}
                    if beamStore is not None:
                        beamStore[self.uuid] = beamOut
                for beamKey in beamOut:
                    beamOut[beamKey] = None

                outCount = len(beamOut)
                return (None,) * outCount if outCount > 1 else None
        if hasattr(self, 'get_orientation'):
            self.get_orientation()

        result = func(self, **kwargs)

        if hasattr(self, 'bl') and self.bl is not None:
            for output in result if isinstance(result, tuple) else (result,):
                if (inputIndices is not None and
                        len(output.state) == len(beam.state)):
                    output._inputRayIndices = inputIndices
                elif hasattr(output, '_inputRayIndices'):
                    del output._inputRayIndices
            if isinstance(result, tuple):
                for a in result:
                    a.parentId = self.uuid
                if len(result) > 2:
                    result[0].parentId = self.uuid
                    if self.bl.flowSource.endswith('refract'):
                        ret_dict = {}
                    else:
                        ret_dict = {'beamGlobal': result[0],
                                    'beamLocal1': result[1],
                                    'beamLocal2': result[2]}
                else:
                    ret_dict = {'beamGlobal': result[0],
                                'beamLocal': result[1]}
            else:
                result.parentId = self.uuid
                if methStr in ['propagate', 'expose']:
                    ret_dict = {'beamLocal': result}
                elif methStr in ['prepare_wave']:
                    ret_dict = {'wave': result}
                else:
                    ret_dict = {'beamGlobal' if toGlobal else
                                'beamLocal': result}
            if ret_dict:
                if 'beam' in kwargs:
                    kwargs['beam'] = beamId
                self.bl.flowU[self.uuid] = {methStr: kwargs}
                self.bl.beamsDictU[self.uuid] = ret_dict

        return result
    return wrapper


def set_name(elementClass, name):
    if name not in [None, 'None', '']:
        elementClass.name = name
    elif not hasattr(elementClass, 'name'):
        elementClass.name = '{0}{1}'.format(
            elementClass.__class__.__name__,
            elementClass.ordinalNum if hasattr(elementClass, 'ordinalNum')
            else '')


def to_valid_var_name(name, default='unnamed', used_names=()):
    # Replace invalid characters with underscores
    var_name = re.sub(r'\W|^(?=\d)', '_', name.strip())

    # Ensure the name is not empty or a Python keyword
    if not var_name or not re.match(r'[A-Za-z_]', var_name[0]):
        var_name = f"{default}_{var_name}"

    # Avoid Python reserved keywords
    import keyword
    if keyword.iskeyword(var_name):
        var_name += '_var'

    used_names = set(used_names)
    if var_name not in used_names:
        return var_name

    match = re.fullmatch(r'(.*?)(\d+)', var_name)
    if match:
        stem, digits = match.groups()
        number, width = int(digits) + 1, len(digits)
        candidate = f'{stem}{number:0{width}d}'
        while candidate in used_names:
            number += 1
            candidate = f'{stem}{number:0{width}d}'
    else:
        number = 2
        candidate = f'{var_name}_{number}'
        while candidate in used_names:
            number += 1
            candidate = f'{var_name}_{number}'
    return candidate


def vec_to_quat(vec, alpha):
    """ Quaternion from vector and angle"""

    return np.insert(vec*np.sin(alpha*0.5), 0, np.cos(alpha*0.5))


def multiply_quats(qf, qt):
    """Multiplication of quaternions"""

    return [qf[0]*qt[0]-qf[1]*qt[1]-qf[2]*qt[2]-qf[3]*qt[3],
            qf[0]*qt[1]+qf[1]*qt[0]+qf[2]*qt[3]-qf[3]*qt[2],
            qf[0]*qt[2]-qf[1]*qt[3]+qf[2]*qt[0]+qf[3]*qt[1],
            qf[0]*qt[3]+qf[1]*qt[2]-qf[2]*qt[1]+qf[3]*qt[0]]


def quat_vec_rotate(vec, q):
    """Rotate vector by a quaternion"""

    qn = np.copy(q)
    qn[1:] *= -1
    return multiply_quats(multiply_quats(
        q, vec_to_quat(vec, np.pi*0.25)), qn)[1:]


def normalize_string_input(v):
    if isinstance(v, np.generic):
        return v.item()

    if isinstance(v, np.ndarray):
        return [normalize_string_input(x) for x in v.tolist()]

    if isinstance(v, dict):
        return {key: normalize_string_input(value)
                for key, value in v.items()}

    if isinstance(v, list):
        return [normalize_string_input(x) for x in v]

    if isinstance(v, tuple):
        return tuple(normalize_string_input(x) for x in v)

    return v


def get_init_val(value):

    text = str(value).strip()

    try:
        tree = ast.parse(text, mode="eval")
        tree = NameAsString(safe_globals.keys()).visit(tree)
        # A label such as Si(111) becomes a call on a string after rewriting.
        if (isinstance(tree.body, ast.Call) and
                isinstance(tree.body.func, ast.Constant)):
            return text
        ast.fix_missing_locations(tree)

        v = eval(compile(tree, "<init>", "eval"), safe_globals)
        return normalize_string_input(v)

    except Exception:
        # intentional string
        return text


def get_params(objStr):  # Returns a collection of default parameters
    uArgs = OrderedDict()
    args = []
    argVals = []
#    objStr = "{0}.{1}".format(oeObj.__module__, type(oeObj).__name__)
    components = objStr.split('.')
    module_path = '.'.join(components[:-1])
    class_name = components[-1]
    moduleObj = importlib.import_module(module_path)

    try:
        objRef = getattr(moduleObj, class_name)
    except:  # TODO: remove if works correctly
        return {}

    isMethod = False
    if hasattr(objRef, 'hiddenParams'):
        hpList = objRef.hiddenParams
    else:
        hpList = []

    if inspect.isclass(objRef):
        for parent in (inspect.getmro(objRef))[:-1]:
            for namef, objf in inspect.getmembers(parent):
                if inspect.ismethod(objf) or inspect.isfunction(objf):
                    argSpec = getargspec(objf)
                    if namef == "__init__":
                        argnames = []
                        argdefaults = []
                        if argSpec[3] is not None:
                            argnames = argSpec[0][1:]
                            argdefaults = argSpec[3]
                        elif hasattr(argSpec, 'kwonlydefaults') and\
                                argSpec.kwonlydefaults:
                            argnames = argSpec.kwonlydefaults.keys()
                            argdefaults = argSpec.kwonlydefaults.values()
                        for arg, argVal in zip(argnames, argdefaults):
                            if arg == 'bl':
                                argVal = None
                            editorHint = get_argument_editor_hint(
                                objRef, arg)
                            if argVal is None and isinstance(
                                    editorHint, dict) and\
                                    'default' in editorHint:
                                argVal = editorHint['default']
                            if arg not in args and arg not in hpList:
                                uArgs[arg] = argVal
                    if namef == "__init__" or namef.endswith("pop_kwargs"):
                        max_retries = 5
                        delay = 0.001
                        for retry in range(max_retries):
                            try:
                                objSource = inspect.getsource(objf)
                                break
                            except OSError:
                                delay *= 5
                                print("File read retry",
                                      retry, "delay",
                                      delay, "s")
                                time.sleep(delay)

                        kwa = re.findall(r"(?<=kwargs\.pop).*?\)",
                                         objSource,
                                         re.S)
                        if len(kwa) > 0:
                            kwa = [re.split(
                                ",", kwline.strip("\n ()"),
                                maxsplit=1) for kwline in kwa]
                            for kwline in kwa:
                                arg = kwline[0].strip("\' ")
                                if len(kwline) > 1:
                                    argVal = kwline[1].strip("\' ")
                                else:
                                    argVal = "None"
                                if arg not in args and arg not in hpList:
                                    uArgs[arg] = get_init_val(argVal)
                    attr = 'varkw' if hasattr(argSpec, 'varkw') else \
                        'keywords'
                    if namef == "__init__" and\
                            str(argSpec.varargs) == 'None' and\
                            str(getattr(argSpec, attr)) == 'None':
                        break  # To prevent the parent class __init__
            else:
                continue
            break
    elif inspect.ismethod(objRef) or inspect.isfunction(objRef):
        argList = getargspec(objRef)
        if argList[3] is not None:
            if objRef.__name__ == 'run_ray_tracing':
                uArgs = OrderedDict(zip(argList[0], argList[3]))
            else:
                isMethod = True
                uArgs = OrderedDict(zip(argList[0][1:], argList[3]))

    if hasattr(moduleObj, 'allArguments') and not isMethod:
        for argName in moduleObj.allArguments:
            if str(argName) in uArgs.keys():
                args.append(argName)
                argVals.append(uArgs[argName])
    else:
        args = list(uArgs.keys())
        argVals = list(uArgs.values())

    return zip(args, argVals)


def parametrize(value):
    value = get_init_val(value)
    if isinstance(value, tuple):
        value = list(value)
    return value


REFERENCE_KINDS = {
    'material': {
        'dict': 'materialsDict',
        'names': 'matnamesToUUIDs',
        'fields': {
            'material', 'material2', 'tlayer', 'blayer', 'coating',
            'substrate', 'materialsindex', 'crystal'},
        'prefixes': ('material', 'tlay', 'blay', 'coat', 'substrate'),
    },
    'figureError': {
        'dict': 'fesDict',
        'names': 'fenamesToUUIDs',
        'fields': {'figureerror', 'basefe'},
        'prefixes': ('figureerr', 'basefe'),
    },
    'stage': {
        'dict': 'stagesDict',
        'names': 'stagenamesToUUIDs',
        'fields': {'mount', 'mount2', 'mount3', 'yreference'},
        'prefixes': tuple(),
    },
    'oe': {
        'dict': 'oesDict',
        'names': 'oenamesToUUIDs',
        'objectIndex': 0,
        'fields': set(),
        'prefixes': tuple(),
    },
}

def ref_kind_for_arg(argName):
    argNameL = str(argName).lower()
    for refKind, spec in REFERENCE_KINDS.items():
        if argNameL in spec.get('fields', set()):
            return refKind
        if any(argNameL.startswith(prefix) for
               prefix in spec.get('prefixes', tuple())):
            return refKind
    return None


def normalize_ref(value, bl=None, refKind='material', target='uuid'):
    """
    Normalize references between GUI names, UUIDs and runtime objects.

    ``value`` can be a scalar, list, tuple or dict. Containers are traversed
    recursively; dict keys are preserved and only dict values are normalized.

    ``refKind`` selects the reference registry entry, for example
    ``'material'``, ``'figureError'`` or ``'oe'``. ``target`` can be:

    * ``'display'`` or ``'name'``: object/UUID -> human-readable name.
    * ``'uuid'``: object/name -> UUID.
    * ``'object'``: name/UUID -> runtime object.

    Unknown values are returned unchanged. This lets scripts keep literal
    objects or already-normalized identifiers without special casing.
    """
    if isinstance(value, dict):
        return {
            key: normalize_ref(item, bl, refKind, target)
            for key, item in value.items()}
    if isinstance(value, list):
        return [normalize_ref(item, bl, refKind, target) for item in value]
    if isinstance(value, tuple):
        return tuple(normalize_ref(item, bl, refKind, target)
                     for item in value)

    if refKind not in REFERENCE_KINDS:
        raise KeyError('Unknown reference kind {0!r}'.format(refKind))

    target = str(target).lower()
    if target == 'name':
        target = 'display'
    if target not in {'display', 'uuid', 'object'}:
        raise ValueError('Unknown reference target {0!r}'.format(target))

    spec = REFERENCE_KINDS[refKind]
    if value is None:
        return None

    def string_value(ref):
        if isinstance(ref, bytes):
            return ref.decode()
        return ref if isinstance(ref, str) else None

    def object_from_uuid(ref):
        if bl is None:
            return None
        refDict = getattr(bl, spec['dict'], {})
        obj = refDict.get(ref)
        objIndex = spec.get('objectIndex')
        if obj is not None and objIndex is not None:
            try:
                obj = obj[objIndex]
            except (IndexError, TypeError):
                pass
        return obj

    def uuid_from_name(ref):
        if bl is None:
            return None
        namesDict = getattr(bl, spec['names'], {})
        return namesDict.get(ref)

    textValue = string_value(value)

    if target == 'display':
        if hasattr(value, 'name'):
            return value.name
        if textValue is not None:
            obj = object_from_uuid(textValue)
            if obj is not None and hasattr(obj, 'name'):
                return obj.name
        return value

    if target == 'uuid':
        if hasattr(value, 'uuid'):
            return value.uuid
        if textValue is not None:
            uuidValue = uuid_from_name(textValue)
            return uuidValue if uuidValue is not None else value
        return value

    if target == 'object':
        if hasattr(value, 'uuid'):
            return value
        if textValue is not None:
            uuidValue = uuid_from_name(textValue)
            if uuidValue is None and is_valid_uuid(textValue):
                uuidValue = textValue
            if uuidValue is None:
                return value
            obj = object_from_uuid(uuidValue)
            return obj if obj is not None else (
                None if bl is not None else value)
        return value


def parse_editor_mapping(value):
    if value is None or (isinstance(value, basestring) and
                         value in ['', 'None']):
        return {}
    if isinstance(value, dict):
        return dict(value)
    as_dict = getattr(value, 'as_dict', None)
    if callable(as_dict):
        return dict(as_dict())
    if isinstance(value, (list, tuple)):
        return {i: item for i, item in enumerate(value)}
    try:
        parsed = parametrize(value)
    except Exception:
        parsed = value
    if parsed is None or (isinstance(parsed, basestring) and
                          parsed in ['', 'None']):
        return {}
    if isinstance(parsed, dict):
        return dict(parsed)
    if isinstance(parsed, (list, tuple)):
        return {i: item for i, item in enumerate(parsed)}
    return {}


def format_editor_scalar(value, valueHint=None, bl=None,
                         quote_strings=True):
    valueHint = {} if valueHint is None else dict(valueHint)
    if value is None:
        return 'None'
    if valueHint.get('editor') == 'reference':
        refKind = valueHint.get('refKind', 'material')
        value = normalize_ref(value, bl, refKind, target='display')
        if value is None:
            return 'None'
        text = str(value)
        if not quote_strings:
            return text
        return text if text.isidentifier() else repr(text)
    return repr(value) if quote_strings else str(value)


def serialize_editor_value(value, hint=None, bl=None):
    if not isinstance(hint, dict) or hint.get('editor') != 'dict':
        return str(value)
    if hint.get('preserveNone') and (value is None or (
            isinstance(value, str) and value.strip() == 'None')):
        return 'None'
    valueHint = dict(hint.get('valueHint') or {})
    mapping = parse_editor_mapping(value)
    normalizeMapping = hint.get('normalizeMapping')
    if normalizeMapping is not None:
        mapping = normalizeMapping(mapping)
        if mapping is None:
            return 'None'
    items = []
    for key, itemValue in mapping.items():
        items.append('{0}: {1}'.format(
            repr(key), format_editor_scalar(itemValue, valueHint, bl)))
    return '{' + ', '.join(items) + '}'


def _parametrize_reference(value, bl=None, refKind='material'):
    if refKind == 'stage' and isinstance(value, str):
        value = None if value == 'None' else value
        return normalize_ref(value, bl, refKind, target='uuid')
    if not (isinstance(value, basestring) and is_valid_uuid(value)):
        value = parametrize(value)
    return normalize_ref(value, bl, refKind, target='uuid')



def create_paramdict_oe(paramDictStr, defArgs, beamLine=None):
    kwargs = OrderedDict()

    for paraname, paravalue in paramDictStr.items():
        if not isinstance(paravalue, str):
            paravalue = str(paravalue)  # TODO: temporary workaround
        if (paraname in defArgs and paravalue != str(defArgs[paraname])) or\
                paraname in ['bl', 'uuid'] or (
                    paraname == 'renderColor' and 'renderOptions' in defArgs):

            if paraname == 'center':
                paravalue = paravalue.strip('[]() ')
                paravalue =\
                    [get_init_val(c.strip())
                     for c in str.split(
                     paravalue, ',')]
            elif paraname.startswith('limPhys'):
                paravalue = parametrize(paravalue)
            elif paraname == 'bl':
                paravalue = beamLine
            else:
                refKind = ref_kind_for_arg(paraname)
                if refKind is not None:
                    paravalue = _parametrize_reference(
                        paravalue, beamLine, refKind)
                else:
                    paravalue = parametrize(paravalue)
            kwargs[paraname] = paravalue

    if {'opening', 'x', 'y'} & paramDictStr.keys():
        try:
            if 'kind' in paramDictStr:
                kwargs['blades'] = dict(zip(
                        parametrize(paramDictStr['kind']),
                        parametrize(paramDictStr['opening'])))
            else:
                kwargs['vertices'] = list(parametrize(paramDictStr['opening']))
        except Exception:
            pass

    return kwargs


def create_paramdict_mat(paramDictStr, defArgs, bl=None):
    kwargs = OrderedDict()

    for paraname, paravalue in paramDictStr.items():
        if (paraname in defArgs and paravalue != str(defArgs[paraname])) or\
                paravalue == 'bl':
            refKind = ref_kind_for_arg(paraname)
            if refKind is not None:
                paravalue = _parametrize_reference(paravalue, bl, refKind)
            else:
                paravalue = parametrize(paravalue)
            kwargs[paraname] = paravalue
    return kwargs


def create_paramdict_fe(paramDictStr, defArgs, bl=None):
    kwargs = OrderedDict()

    for paraname, paravalue in paramDictStr.items():
        if (paraname in defArgs and paravalue != str(defArgs[paraname])) or\
                paravalue == 'bl':
            refKind = ref_kind_for_arg(paraname)
            if refKind is not None:
                paravalue = _parametrize_reference(paravalue, bl, refKind)
            else:
                paravalue = parametrize(paravalue)
            kwargs[paraname] = paravalue
    return kwargs


def get_obj_str(obj):
    return "{0}.{1}".format(obj.__module__, type(obj).__name__)


def get_init_kwargs(oeObj, compact=True, needRevG=False, blname=None,
                    resolveAuto=True):

    if needRevG:
        globRev = {str(v): k for k, v in globals().items()}

    defArgs = dict(get_params(get_obj_str(oeObj)))
    bl = getattr(oeObj, 'bl', None)

    def get_global_name(value):
        if isinstance(value, dict):
            return {key: get_global_name(item)
                    for key, item in value.items()}
        if isinstance(value, list):
            return [get_global_name(item) for item in value]
        if isinstance(value, tuple):
            return tuple(get_global_name(item) for item in value)
        return globRev.get(str(value), value)

    initArgs = {}
    for arg, val in defArgs.items():
        try:
            if hasattr(oeObj, arg):
                if arg == 'data':
                    continue
                rawValue = getattr(oeObj, f'_{arg}', None)
                if not resolveAuto and arg in calculatedArgSet and\
                        isinstance(rawValue, (list, tuple)):
                    realval = rawValue
                elif hasattr(oeObj, f'_{arg}Init') and not resolveAuto:
                    realval = getattr(oeObj, f'_{arg}Init')
#                    print(oeObj.name, f'_{arg}Init', realval)
                elif (not resolveAuto and rawValue is not None and
                      arg in ('center', 'pitch', 'roll', 'yaw') and
                      getattr(oeObj, 'mount', None) is not None):
                    realval = rawValue
                else:
                    realval = getattr(oeObj, arg)

                if arg == 'bl':
                    realval = blname
                if arg == 'elements':
                    realval = [x.name for x in realval]
                if arg == 'mountOffset' and realval is not None:
                    realval = realval.as_dict()

                refKind = ref_kind_for_arg(arg)
                if refKind is not None:
                    realval = normalize_ref(
                        realval, bl, refKind, target='uuid')
                    if needRevG:
                        realval = get_global_name(realval)

                realval = normalize_string_input(realval)
                val = normalize_string_input(val)
                if realval != val:
                    if isinstance(realval, tuple):
                        realval = list(realval)
                    defArgs[arg] = str(realval)
                    if compact:
                        initArgs[arg] = str(realval)
                else:
                    defArgs[arg] = str(val)
            else:
                defArgs[arg] = str(val)

        except RuntimeError:  # Unclear error on plot init
            pass

    return initArgs if compact else defArgs


@contextmanager
def limited_source_rays(beamline, max_rays):
    """Temporarily cap sources with a configurable ``nrays`` argument."""
    try:
        max_rays = int(max_rays)
    except (TypeError, ValueError, OverflowError):
        max_rays = 0
    if max_rays <= 0:
        yield
        return

    saved = []
    try:
        for source in beamline.sources:
            if 'nrays' not in dict(get_params(get_obj_str(source))):
                continue
            try:
                original = source.nrays
                if int(original) <= max_rays:
                    continue
                source.nrays = max_rays
            except (AttributeError, TypeError, ValueError, OverflowError):
                continue
            saved.append((source, original))
        yield
    finally:
        for source, original in reversed(saved):
            source.nrays = original


def is_valid_uuid(uuid_string):
    try:
        _ = uuid.UUID(str(uuid_string))
        return True
    except ValueError:
        return False


def run_process_from_file(beamLine):
    outDict = {}

    for oeid, meth in beamLine.flowU.items():
        oe = beamLine.oesDict[oeid][0]
        for func, fkwargs in meth.items():
            getattr(oe, func)(**fkwargs)
    for beamName, beamTag in beamLine.beamNamesDict.items():
        outDict[beamName] = beamLine.beamsDictU[beamTag[0]][beamTag[1]]

    return outDict


def build_hist(beam, limits=None, isScreen=False, shape=[256, 256],
               cDataFunc=None, cLimits=None):
    """This is a simplified standalone implementation of
    multipro.do_hist2d()
    cData is one of get_NNN methods or None. In the latter case the function
    returns only intensity histogram
    """
    shape = [int(val) for val in shape]  # sometimes arrives as float
    if isScreen:
        # Rays that passed over an upstream element can still hit the detector.
        good = beam.state > 0
        x, y, z = beam.x[good], beam.z[good], beam.y[good]
    else:
        good = (beam.state == 1) | (beam.state == 2)
        x, y, z = beam.x[good], beam.y[good], beam.z[good]
    goodlen = len(beam.x[good])
    hist2dRGB = None
    hist2d = np.zeros((shape[1], shape[0]), dtype=np.float64)

    if limits is None and goodlen > 0:
        limits = np.array([[np.min(x), np.max(x)],
                           [np.min(y), np.max(y)],
                           [np.min(z), np.max(z)]])

    if goodlen > 0:
        beamLimits = [limits[1], limits[0]] or None
        flux = beam.Jss[good]+beam.Jpp[good]
        hist2d, yedges, xedges = np.histogram2d(
            y, x, bins=[shape[1], shape[0]], range=beamLimits, weights=flux)

    if cDataFunc is not None:
        hist2dRGB = np.zeros((shape[1], shape[0], 3), dtype=np.float64)
        cData = cDataFunc(beam)[good]
        if cLimits is None:
            colorMin, colorMax = np.min(cData), np.max(cData)
        else:
            colorMin, colorMax = cLimits[0], cLimits[-1]
        cData01 = ((cData - colorMin) * 0.85 /
                   (colorMax - colorMin)).reshape(-1, 1)

        cDataHSV = np.dstack(
            (cData01, np.ones_like(cData01) * 0.85,
             flux.reshape(-1, 1)))
        cDataRGB = (hsv_to_rgb(cDataHSV)).reshape(-1, 3)

        hist2dRGB = np.zeros((shape[0], shape[1], 3), dtype=np.float64)
        hist2d = None
        if len(beam.x[good]) > 0:
            for i in range(3):  # over RGB components
                hist2dRGB[:, :, i], yedges, xedges = np.histogram2d(
                    y, x, bins=shape, range=beamLimits,
                    weights=cDataRGB[:, i])

        hist2dRGB /= np.max(hist2dRGB)
        hist2dRGB = np.uint8(hist2dRGB*255)

    return hist2d, hist2dRGB, limits

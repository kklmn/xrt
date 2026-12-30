# -*- coding: utf-8 -*-
__author__ = "Roman Chernikov, Konstantin Klementiev"
__date__ = "16 Nov 2025"

from ctypes import c_int, sizeof
from functools import partial
from html import escape as html_escape
from math import isclose, isfinite
from numbers import Integral, Real
import ast
import os.path as osp
import re

import qtpy
from qtpy.QtCore import *
from qtpy.QtGui import *
from qtpy.QtWidgets import *
from qtpy.QtOpenGL import *

#from qtpy import QtCore, QtGui, QtWidgets
#from qtpy.QtCore import (
#    QObject, QProcess, QSize, QSortFilterProxyModel, QThread, QTimer, QUrl,
#    Qt, Signal)
#from qtpy.QtGui import (
#    QBrush, QColor, QCursor, QDoubleValidator, QFont, QIcon, QImage,
#    QIntValidator, QKeySequence, QMatrix4x4, QPainter, QPixmap, QQuaternion,
#    QVector2D, QVector3D, QVector4D)
#from qtpy.QtWidgets import (
#    QAbstractItemView, QAction, QApplication, QCheckBox, QComboBox, QDialog,
#    QDialogButtonBox, QDockWidget, QFileDialog, QFrame, QGroupBox,
#    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox,
#    QOpenGLWidget, QProgressBar, QPushButton, QSizePolicy, QSlider,
#    QShortcut, QSplitter, QStackedWidget, QStyle, QStyledItemDelegate, QTabBar,
#    QTabWidget, QTextEdit, QToolBar, QToolButton, QToolTip, QTreeView,
#    QVBoxLayout, QWidget)

from qtpy.QtSql import (QSqlDatabase, QSqlQuery, QSqlTableModel,
                        QSqlQueryModel)

from .render_materials import RENDER_COLOR_CHOICES

from ...backends.raycing._sets_units import (
    allUnitsAng, allUnitsEnergy, argumentInputGroups, compoundArgs,
    argumentInputTooltips, argumentTooltips, SHOW_DOCS_IN_TOOLTIPS)
from ...backends.raycing._flow_utils import beam_input_ids, normalize_mu

RAW_VALUE_ROLE = Qt.UserRole + 1
EDITOR_HINT_ROLE = Qt.UserRole + 2
TOOLTIP_DOC_ROLE = Qt.UserRole + 3

TOOLTIP_STYLE = """
QToolTip {
    background-color: #fff8dc;
    color: #202020;
    border: 1px solid #a88b3a;
    padding: 6px;
}
"""


def _qt_attr(name, *modules):
    for module in modules:
        if hasattr(module, name):
            return getattr(module, name)
    moduleNames = ", ".join(module.__name__ for module in modules)
    raise ImportError(f"cannot import name {name!r} from {moduleNames}")


#QOpenGLBuffer = _qt_attr("QOpenGLBuffer", QtGui)
#QOpenGLShader = _qt_attr("QOpenGLShader", QtGui)
#QOpenGLShaderProgram = _qt_attr("QOpenGLShaderProgram", QtGui)
#QOpenGLTexture = _qt_attr("QOpenGLTexture", QtGui)
#QOpenGLVertexArrayObject = _qt_attr("QOpenGLVertexArrayObject", QtGui)
#QStandardItem = _qt_attr("QStandardItem", QtGui, QtCore)
#QStandardItemModel = _qt_attr("QStandardItemModel", QtGui, QtCore)

QtName = qtpy.API_NAME

if QtName == "PyQt4":
    import PyQt4.QtWebKit as QtWeb
    from matplotlib.backends.backend_qt4agg import (
        FigureCanvasQTAgg as FigCanvas,
        NavigationToolbar2QT as NavigationToolbar)
else:
    try:
        from qtpy import QtWebEngineWidgets as QtWeb
    except ImportError:
        from qtpy import QtWebKitWidgets as QtWeb

    from matplotlib.backends.backend_qt5agg import (
        FigureCanvasQTAgg as FigCanvas,
        NavigationToolbar2QT as NavigationToolbar)

QT_VERSION_STR = qtpy.API_NAME
PYQT_VERSION_STR = qtpy.QT_VERSION


class mySlider(QSlider):
    _INT_BITS = sizeof(c_int) * 8
    _INT_MAX = (1 << (_INT_BITS - 1)) - 1
    _INT_MIN = -(1 << (_INT_BITS - 1))

    def __init__(self, parent, scaleDirection, scalePosition):
        super(mySlider, self).__init__(scaleDirection)
        self.setTickPosition(scalePosition)
        self.scale = 1.

    def setRange(self, start, end, step):
        try:
            start = float(start)
            end = float(end)
            step = float(step)
        except (TypeError, ValueError):
            return
        if not all(isfinite(v) for v in (start, end, step)) or step == 0:
            return
        maxAbs = max(abs(start), abs(end))
        if maxAbs > 0:
            stepSign = -1. if step < 0 else 1.
            step = stepSign * max(abs(step), maxAbs/self._INT_MAX)
        self.scale = 1. / step
        # QSlider.setRange(self, int(start/step), int(end/step))
        super(mySlider, self).setRange(int(start/step), int(end/step))

    def setValue(self, value):
        # QSlider.setValue(self, int(value*self.scale))
        try:
            value = float(value)
        except (TypeError, ValueError):
            return
        if not isfinite(value):
            return
        value = int(value*self.scale)
        value = max(self._INT_MIN, min(self._INT_MAX, value))
        super(mySlider, self).setValue(value)


glowSlider = mySlider
glowTopScale = QSlider.TicksAbove


class DictEditorDialog(QDialog):
    def __init__(self, value=None, hint=None, bl=None, excludeRefs=None,
                 parent=None, formatDisplay=None):
        super().__init__(parent)
        self.hint = {} if hint is None else dict(hint)
        self.formatDisplay = formatDisplay
        self.valueHint = dict(self.hint.get('valueHint') or {})
        self.fixedKeys = tuple(self.hint.get('fixedKeys') or ())
        self.bl = bl
        self.excludeRefs = set(
            str(ref) for ref in (excludeRefs or []) if ref is not None)
        self.resultValue = None

        self.setWindowTitle(self.hint.get('title', 'Edit values'))
        self.resize(520, 360)

        layout = QVBoxLayout(self)
        self.table = QTableWidget(0, 2, self)
        self.table.setHorizontalHeaderLabels([
            self.hint.get('keyHeader', 'Key'),
            self.hint.get('valueHeader', 'Value')])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.show_context_menu)
        layout.addWidget(self.table)

        if not self.fixedKeys:
            buttonsLayout = QHBoxLayout()
            addButton = QPushButton('Add row', self)
            addButton.clicked.connect(self.add_empty_row)
            buttonsLayout.addWidget(addButton)
            buttonsLayout.addStretch()
            layout.addLayout(buttonsLayout)

        self.buttonBox = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        layout.addWidget(self.buttonBox)

        values = self._parse_value(value) or {}
        if self.fixedKeys:
            defaults = self.hint.get('fieldDefaults', {})
            for key in self.fixedKeys:
                self.add_row(key, values.get(key, defaults.get(key)))
        else:
            for key, itemValue in values.items():
                self.add_row(key, itemValue)
            if self.table.rowCount() == 0:
                self.add_empty_row()

    def _parse_value(self, value):
        from ...backends import raycing
        mapping = raycing.parse_editor_mapping(value)
        normalize = self.hint.get('normalizeMapping')
        return normalize(mapping) if normalize is not None else mapping

    def add_empty_row(self):
        row = self.table.rowCount()
        self.add_row(row, None)

    def add_row(self, key, value):
        row = self.table.rowCount()
        self.table.insertRow(row)
        keyItem = QTableWidgetItem(str(key))
        if self.fixedKeys:
            keyItem.setFlags(keyItem.flags() & ~Qt.ItemIsEditable)
        self.table.setItem(row, 0, keyItem)
        self._set_value_cell(row, value)

    def _set_value_cell(self, row, value):
        if self.valueHint.get('editor') == 'reference':
            combo = QComboBox(self.table)
            combo.setEditable(False)
            combo.addItems(self._reference_items())
            text = self._display_value(value)
            idx = combo.findText(text)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            else:
                combo.setEditText(text)
            self.table.setCellWidget(row, 1, combo)
        elif self.valueHint.get('type') == 'parameter':
            key = self.table.item(row, 0).text()
            choices = self.hint.get('fieldChoices', {}).get(key)
            if key == 'color' and self.hint.get('renderOptions'):
                choices = ('None', *RENDER_COLOR_CHOICES)
            if choices:
                combo = QComboBox(self.table)
                combo.addItems(choices)
                combo.setCurrentText(str(value))
                self.table.setCellWidget(row, 1, combo)
                return
            text = (str(value) if self.formatDisplay is None else
                    self.formatDisplay(key, value))
            item = QTableWidgetItem(text)
            item.setData(RAW_VALUE_ROLE, value)
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 1, item)

            editor = QLineEdit(text, self.table)
            fieldTypes = self.hint.get('fieldInputTypes', {})
            validator = make_argument_validator(
                key, editor, inputTypes=fieldTypes.get(key))
            if validator is not None:
                editor.setValidator(validator)
            self.table.setCellWidget(row, 1, editor)
        else:
            self.table.setItem(row, 1, QTableWidgetItem(str(value)))

    def _reference_items(self):
        refKind = self.valueHint.get('refKind')
        if refKind != 'material' or self.bl is None:
            return ['None']
        names = []
        for name, uuid in sorted(getattr(
                self.bl, 'matnamesToUUIDs', {}).items()):
            if str(name) in self.excludeRefs or str(uuid) in self.excludeRefs:
                continue
            names.append(name)
        return ['None'] + names

    def _display_value(self, value):
        from ...backends import raycing
        return raycing.format_editor_scalar(
            value, self.valueHint, self.bl, quote_strings=False)

    def _parse_key(self, text):
        keyType = str(self.hint.get('keyType', 'str')).lower()
        if keyType == 'int':
            return int(str(text).strip())
        if keyType == 'float':
            return float(str(text).strip())
        return str(text)

    def _cell_value(self, row):
        widget = self.table.cellWidget(row, 1)
        if isinstance(widget, QComboBox):
            text = str(widget.currentText()).strip()
        elif isinstance(widget, QLineEdit):
            text = widget.text().strip()
            item = self.table.item(row, 1)
            # The host may round the display text.
            if text == item.text().strip():
                return item.data(RAW_VALUE_ROLE)
            if not widget.hasAcceptableInput():
                key = self.table.item(row, 0).text()
                widget.setFocus()
                raise ValueError(f'Enter a valid value for {key}.')
        else:
            item = self.table.item(row, 1)
            text = '' if item is None else str(item.text()).strip()
        if text in ['', 'None']:
            return None

        if self.valueHint.get('type') == 'float':
            keyItem = self.table.item(row, 0)
            key = '' if keyItem is None else str(keyItem.text())
            try:
                value = float(text.replace(',', '.'))
            except ValueError:
                raise ValueError(
                    '{0} must be a number or None'.format(key))
            if not isfinite(value):
                raise ValueError('{0} must be finite'.format(key))
            return value

        if self.valueHint.get('type') == 'parameter':
            from ...backends import raycing
            return raycing.parametrize(text)

        return text

    def value(self):
        out = {}
        seen = set()
        for row in range(self.table.rowCount()):
            keyItem = self.table.item(row, 0)
            if keyItem is None or not str(keyItem.text()).strip():
                continue
            key = self._parse_key(keyItem.text())
            if key in seen:
                raise ValueError('Duplicate key {0!r}'.format(key))
            seen.add(key)
            out[key] = self._cell_value(row)
        validator = self.hint.get('validator')
        if validator is not None:
            validator(**out)
        normalize = self.hint.get('normalizeMapping')
        return normalize(out) if normalize is not None else out

    def serialized_value(self):
        if self.resultValue is None:
            self.resultValue = self.value()
        from ...backends import raycing
        return raycing.serialize_editor_value(
            self.resultValue, self.hint, self.bl)

    def show_context_menu(self, position):
        if self.fixedKeys:
            return
        index = self.table.indexAt(position)
        if not index.isValid():
            return
        menu = QMenu(self.table)
        removeAction = QAction('Remove row', self)
        menu.addAction(removeAction)
        removeAction.triggered.connect(
            lambda: self.table.removeRow(index.row()))
        menu.exec_(self.table.viewport().mapToGlobal(position))

    def accept(self):
        try:
            self.resultValue = self.value()
        except Exception as error:
            QMessageBox.warning(self, 'Invalid values', str(error))
            return
        super().accept()


NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'

SCALAR = (
    rf'{NUMBER}'
    rf'(?:\s*[+\-*/]\s*{NUMBER})*')


def _unit_pattern(unitDict):
    units = sorted((re.escape(str(unit)) for unit in unitDict),
                   key=len, reverse=True)
    return '|'.join(units)


ANGLE = r'{0}(?:\s*(?:{1}))?'.format(
    SCALAR, _unit_pattern(allUnitsAng.keys() | {'µrad'}))
ENERGY = r'{0}(?:\s*(?:{1}))?'.format(
    SCALAR, _unit_pattern(allUnitsEnergy))
FORMAT_STR = (r'(?=.*%(?!%))'
              r'(?:[^%]|%%|%[-+# 0]*\d*(?:\.\d+)?[eEfFgGpG])+')

VAL_PATTERNS = {
    'float': SCALAR,
    'integer': SCALAR,
    'angle': ANGLE,
    'energy': ENERGY,
    'format': FORMAT_STR,
    'None': r'None',
    'auto': r'auto',
    'half': r'half',
    'all': r'all',
    'inf': r'inf',
    'bool': r'(?:True|False)',
    'string': r'.+'}


def _as_input_types(inputTypes):
    if isinstance(inputTypes, tuple):
        return inputTypes
    return (inputTypes,)


def _argument_input_types(argName, includeEditor=False):
    for inputTypes, argNames in argumentInputGroups.items():
        if argName in argNames:
            inputTypes = _as_input_types(inputTypes)
            if not includeEditor:
                inputTypes = tuple(inputType for inputType in inputTypes
                                   if inputType not in ('combo', 'editableCombo'))
            return inputTypes
    return ('string',)


def _sequence_member_types(inputTypes):
    return tuple(inputType.partition(':')[2] for inputType in inputTypes
                 if inputType.startswith('sequence:'))


def _input_type_label(inputType):
    if inputType.startswith('sequence:'):
        memberType = inputType.partition(':')[2]
        labels = {'float': 'floats', 'integer': 'integers',
                  'angle': 'angles', 'energy': 'energy values',
                  'string': 'strings'}
        return 'sequence of ' + labels.get(memberType, memberType)
    return inputType


def _tooltip_code(value):
    if isinstance(value, float):
        return f"{value:g}"  # avoids outputs like '0.060000000000000005'
    if isinstance(value, (list, tuple)):
        text = [f"{v:g}" if isinstance(v, float) else str(v) for v in value]
        outer = '[]' if isinstance(value, list) else '()'
        text = f"{outer[0]}{', '.join(text)}{outer[1]}"
        text = html_escape(text).replace('\n', '<br>')
    else:
        text = html_escape(str(value)).replace('\n', '<br>')
    return f'<span style="white-space: nowrap;">{text}</span>'


def _set_tooltip_html(child0, child1, body):
    if SHOW_DOCS_IN_TOOLTIPS:
        description = child1.data(TOOLTIP_DOC_ROLE)
        if description:
            body += '<p style="margin-bottom:0;"><b>Description:</b></p>'
            body += description.replace(
                '<p>', '<p style="margin-top:0;">', 1)
    toolTip = '<html>' + body + '</html>' if body else ''
    child0.setToolTip(toolTip)
    child1.setToolTip(toolTip)


def set_param_tooltip(child0, child1, paramName, unit=None, calculated=None,
                      obj=None):
    """Set rich-text readback, input, unit, usage and documentation hints."""
    argName = str(paramName)
    if SHOW_DOCS_IN_TOOLTIPS and obj is not None:
        from . import ext
        child1.setData(
            ext.get_tooltip_description(obj, argName), TOOLTIP_DOC_ROLE)
    componentTypes = _compound_component_types(argName)
    inputTypes = componentTypes or _argument_input_types(argName)
    hints = []
    if calculated is not None:
        readback = _tooltip_code(calculated)
        readbackUnit = unit or 'rad'
        if 'angle' in inputTypes and readbackUnit in allUnitsAng and \
                readbackUnit != 'deg':
            factor = allUnitsAng[readbackUnit] / allUnitsAng['deg']
            degreeValue = None
            if isinstance(calculated, Real) and calculated != 0:
                degreeValue = calculated * factor
            elif isinstance(calculated, (list, tuple)) and all(
                    isinstance(value, Real) for value in calculated) and \
                    any(calculated):
                degreeValue = type(calculated)(
                    value * factor for value in calculated)
            if degreeValue is not None:
                readback += ' {0} ({1} °)'.format(
                    _tooltip_code(readbackUnit), _tooltip_code(degreeValue))
        hints.append('<b>Readback:</b> ' + readback)
    inputHint = None
    if componentTypes is not None:
        inputHint = ', '.join(componentTypes)
    elif argName == 'center':
        inputHint = '3-sequence of floats; any 2 can be auto'
    elif argName == 'focus':
        inputHint = 'float or 2-tuple (focalDistance, E)'
    elif argName == 'nCRL':
        inputHint = 'int or 2-tuple (focalDistance, E)'
    elif argName == 'lim' or argName.startswith(('limPhys', 'limOpt')):
        inputHint = 'sequence, None'
    else:
        for _, argNames in argumentInputGroups.items():
            if argName in argNames:
                inputHint = ', '.join(_input_type_label(inputType)
                                      for inputType in inputTypes)
                break
    if inputHint is not None:
        hints.append('<b>Input:</b> <nobr>'+html_escape(inputHint)+'</nobr>')
    if unit is not None:
        hints.append('<b>Unit:</b> ' + _tooltip_code(unit))
    sections = ['<br>'.join(hints)] if hints else []
    description = (child1.data(TOOLTIP_DOC_ROLE)
                   if SHOW_DOCS_IN_TOOLTIPS else None)
    helpText = argumentTooltips.get(argName)
    helpTypes = dict.fromkeys(
        inputType.partition(':')[2]
        if inputType.startswith('sequence:') else inputType
        for inputType in inputTypes)
    instructions = [helpText] if helpText is not None and not description else [
        argumentInputTooltips[inputType] for inputType in helpTypes
        if inputType in argumentInputTooltips and
        (not description or inputType in ('angle', 'combo', 'editableCombo'))]
    if 'angle' in inputTypes and 'editableCombo' in _argument_input_types(
            argName, includeEditor=True):
        instructions.append(argumentInputTooltips['editableCombo'])
    for instruction in instructions:
        text = instruction.format(
            unit=_tooltip_code(unit or 'the default unit'),
            angleUnits=', '.join(_tooltip_code(unit) for unit in allUnitsAng))
        sections.extend(paragraph.replace('\n', '<br>')
                        for paragraph in text.split('\n\n'))
    paragraphs = [
        '<p style="margin-top:{0}px; margin-bottom:0;">{1}</p>'.format(
            0 if index == 0 else 6, section)
        for index, section in enumerate(sections)]
    body = ''.join(paragraphs)
    body = body.replace("-", "&#8209;")  # non-breaking hyphen
    _set_tooltip_html(child0, child1, body)


def _compound_fields(argName):
    fields = compoundArgs.get(argName)
    if fields is None and argName.startswith(('limPhys', 'limOpt')):
        fields = compoundArgs.get('lim')
    return fields


def _compound_component_types(argName):
    rootName, separator, component = argName.partition('.')
    fields = _compound_fields(rootName)
    if not separator or fields is None or component not in fields:
        return None
    if rootName == 'center':
        return ('float', 'auto')
    return ('float',)


class _MuNormalizedValidator(QRegularExpressionValidator):
    def validate(self, inputText, pos):
        state = super().validate(normalize_mu(inputText), pos)[0]
        return state, inputText, pos


class _IntegerValidator(_MuNormalizedValidator):
    def validate(self, inputText, pos):
        state, _, _ = super().validate(inputText, pos)
        if state == QValidator.Acceptable:
            from ...backends import raycing
            value = raycing.parametrize(str(inputText).strip())
            if isinstance(value, Integral):
                pass
            elif isinstance(value, Real):
                if not isfinite(value) or not float(value).is_integer():
                    state = QValidator.Intermediate
            elif value is not None and str(value) not in ('half', 'all', 'auto'):
                state = QValidator.Intermediate
        return state, inputText, pos


def _atomic_validator(inputTypes, parent=None):
    patterns = [VAL_PATTERNS[inputType] for inputType in inputTypes
                if inputType in VAL_PATTERNS]
    if not patterns:
        return None
    pattern = r'\s*(?:{0})\s*'.format('|'.join(patterns))
    validatorClass = _IntegerValidator if 'integer' in inputTypes else\
        _MuNormalizedValidator
    return validatorClass(QRegularExpression(pattern), parent)


class ParsedSequenceValidator(QValidator):
    """Validates normalized sequence input and compound argument lengths."""

    def __init__(self, argName, inputTypes, fields=None, parent=None):
        super().__init__(parent)
        from ...backends import raycing
        self.raycing = raycing
        self.argName = argName
        self.inputTypes = _as_input_types(inputTypes)
        self.fields = fields
        self.isLimit = argName == 'lim' or\
            argName.startswith(('limPhys', 'limOpt'))
        self.wholeTypes = self._whole_input_types()
        self.memberTypes = self._member_input_types()
        self.wholeValidator = _atomic_validator(self.wholeTypes, self)
        self.memberValidator = _atomic_validator(self.memberTypes, self)
        self.scalarValidator = _atomic_validator(('float',), self)
        self.angleValidator = _atomic_validator(('angle',), self)

    def _whole_input_types(self):
        if self.fields is not None:
            if self.argName in ('x', 'z'):
                return ('auto',)
            if self.isLimit and 'None' in self.inputTypes:
                return ('None',)
            return ()
        return tuple(inputType for inputType in self.inputTypes
                     if inputType != 'sequence' and
                     not inputType.startswith('sequence:'))

    def _member_input_types(self):
        memberTypes = _sequence_member_types(self.inputTypes)
        if memberTypes:
            return memberTypes
        if self.fields is not None:
            if self.argName == 'center':
                return ('float', 'auto')
            if self.isLimit:
                return ('float', 'None')
            return ('float',)
        if self.argName == 'energies':
            return ('energy',)
        if self.argName == 'surface':
            return ('string',)
        if self.argName == 'gratingDensity':
            return ('float', 'string')
        if self.argName == 'targetE':
            return ('float', 'bool')
        if 'angle' in self.inputTypes:
            return ('angle',)
        if 'integer' in self.inputTypes:
            return ('integer',)
        return ('float',)

    @staticmethod
    def _validator_state(validator, value, inputTypes=()):
        if validator is None:
            return QValidator.Invalid
        if inputTypes == ('string',) and not isinstance(value, (str, bytes)):
            return QValidator.Invalid
        text = str(value)
        return validator.validate(text, len(text))[0]

    def _is_sequence(self, value):
        return not isinstance(value, self.raycing.basestring) and\
            self.raycing.is_sequence(value)

    @staticmethod
    def _looks_like_sequence_prefix(text):
        return any(char in text for char in '[](),')

    def _validate_scalar_sequence(self, value):
        if not self._is_sequence(value) or len(value) == 0:
            return QValidator.Invalid
        state = QValidator.Acceptable
        for item in value:
            itemState = self._validator_state(self.scalarValidator, item)
            if itemState == QValidator.Invalid:
                return itemState
            if itemState == QValidator.Intermediate:
                state = itemState
        return state

    def _validate_members(self, value):
        if self.argName in ['vertices', 'efficiency']:
            state = QValidator.Acceptable
            for item in value:
                if not self._is_sequence(item) or len(item) != 2:
                    return QValidator.Invalid
                itemState = self._validate_scalar_sequence(item)
                if itemState == QValidator.Invalid:
                    return itemState
                if itemState == QValidator.Intermediate:
                    state = itemState
            return state

        state = QValidator.Acceptable
        for index, item in enumerate(value):
            if self.isLimit and self._is_sequence(item):
                itemState = self._validate_scalar_sequence(item)
            else:
                validator = self.angleValidator if\
                    self.argName in ('R', 'r') and index == 2 else\
                    self.memberValidator
                itemState = self._validator_state(
                    validator, item, self.memberTypes)
            if itemState == QValidator.Invalid:
                return itemState
            if itemState == QValidator.Intermediate:
                state = itemState
        return state

    def validate(self, inputText, pos):
        text = str(inputText)
        stripped = text.strip()
        if not stripped:
            return QValidator.Intermediate, inputText, pos

        value = self.raycing.parametrize(stripped)
        if not self._is_sequence(value):
            wholeState = self._validator_state(
                self.wholeValidator, value, self.wholeTypes)
            if 'string' in self.wholeTypes and stripped.startswith(('[', '(')):
                wholeState = QValidator.Invalid
            if wholeState != QValidator.Invalid:
                return wholeState, inputText, pos

            memberState = self._validator_state(
                self.memberValidator, value, self.memberTypes)
            if memberState != QValidator.Invalid or\
                    self._looks_like_sequence_prefix(stripped):
                return QValidator.Intermediate, inputText, pos
            return QValidator.Invalid, inputText, pos

        memberState = self._validate_members(value)
        if memberState == QValidator.Invalid:
            return memberState, inputText, pos

        if self.fields is not None:
            expectedLength = len(self.fields)
            if len(value) < expectedLength:
                return QValidator.Intermediate, inputText, pos
            if len(value) > expectedLength:
                return QValidator.Invalid, inputText, pos
            if self.argName == 'center':
                autoCount = sum(str(item) == 'auto' for item in value)
                if autoCount > 2:
                    return QValidator.Invalid, inputText, pos

        return memberState, inputText, pos


def make_argument_validator(argName, parent=None, *, inputTypes=None):
    """Return a QLineEdit validator, with optional input types for this field."""
    argName = str(argName)
    rootName = argName.partition('.')[0]
    fields = _compound_fields(rootName)

    componentTypes = _compound_component_types(argName)
    if inputTypes is None:
        inputTypes = componentTypes or _argument_input_types(rootName)
    else:
        inputTypes = _as_input_types(inputTypes)
    if componentTypes is not None:
        return _atomic_validator(inputTypes, parent)

    memberTypes = _sequence_member_types(inputTypes)
    if 'dict' in inputTypes or ('string' in inputTypes and not memberTypes):
        return None
    if fields is not None or 'sequence' in inputTypes or memberTypes:
        return ParsedSequenceValidator(
            rootName, inputTypes, fields=fields, parent=parent)
    return _atomic_validator(inputTypes, parent)


def make_ray_flag_editor(parent=None):
    """Create the four-checkbox editor used for plot ray flags."""
    group = QWidget(parent)
    group.setAutoFillBackground(True)
    layout = QHBoxLayout()
    layout.setContentsMargins(2, 2, 2, 2)
    layout.setSpacing(4)
    group.cb = []
    for flag, name in enumerate(['lost', 'good', 'out', 'over']):
        cb = QCheckBox(name, group)
        layout.addWidget(cb)
        group.cb.append((cb, flag))
    layout.addStretch()
    group.setLayout(layout)
    group.setProperty('fieldName', 'rayflag')
    return group


class DynamicArgumentDelegate(QStyledItemDelegate):
    def __init__(self, nameToModel=None, parent=None, mainWidget=None,
                 bl=None, formatDisplay=None):
        super().__init__(parent)
        self.nameToModel = nameToModel
        self.mainWidget = mainWidget
        self.bl = bl
        self.formatDisplay = formatDisplay

        app = QApplication.instance()
        if TOOLTIP_STYLE not in app.styleSheet():
            app.setStyleSheet(app.styleSheet() + TOOLTIP_STYLE)

    @staticmethod
    def _createLineEditor(parent, argName):
        editor = QLineEdit(parent)
        validator = make_argument_validator(argName, editor)
        if validator is not None:
            editor.setValidator(validator)
        return editor

    def argumentEditorHint(self, index, argName):
        if argName == 'renderColor':
            return {'editor': 'choice', 'choices': RENDER_COLOR_CHOICES}
        model = index.model()
        if hasattr(model, 'itemFromIndex'):
            valueItem = model.itemFromIndex(index)
            if valueItem is not None:
                hint = valueItem.data(EDITOR_HINT_ROLE)
                if isinstance(hint, dict):
                    return hint
            keyItem = model.itemFromIndex(model.index(
                index.row(), 0, index.parent()))
            if keyItem is not None:
                hint = keyItem.data(EDITOR_HINT_ROLE)
                if isinstance(hint, dict):
                    return hint
        if self.mainWidget is not None and\
                hasattr(self.mainWidget, 'getArgumentEditorHint'):
            hint = self.mainWidget.getArgumentEditorHint(argName, index)
            if isinstance(hint, dict):
                return hint
        return None

    def setComboTooltip(self, child0, child1):
        argName = child0.text()
        editorHint = self.argumentEditorHint(child1.index(), argName)
        if editorHint is not None and editorHint.get('editor') == 'dict':
            return

        argValue = child1.text()
        if argValue.lower() in ('false', 'true'):
            _set_tooltip_html(
                child0, child1, '<p><b>Input:</b> bool</p>')
            return
        elif argName.lower() == 'kind' and argValue not in (
                'mirror', 'thin mirror', 'plate', 'lens',
                'grating', 'FZP', 'auto'):
            return
        else:
            inputTypes = _argument_input_types(argName, includeEditor=True)
            if 'angle' in inputTypes:
                return  # Keep angular input, readback and unit instructions.
            if 'editableCombo' in inputTypes:
                inputType = 'editableCombo'
            elif 'combo' in inputTypes:
                inputType = 'combo'
            else:
                return

        _set_tooltip_html(
            child0, child1, '<p>' + argumentInputTooltips[inputType] + '</p>')

    def _indexRawValue(self, index):
        model = index.model()
        if hasattr(model, 'itemFromIndex'):
            item = model.itemFromIndex(index)
            if item is not None:
                rawValue = item.data(RAW_VALUE_ROLE)
                if rawValue is not None:
                    return rawValue
        return index.data()

    def helpEvent(self, event, view, option, index):
        if (event.type() != QEvent.ToolTip or
                not index.isValid() or index.column() != 1):
            return super().helpEvent(event, view, option, index)

        toolTip = index.data(Qt.ToolTipRole) or ''
        rawValue = self._indexRawValue(index)

        if (not toolTip and rawValue is not None and
              str(rawValue) != str(index.data(Qt.DisplayRole))):
            toolTip = str(rawValue)
        else:
            return super().helpEvent(event, view, option, index)

        QToolTip.showText(event.globalPos(), toolTip, view)
        return True

    def _beamLine(self):
        if self.bl is not None:
            return self.bl
        if self.mainWidget is not None:
            bl = getattr(self.mainWidget, 'beamLine', None)
            if bl is not None:
                return bl
            customGlWidget = getattr(self.mainWidget, 'customGlWidget', None)
            bl = getattr(customGlWidget, 'beamline', None)
            if bl is not None:
                return bl
        return None

    def _excludedReferenceValues(self, index, hint):
        valueHint = (hint or {}).get('valueHint') or {}
        if valueHint.get('refKind') != 'material':
            return set()

        editorObject = getattr(self.mainWidget, 'editorObject', None)
        uuid = getattr(editorObject, 'uuid', None)
        if uuid is not None:
            return {uuid}

        bl = self._beamLine()
        if bl is None or not hasattr(index.model(), 'itemFromIndex'):
            return set()

        item = index.model().itemFromIndex(index)
        while item is not None and item.parent() is not None:
            item = item.parent()
        if item is None:
            return set()

        uuid = item.data(Qt.UserRole)
        if str(uuid) in getattr(bl, 'materialsDict', {}):
            return {uuid}
        return set()

    def createEditor(self, parent, option, index):
        # TODO: split into oe/mat/plot
        model = index.model()
        row = index.row()
        nameIndex = model.index(row, 0, index.parent())
        argName = str(nameIndex.data())
        argNameL = argName.lower()
        if argNameL in ['bl', 'backend', 'plots']:
            return None
        argValue = str(index.data())
        parentIndex = index.parent()
        if parentIndex is not None:
            parentIndexName = parentIndex.data()

        if parentIndexName is None:
            parentIndexName = str(model.invisibleRootItem().data(Qt.UserRole))

        parentIndexName = str(parentIndexName)

        # beamModel - only in propagation and plots
        # fluxLabels - only in plots
        # units - only in plots

        editorHint = self.argumentEditorHint(index, argName)
        beamChoices = getattr(self.mainWidget, 'beamInputChoices', None)
        if (argName == 'beam' and parentIndexName == 'parameters' and
                beamChoices is not None):
            button = QPushButton('Select beams…', parent)
            button.clicked.connect(partial(
                self.openBeamInputDialog, QPersistentModelIndex(index),
                beamChoices(index), button))
            return button
        if editorHint is not None and editorHint.get('editor') == 'edges':
            button = QPushButton('Select edges…', parent)
            button.clicked.connect(partial(
                self.openEdgeDialog, QPersistentModelIndex(index),
                editorHint['choices'], button))
            return button
        if editorHint is not None and editorHint.get('editor') == 'dict':
            btn = QPushButton('Edit...', parent)
            btn.clicked.connect(partial(self.openDictDialog, index,
                                        editorHint))
            return btn

        combo = QComboBox(parent)
        combo.activated.connect(lambda: self.commitData.emit(combo))
        if editorHint is not None and editorHint.get('editor') == 'choice':
            combo.addItems(editorHint['choices'])
            return combo
#        if isinstance(self.mainWidget.getVal(argValue), bool):
        if str(argValue).lower() in ['false', 'true']:
            combo.addItems(['False', 'True'])
            return combo
        elif argName == 'positionRoll':
#            combo.setEditable(True)
            combo.setInsertPolicy(QComboBox.NoInsert)
            combo.setProperty('fieldName', argName)
            for label, value in (
                    ('face up (0)', '0'),
                    ('face right (90 deg)', '90 deg'),
                    ('face down (180 deg)', '180 deg'),
                    ('face left (-90 deg)', '-90 deg')):
                combo.addItem(label, value)
            validator = make_argument_validator(argName, combo)
            labels = '|'.join(re.escape(combo.itemText(i))
                              for i in range(combo.count()))
            validator.setRegularExpression(QRegularExpression(
                '(?:{0}|{1})'.format(
                    validator.regularExpression().pattern(), labels)))
            combo.setValidator(validator)
            return combo
        elif argNameL == 'generator':
            combo.addItems(['None'])
            if hasattr(self.mainWidget, 'availableGlowScanGenerators'):
                for generatorName in \
                        self.mainWidget.availableGlowScanGenerators():
                    if combo.findText(generatorName) < 0:
                        combo.addItem(generatorName)
            if argValue and combo.findText(argValue) < 0:
                combo.addItem(argValue)
            return combo
#        elif argName in ['bl', 'beamline']:
#            combo.setEditable(True)
#            combo.setModel(self.mainWidget.beamLineModel)
#            return combo
        elif argName.startswith('beamLine'):
            return None
        elif argName.startswith('beam'):
            if hasattr(self.mainWidget, 'beamModel'):
                if parentIndexName == 'parameters':
                    fpModel = MultiColumnFilterProxy({1: "Global"}, combo)
                    hiddenBeams = self._collect_sibling_output_beams(
                        model, index)
                    if hiddenBeams:
                        beamProxy = ComboFilterText(hiddenBeams, combo)
                        beamProxy.setSourceModel(self.mainWidget.beamModel)
                        fpModel.setSourceModel(beamProxy)
                    else:
                        fpModel.setSourceModel(self.mainWidget.beamModel)
                else:

                    fpModel = self.mainWidget.beamModel
                combo.setModel(fpModel)
            elif hasattr(self.mainWidget, 'beamDict'):
                itemsList = list(self.mainWidget.beamDict.keys())
                if 'beamAbsorb' in itemsList:
                    itemsList.remove('beamAbsorb')
                combo.addItems(itemsList)
            else:
                return self._createLineEditor(parent, argName)
            return combo
        elif argName.startswith('wave'):
            fpModel = MultiColumnFilterProxy({1: "Local"}, combo)
            fpModel.setSourceModel(self.mainWidget.beamModel)
            combo.setModel(fpModel)
            return combo
#        elif argName.startswith('plots'):
#            combo.setModel(self.mainWidget.plotModel)
#            combo.setEditable(True)
#            combo.setInsertPolicy(QComboBox.InsertAtCurrent)
#            return combo
        elif argNameL == 'crystal':
            from ...backends.raycing.stages import RotationStage

            bl = self._beamLine()
            if bl is None:
                return self._createLineEditor(parent, argName)
            crystals = [
                name for name, uuid in bl.matnamesToUUIDs.items()
                if callable(RotationStage._bragg_method(
                    bl.materialsDict.get(uuid)))]
            combo.addItems(['None'] + crystals)
            return combo
        elif any(argNameL.startswith(v) for v in
                 ['mater', 'tlay', 'blay', 'coat', 'substrate']):  # mat and bl
            currentElement = None
            for i in range(model.rowCount(parentIndex)):
                fieldName = str(model.index(i, 0, parentIndex).data())
                fieldVal = str(model.index(i, 1, parentIndex).data())
                if fieldName == 'name':
                    currentElement = fieldVal
                    break
            if self.bl is not None:
                allElements = list(self.bl.matnamesToUUIDs.keys())
                if currentElement in allElements:
                    allElements.remove(currentElement)
                combo.addItems(['None'] + allElements)
            elif self.mainWidget is not None:
                proxy = ComboFilterText({currentElement, }, combo)
                proxy.setSourceModel(self.mainWidget.materialsModel)
                combo.setModel(proxy)
            else:
                return self._createLineEditor(parent, argName)
            return combo
        elif any(argNameL.startswith(v) for v in
                 ['figureerr', 'basefe']):  # mat and bl
            currentElement = None
            for i in range(model.rowCount(parentIndex)):
                fieldName = str(model.index(i, 0, parentIndex).data())
                fieldVal = str(model.index(i, 1, parentIndex).data())
                if fieldName == 'name':
                    currentElement = fieldVal
                    break
            if self.bl is not None:
                allElements = list(self.bl.fenamesToUUIDs.keys())
                if currentElement in allElements:
                    allElements.remove(currentElement)
                combo.addItems(['None'] + allElements)
            elif self.mainWidget is not None:
                proxy = ComboFilterText({currentElement, }, combo)
                proxy.setSourceModel(self.mainWidget.fesModel)
                combo.setModel(proxy)
            else:
                return self._createLineEditor(parent, argName)
            return combo
        elif argName in ('mount', 'mount2', 'mount3', 'yReference'):
            bl = self._beamLine()
            if bl is None:
                return self._createLineEditor(parent, argName)
            combo.addItems(['None'] + list(bl.stagenamesToUUIDs))
            return combo
        elif argNameL == 'kind':  # material and bl
            matKindItems = ['mirror', 'thin mirror',
                            'plate', 'lens', 'grating', 'FZP', 'auto']
#            if str(model.index(0, 0).data()).lower() == 'none':  # material
            if argValue in matKindItems:
                combo.addItems(matKindItems)
            else:  # aperture
                group = QFrame(parent)
                group.setAutoFillBackground(True)
                layout = QHBoxLayout()
                layout.setContentsMargins(2, 2, 2, 2)
                layout.setSpacing(4)
                group.cb = []
                for name in ['left', 'right', 'bottom', 'top']:
                    cb = QCheckBox(name, group)
                    layout.addWidget(cb)
                    group.cb.append(cb)

                layout.addStretch()
                group.setLayout(layout)
                group.setProperty('fieldName', 'kind')
                return group
            return combo
        elif argNameL == 'rmskind':
            combo.addItems(['height', 'slope'])
            return combo
        elif argNameL == 'propagationmode':
            combo.addItems(['wave', 'rays'])
            return combo
        elif argNameL == 'coefficientconvention':
            combo.addItems(['normalized', 'direct'])
            return combo
        elif argNameL in ('surfacehintx', 'surfacehinty'):
            combo.addItems(['flat', 'parabolic', 'circular', 'elliptical',
                            'spline'])
            return combo
        elif 'density' in argName:  # uniformRayDensity would fall under bool
            combo.addItems(['histogram', 'kde'])
            return combo
        elif 'polarization' in argName:  # bl only
            combo.addItems(['horizontal', 'vertical',
                            '+45', '-45', 'left', 'right', 'None'])
            return combo
        elif 'diste' in argNameL:  # source only
            geomSrcItems = ['normal', 'flat', 'lines', 'None']
            if argValue in geomSrcItems:
                combo.addItems(geomSrcItems)
            else:
                combo.addItems(['eV', 'BW'])
            return combo
        elif argNameL.startswith('dist'):
            combo.addItems(['normal', 'flat', 'annulus', 'None'])
            return combo
        elif argNameL == 'shape':  # bl only
            combo.addItems(['rect', 'round'])
            return combo
        elif 'renderstyle' in argNameL:  # bl only
            combo.addItems(['mask', 'blades'])
            return combo
        elif 'table' in argNameL:  # material only
            combo.addItems(['Chantler', 'Chantler total', 'Henke', 'BrCo'])
            return combo
        elif 'data' in argNameL and 'axis' in parentIndexName:  # plot
            combo.addItems(self.mainWidget.fluxDataList)
            return combo
        elif 'geom' in argNameL:  # mat only
            crGeoms = ['Bragg reflected', 'Bragg transmitted',
                       'Laue reflected', 'Laue transmitted',
                       'Fresnel']
            mlGeoms = ['reflected', 'transmitted']
            if argValue in crGeoms:
                combo.addItems(crGeoms)
            elif argValue in mlGeoms:
                combo.addItems(mlGeoms)
            return combo
        elif 'fluxkind' in argNameL:  # plot only
            combo.addItems(['total', 'power', 's', 'p', '+/-45', 'left-right'])
            return combo
        elif 'fluxunit' in argNameL:  # plot only
            combo.addItems(['auto', 'None'])
            return combo
        elif 'aspect' in argNameL:  # plot only
            combo.addItems(['equal', 'auto'])
            return combo
        elif argNameL.endswith('pos'):  # plot only
            combo.addItems(['0', '1'])
            if argName.startswith('e'):
                combo.addItems(['2'])
            return combo
        elif 'precisionopencl' in argNameL:  # bl only
            combo.addItems(['auto', 'float32', 'float64'])
            return combo
        elif 'targetopencl' in argNameL:
            if hasattr(self.mainWidget, 'openClDevList'):
                combo.addItems(self.mainWidget.openClDevList)
                combo.setEditable(True)
                return combo
            else:
                return self._createLineEditor(parent, argName)
        elif argNameL.endswith('label'):  # plot only
            combo.setEditable(True)
            if parentIndexName.lower() in ['xaxis', 'yaxis']:
                combo.addItems(['x', 'y', 'z', 'x\'', 'z\'', 'energy', 'theta',
                                'phi', 'r', 's'])
            elif hasattr(self.mainWidget, 'fluxLabelList'):  # caxis
                combo.addItems(self.mainWidget.fluxLabelList)
            else:
                return self._createLineEditor(parent, argName)
            return combo
        elif 'rayflag' in argNameL:  # plot only
            return make_ray_flag_editor(parent)
        elif argNameL.endswith('unit'):
            combo.setEditable(True)
            if parentIndexName.lower() in ['xaxis', 'yaxis', 'caxis']:
                for i in range(model.rowCount(parentIndex)):
                    fieldName = str(model.index(i, 0, parentIndex).data())
                    fieldVal = str(model.index(i, 1, parentIndex).data())
                    if fieldName == 'label':
                        if fieldVal in ['x', 'y', 'z', 'r', 's']:
                            combo.addItems(self.mainWidget.lengthUnitList)
#                            combo.setModel(self.mainWidget.lengthUnitModel)
                        elif fieldVal in ['x\'', 'z\'', 'theta', 'phi']:
                            combo.addItems(self.mainWidget.angleUnitList)
#                            combo.setModel(self.mainWidget.angleUnitModel)
                        elif fieldVal in ['energy']:
                            combo.addItems(self.mainWidget.energyUnitList)
#                            combo.setModel(self.mainWidget.energyUnitModel)
                        break
                return combo
            else:
                combo.addItems(self.mainWidget.angleUnitList)
                return combo
        elif argNameL in ['filename', 'customfield', 'efficiencyfile']:
            fExts = ["STL"]
            if parentIndex is not None:
                prtItem = model.itemFromIndex(parentIndex)

            if prtItem is None:
                prtItem = model.invisibleRootItem()

            for i in range(prtItem.rowCount()):  # query siblings
                fieldName = str(prtItem.child(i, 0).text())
                what = fieldName.lower()
                if what == 'distributions':
                    fExts = ["NPY", "NPZ"]
                    break
                elif what == 'basefe':
                    fExts = ["All"]
                    break
                elif what == 'efficiency':
                    fExts = ["All"]
                    break
                elif what == 'filamentbeam':
                    fExts = ["All"]
                    break
                elif what == 'materialsindex':
                    fExts = ["H5", "HDF5", "All"]
                    break
            editor = QLineEdit(parent)
            editor.setProperty('fieldName', 'filename')
            browseAction = editor.addAction(
                editor.style().standardIcon(QStyle.SP_DialogOpenButton),
                QLineEdit.TrailingPosition)
            browseAction.setToolTip("Browse for a file...")
            browseAction.triggered.connect(
                partial(self.openDialog, index, fExts, what, editor))

            clearAction = editor.addAction(
                editor.style().standardIcon(QStyle.SP_DialogCloseButton),
                QLineEdit.TrailingPosition)
            clearAction.setToolTip("Clear file (set to None)")
            clearAction.setEnabled(False)
            editor.textChanged.connect(
                lambda text: clearAction.setEnabled(
                    bool(text.strip()) and text.strip() != 'None'))
            clearAction.triggered.connect(
                partial(self.setFileEditorValue, editor, 'None'))
            return editor
        elif "from source" in argNameL:
            elList = ['None']
            if self.bl is not None:
                for key, val in self.bl.oesDict.items():
                    oeObj = val[0]
                    if hasattr(oeObj, 'nrays'):  # Source
                        elList.append(oeObj.name)
            combo.addItems(elList)
            return combo

        elif "from oe" in argNameL:
            elList = ['None']
            if self.bl is not None:
                for key, val in self.bl.oesDict.items():
                    oeObj = val[0]
                    if hasattr(oeObj, 'material'):  # OE
                        elList.append(oeObj.name+': local beam')
                        elList.append(oeObj.name+': pitch')
            combo.addItems(elList)
            combo.setMaxVisibleItems(30)
            return combo
        else:
            return self._createLineEditor(parent, argName)

    def openBeamInputDialog(self, index, choices, button):
        def beam_value(selected):
            return repr(selected) if len(selected) > 1 else (
                selected[0] if selected else 'None')

        self.openSelectionDialog(index, choices, button, 'Select input beams',
                                 beam_input_ids, beam_value)

    def openEdgeDialog(self, index, choices, button):
        def edge_names(value):
            edges = str(value).lower()
            return tuple(edge for edge in choices
                         if edges == 'all' or edge.lower() in edges)

        def edge_value(selected):
            if len(selected) == len(choices):
                return 'all'
            edges = ' '.join(edge for edge in choices if edge in selected)
            return edges or 'none'

        self.openSelectionDialog(
            index, choices, button, 'Allow rays beyond selected edges',
            edge_names, edge_value)

    def openSelectionDialog(self, index, choices, button, title, parse,
                            formatValue):
        if not index.isValid():
            return
        selected = parse(self._indexRawValue(QModelIndex(index)))
        dialog = QDialog(button.window())
        dialog.setWindowTitle(title)
        layout = QVBoxLayout(dialog)
        items = QListWidget(dialog)
        for name in choices:
            item = QListWidgetItem(name, items)
            item.setCheckState(Qt.Checked if name in selected else Qt.Unchecked)
        selected = [name for name in selected if name in choices]

        def change_selection(item):
            name = item.text()
            if item.checkState() == Qt.Checked:
                selected.append(name)
            elif name in selected:
                selected.remove(name)

        def apply_selection():
            if not index.isValid():
                return
            modelIndex = QModelIndex(index)
            current = parse(self._indexRawValue(modelIndex))
            if current == tuple(selected):
                return
            self._setModelValue(
                index.model(), modelIndex, formatValue(selected))

        items.itemChanged.connect(change_selection)
        layout.addWidget(items)
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Apply |
            QDialogButtonBox.Cancel, dialog)
        buttons.button(QDialogButtonBox.Apply).clicked.connect(apply_selection)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        dialog.accepted.connect(apply_selection)
        layout.addWidget(buttons)
        dialog.exec()
        dialog.deleteLater()

    def _collect_sibling_output_beams(self, model, index):
        hiddenBeams = set()
        parentIndex = index.parent()
        if not parentIndex.isValid():
            return hiddenBeams

        methodIndex = parentIndex.parent()
        if not methodIndex.isValid():
            return hiddenBeams

        methodItem = model.itemFromIndex(methodIndex)
        if methodItem is None:
            return hiddenBeams

        for i in range(methodItem.rowCount()):
            sectionItem = methodItem.child(i, 0)
            if sectionItem is None or str(sectionItem.text()) != 'output':
                continue
            for j in range(sectionItem.rowCount()):
                beamItem = sectionItem.child(j, 1)
                if beamItem is not None:
                    hiddenBeams.add(str(beamItem.text()))
            break

        return hiddenBeams

    def setEditorData(self, editor, index):
        value = index.data()
        if isinstance(editor, QComboBox):
            if editor.property('fieldName') == 'positionRoll':
                from ...backends import raycing
                rawValue = self._indexRawValue(index)
                angle = raycing.auto_units_angle(raycing.parametrize(rawValue))
                idx = next(
                    (i for i in range(editor.count())
                     if isinstance(angle, Real) and isclose(
                         angle, raycing.auto_units_angle(editor.itemData(i)),
                         rel_tol=0, abs_tol=1e-9)),
                    -1)
                editor.setCurrentIndex(idx)
                if idx < 0:
                    editor.setEditText(str(rawValue))
                editor.setProperty('initialText', editor.currentText())
                return
            idx = editor.findText(value)
            fieldName = str(index.sibling(index.row(), 0).data())
            if idx < 0 and fieldName.lower().endswith('unit'):
                normalized = normalize_mu(value)
                idx = next(
                    (i for i in range(editor.count())
                     if normalize_mu(editor.itemText(i)) == normalized),
                    -1)
            if idx >= 0:
                editor.setCurrentIndex(idx)
            elif editor.isEditable():
                editor.setEditText(value)
        elif isinstance(editor, QLineEdit):
            editor.setText(str(self._indexRawValue(index)))
        elif editor.property('fieldName') == 'kind':
            for cb in editor.cb:
                cb.setChecked(str(cb.text()) in value)
        elif editor.property('fieldName') == 'rayflag':
            for cb in editor.cb:
                cb[0].setChecked(str(cb[1]) in value)

    def _setModelValue(self, model, index, value):
        if hasattr(model, 'itemFromIndex'):
            item = model.itemFromIndex(index)
            if item is not None:
                signalsBlocked = model.signalsBlocked()
                model.blockSignals(True)
                try:
                    item.setData(value, RAW_VALUE_ROLE)
                finally:
                    model.blockSignals(signalsBlocked)
        model.setData(index, value)

    def setModelData(self, editor, model, index):
        if isinstance(editor, QComboBox):
            value = editor.currentText()
            if editor.property('fieldName') == 'positionRoll':
                if value == editor.property('initialText'):
                    return
                if (editor.isEditable() and
                        not editor.lineEdit().hasAcceptableInput()):
                    return
                idx = editor.findText(value)
                if idx >= 0:
                    value = editor.itemData(idx)
                self._setModelValue(model, index, value)
                editor.setProperty('initialText', editor.currentText())
            else:
                self._setModelValue(model, index, value)
        elif isinstance(editor, QLineEdit):
            if editor.validator() is not None and\
                    not editor.hasAcceptableInput():
                return
            value = editor.text()
            argName = str(index.sibling(index.row(), 0).data())
            inputTypes = _argument_input_types(argName)
            memberTypes = _sequence_member_types(inputTypes)
            if 'integer' in inputTypes or 'integer' in memberTypes:
                from ...backends import raycing
                parsed = raycing.parametrize(value)
                if isinstance(parsed, (list, tuple)) and 'integer' in memberTypes:
                    parsed = type(parsed)(int(item) for item in parsed)
                elif isinstance(parsed, Real) and 'integer' in inputTypes:
                    parsed = int(parsed)
                value = str(parsed)
            if editor.property('fieldName') == 'filename' and not value.strip():
                value = 'None'
            self._setModelValue(model, index, value)
        elif isinstance(editor, QPushButton):
            pass
        elif editor.property('fieldName') == 'kind':
            text = "["
            for cb in editor.cb:
                if cb.isChecked():
                    text += "'{}',".format(cb.text())
            text = text.strip(",")
            text += "]"
            self._setModelValue(model, index, text)
        elif editor.property('fieldName') == 'rayflag':
            text = "("
            for cb in editor.cb:
                if cb[0].isChecked():
                    text += "{},".format(cb[1])
#            text = text.strip(",")
            text += ")"
            self._setModelValue(model, index, text)

    def updateEditorGeometry(self, editor, option, index):
        editor.setGeometry(option.rect)

    def setFileEditorValue(self, editor, value):
        editor.setText(value)
        self.commitData.emit(editor)

    def openDialog(self, index, fileFormats, what, editor=None):
        from ...gui.commons import config

        targetIndex = QPersistentModelIndex(index)
        dialogParent = editor.window() if editor is not None else self.parent()
        openDialog = QFileDialog(dialogParent)
        openDialog.setFileMode(QFileDialog.ExistingFile)
        openDialog.setAcceptMode(QFileDialog.AcceptOpen)
        formats = [fmt for fmt in fileFormats if fmt.lower() != 'all']
        filters = []
        if formats:
            exts = " ".join(formats)
            mask = " ".join(f"*.{fmt.lower()}" for fmt in formats)
            filters.append(f"{exts} files ({mask})")
        if any(fmt.lower() == 'all' for fmt in fileFormats):
            filters.append("All files (*)")
        if not filters:
            filters.append("All files (*)")
        openDialog.setNameFilters(filters)

        section = 'Inspector'
        if config.configPaths.has_option(section, what):
            path = config.configPaths.get(section, what)
            d = osp.dirname(path)
            openDialog.setDirectory(d)

        accepted = openDialog.exec_()
        selectedFiles = openDialog.selectedFiles() if accepted else []
        openDialog.deleteLater()
        if selectedFiles and targetIndex.isValid():
            openFileName = selectedFiles[0]
            if openFileName:
                self._setModelValue(
                    targetIndex.model(), QModelIndex(targetIndex), openFileName)
                config.put(config.configPaths, section, what, openFileName)
                config.write_configs()

    def openDictDialog(self, index, hint):
        try:
            dialog = DictEditorDialog(
                self._indexRawValue(index), hint, bl=self._beamLine(),
                excludeRefs=self._excludedReferenceValues(index, hint),
                parent=self.parent(), formatDisplay=self.formatDisplay)
        except (ArithmeticError, TypeError, ValueError) as error:
            QMessageBox.warning(self.parent(), 'Invalid values', str(error))
            return
        if dialog.exec_():
            valueText = dialog.serialized_value()
            self._setModelValue(index.model(), index, valueText)


class ScanTargetDelegate(DynamicArgumentDelegate):
    """Editors for beam, beam-dependent source, and ray-state columns."""

    def __init__(self, beam_names, sources, plots_by_beam=None, parent=None):
        super().__init__(parent=parent)
        self.beamNames = list(beam_names)
        self.sources = list(sources)
        self.plotsByBeam = dict(plots_by_beam or {})

    def createEditor(self, parent, option, index):
        if index.column() == 2:
            editor = make_ray_flag_editor(parent)
            for check_box, _ in editor.cb:
                check_box.toggled.connect(
                    lambda checked, widget=editor:
                    self.commitData.emit(widget))
            return editor

        editor = QComboBox(parent)
        if index.column() == 0:
            editor.addItems(self.beamNames)
        else:
            editor.addItems(self.sources)
            beam = str(index.sibling(index.row(), 0).data() or '')
            for plot_name in self.plotsByBeam.get(beam, ()):
                for suffix in ('image', 'pickle'):
                    editor.addItem(f'{plot_name}.{suffix}')
                    row = editor.count() - 1
                    editor.model().item(row).setEnabled(False)
                    editor.setItemData(
                        row, 'Plot saving is not available yet',
                        Qt.ToolTipRole)
        editor.activated.connect(lambda _: self.commitData.emit(editor))
        return editor

    def setEditorData(self, editor, index):
        if isinstance(editor, QComboBox):
            return super().setEditorData(editor, index)
        try:
            flags = ast.literal_eval(str(index.data()))
        except (SyntaxError, ValueError):
            flags = ()
        if isinstance(flags, int):
            flags = (flags,)
        selected = set(flags)
        if 4 in selected:
            selected.update((1, 2, 3))
        if any(flag < 0 for flag in selected):
            selected.add(0)
        for check_box, flag in editor.cb:
            check_box.blockSignals(True)
            check_box.setChecked(flag in selected)
            check_box.blockSignals(False)


class MultiColumnFilterProxy(QSortFilterProxyModel):
    """Fields must be a dictionary {column: "filterValue"}"""
    def __init__(self, fields=None, parent=None):
        super().__init__(parent)
        self.fields = {} if fields is None else dict(fields)

    def setColumnFilter(self, fields):
        self.fields.update(fields)
        self.invalidateFilter()

    def filterAcceptsRow(self, row, parent):
        model = self.sourceModel()
        output = []
        for key, value in self.fields.items():
            tabIndex = model.index(row, key, parent)
            output.append(value is None or str(value) in
                          str(model.data(tabIndex)))

        return all(output)


class ComboBoxFilterProxyModel(QSortFilterProxyModel):
    def filterAcceptsRow(self, source_row, source_parent):
        # Skip the top element (row 0)
        if source_row == 0:
            return False
        return True


class ComboFilterText(QSortFilterProxyModel):
    def __init__(self, hiddenText, parent=None):
        super().__init__(parent)
        self.hiddenText = set(hiddenText)

    def filterAcceptsRow(self, row, parent):
        index = self.sourceModel().index(row, 0, parent)
        text = self.sourceModel().data(index)
        return text not in self.hiddenText


class StateButtons(QFrame):
    statesActive = Signal(list)

    def __init__(self, parent, names, active=None):
        """
        *names*: a list of any objects that will be displayed as str(object),

        *active*: a subset of names that will be displayed as checked,

        The signal *statesActive* is emitted on pressing a button. It sends a
        list of selected names, as a subset of *names*.
        """

        super().__init__(parent)
        self.names = names
        self.buttons = []
        layout = QHBoxLayout()
        styleSheet = """
        QPushButton {
            border-style: outset;
            border-width: 2px;
            border-radius: 5px;
            border-color: lightsalmon;}
        QPushButton:checked {
            border-style: inset;
            border-width: 2px;
            border-radius: 5px;
            border-color: lightgreen;}
        QPushButton:hover {
            border-style: solid;
            border-width: 2px;
            border-radius: 5px;
            border-color: lightblue;}
        """
        for name in names:
            strName = str(name)
            but = QPushButton(strName)
            but.setCheckable(True)

            bbox = but.fontMetrics().boundingRect(strName)
            but.setFixedSize(bbox.width()+12, bbox.height()+4)
            # but.setToolTip("go to the key frame")
            but.clicked.connect(self.buttonClicked)
            but.setStyleSheet(styleSheet)

            self.buttons.append(but)
            layout.addWidget(but)
        layout.addStretch()
        self.setLayout(layout)

        self.setActive(active)

    def getActive(self):
        return [name for (button, name) in
                zip(self.buttons, self.names) if button.isChecked()]

    def setActive(self, active):
        if not isinstance(active, (list, tuple)):
            return
        for button, name in zip(self.buttons, self.names):
            button.setChecked(name in active)

    def buttonClicked(self, checked):
        self.statesActive.emit(self.getActive())


def print_model(model, label="Model"):
    print(f"--- {label} ---")
    rows = model.rowCount()
    cols = model.columnCount()
    for row in range(rows):
        row_data = []
        for col in range(cols):
            index = model.index(row, col)
            data = model.data(index)
            row_data.append(str(data))
        print(f"Row {row}: {row_data}")

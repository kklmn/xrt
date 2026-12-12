# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 13:28:37 2026

"""

import re
import copy
import numpy as np
from datetime import datetime
from functools import partial
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.colors import TABLEAU_COLORS

from ...commons import qt, config, ext
from .._constants import DISPLAY_NUMBER_FORMAT
from .._utils import is_aperture, is_screen, is_parametric_oe, is_closed_surface

from ....backends import raycing
from ....backends.raycing._flow_utils import _class_from_string
from ....backends.raycing.stages import MountingFrame, Stage
from ....backends.raycing._sets_units import (
    argumentUnitExceptions, argumentUnitContextExceptions)
from ....backends.raycing import materials as rmats
from ....backends.raycing import sources as rs
from ....backends.raycing.myopencl import ALL_CL_DEVICES
from ....multipro import GenericProcessOrThread as GP
from ....runner import RunCardVals
from ....plotter import deserialize_plots
from .scan import (
    SCAN_STAGE_PREFIX, ScanInstructionDialog, find_catalog_property)

__author__ = "Roman Chernikov, Konstantin Klementiev"
__date__ = "27 Jan 2026"

ACCUMULATION_ENABLED = False

oeDiagnosticArgs = ('incoming from', 'center distance (mm)',
                    'grazing angle (°)', 'incidence angle (°)')
_MOUNT_ANGLES = ('pitch', 'roll', 'yaw')
_MOUNT_POSE_FIELDS = ('center', 'x', 'z') + _MOUNT_ANGLES


# Resolve the declared class paths once for both the inspector and Qook trees.
_argumentUnitContextTypes = {
    argName: tuple((_class_from_string(typeName), unit)
                   for typeName, unit in contexts)
    for argName, contexts in argumentUnitContextExceptions.items()}


def _getArgumentUnit(argName, obj=None):
    unit = argumentUnitExceptions.get(str(argName))
    if unit is not None:
        return unit
    for contextType, contextUnit in _argumentUnitContextTypes.get(
            str(argName), ()):
        matches = (issubclass(obj, contextType) if isinstance(obj, type) else
                   isinstance(obj, contextType))
        if matches:
            return contextUnit
    return None


def _format_display_value(value):
    """Format numeric model values compactly without changing their type."""
    if value is None:
        return 'None'
    if isinstance(value, str):
        parsed = raycing.parametrize(value)
        if isinstance(parsed, (float, np.floating)):
            return DISPLAY_NUMBER_FORMAT.format(float(parsed))
        if isinstance(parsed, (list, tuple)):
            return _format_display_value(parsed)
        return value
    if isinstance(value, (float, np.floating)):
        return DISPLAY_NUMBER_FORMAT.format(float(value))
    if isinstance(value, (list, tuple)):
        left, right = ('[', ']') if isinstance(value, list) else ('(', ')')
        items = ', '.join(_format_display_value(item) for item in value)
        return left + items + right
    if isinstance(value, np.ndarray):
        return _format_display_value(value.tolist())
    return str(value)


def _getBeamName(beamModel, elementId, beamType=None):
    if beamModel is None:
        return None
    preferredBeamName = None
    fallbackBeamName = None
    for row in range(beamModel.rowCount()):
        beamItem = beamModel.item(row, 0)
        typeItem = beamModel.item(row, 1)
        ownerItem = beamModel.item(row, 2)
        if beamItem is None or ownerItem is None:
            continue
        if str(ownerItem.text()) != str(elementId):
            continue

        beamName = str(beamItem.text())
        currentBeamType = str(typeItem.text()) if typeItem is not None else ''
        if beamType is not None:
            if currentBeamType == str(beamType):
                return beamName
            continue

        if fallbackBeamName is None:
            fallbackBeamName = beamName
        if currentBeamType == 'beamGlobal':
            preferredBeamName = beamName
            break
    return preferredBeamName or fallbackBeamName


def _getBeamTag(beamModel, beamName):
    if beamModel is None or beamName is None:
        return []
    if raycing.is_sequence(beamName) and len(beamName) == 2:
        return tuple(beamName)
    beams = beamModel.findItems(str(beamName), column=0)
    beamTag = []
    for bItem in beams:
        row = bItem.row()
        typeItem = beamModel.item(row, 1)
        ownerItem = beamModel.item(row, 2)
        if typeItem is None or ownerItem is None:
            continue
        beamTag = (str(ownerItem.text()), str(typeItem.text()))
        break
    return beamTag


class InstanceInspector(qt.QDialog):
    """
    This is a basic version of element editor.
    """
    propertiesChanged = qt.Signal(dict)
    scanCreated = qt.Signal(dict)
    plotConfigCreated = qt.Signal(dict)

    def __init__(self, parent=None, dataDict={}, initDict={},
                 epicsDict={}, viewOnly=False, beamLine=None,
                 categoriesDict=None, transformDict=None):
        super().__init__(parent)
        self.setAttribute(qt.Qt.WA_DeleteOnClose)
        self.windowTitleStr =\
            "{} Live Object Properties".format(dataDict.get('name'))
        if viewOnly:
            self.windowTitleStr += ' - Static Mode - View Only'
        self.setWindowTitle(self.windowTitleStr)
        self.comboDelegate = qt.DynamicArgumentDelegate(
            bl=beamLine, mainWidget=self,
            formatDisplay=lambda _name, value: _format_display_value(value))
        self.model = qt.QStandardItemModel()
        self.modelRoot = self.model.invisibleRootItem()
        self.original_data = raycing.OrderedDict()
        headerLine = ["Property", "Value"]
        self.viewOnly = viewOnly
        self.read_only_color = qt.QColor('#E0F7FA')
        self.liveUpdateEnabled = True
        self.widgetType = 'oe'
        self.objectFlag = qt.Qt.ItemFlags(0)
        self.paramFlag = qt.Qt.ItemFlags(
            qt.Qt.ItemIsEnabled | qt.Qt.ItemIsSelectable)
        self.valueFlag = qt.Qt.ItemFlags(
            qt.Qt.ItemIsEnabled | qt.Qt.ItemIsEditable |
            qt.Qt.ItemIsSelectable)
        self.checkFlag = qt.Qt.ItemFlags(
            qt.Qt.ItemIsEnabled | qt.Qt.ItemIsUserCheckable |
            qt.Qt.ItemIsSelectable)
        self.dynamicPlotWidget = None

        elementId = dataDict.get('uuid')
        self.elementId = elementId
        self.elementName = dataDict.get('name', elementId)
        self.beamLine = beamLine
        self.transformDict = transformDict
        self.editorObject = self.editor_object(elementId)
        elementLine = beamLine.oesDict.get(elementId) if\
            beamLine is not None else None
        if categoriesDict is not None and elementLine is not None and\
                elementLine[-1] != 0:
            dataDict = dataDict.copy()
            dataDict.update({arg: '—' for arg in oeDiagnosticArgs})
            categoriesDict = categoriesDict.copy()
            currentDiagnostics = tuple(categoriesDict.get('Diagnostic', ()))
            categoriesDict['Diagnostic'] = currentDiagnostics + tuple(
                arg for arg in oeDiagnosticArgs if
                arg not in currentDiagnostics)
        epicsTree = None
        if epicsDict:
            epicsTree = epicsDict.pv_map.get(elementId)
            if epicsTree:
                headerLine.append('EPICS PV')

        self.model.setHorizontalHeaderLabels(headerLine)
        self.itemGroups = {}
        self.categoriesDict = categoriesDict
        # We can pass different categories at init for oes/sources/mats
        if categoriesDict is not None:
            for groupName in categoriesDict.keys():
                self.itemGroups[groupName] = self.add_prop(
                        self.modelRoot, groupName)
            self.itemGroups['Other'] =\
                self.add_prop(self.modelRoot, 'Other')

        isStage = isinstance(self.editorObject, MountingFrame)
        for key, value in dataDict.items():
            if isStage and key == 'uuid':
                continue
            if categoriesDict is not None:
                for igName, igSet in categoriesDict.items():
                    if key in igSet:
                        parentItem = self.itemGroups.get(igName)
                        break
                else:
                    parentItem = self.itemGroups.get('Other')
            else:
                parentItem = self.modelRoot

            if key == 'blades':
                self.add_blades_params(parentItem, value, epicsTree)
            elif key in ['center']:
                if initDict.get(key) is not None:
                    spVal = raycing.parametrize(initDict.get(key))
                else:
                    spVal = value.strip('([])').split(",")

                for field, val in zip(['x', 'y', 'z'], spVal):
                    nkey = f"{key}.{field}"
                    nvalue = str(val).strip()
                    if epicsTree is not None:
                        epv = epicsTree.get(nkey)
                    else:
                        epv = None
                    self.add_param(parentItem, nkey, nvalue, epv=epv)
                    self.original_data[nkey] = nvalue
                if not isStage:
                    self.add_param(parentItem, f"{key} rbk", value)

            elif key in ['limPhysX', 'limPhysY', 'limPhysX2', 'limPhysY2',
                         'limOptX', 'limOptY', 'limOptX2', 'limOptY2']:
                spVal = raycing.parametrize(value)
                if spVal is None:
                    self.add_param(parentItem, key, value)
                    self.original_data[key] = str(value)
                else:
                    if (raycing.is_sequence(spVal[0]) and
                            raycing.is_sequence(spVal[1])):
                        cs = getattr(self.editorObject, 'curSurface', 0)
                        spVal = [spVal[0][cs], spVal[1][cs]]
                    for field, val in zip(['lmin', 'lmax'], spVal):
                        nkey = f"{key}.{field}"
                        nvalue = str(val).strip()
                        if epicsTree is not None:
                            epv = epicsTree.get(nkey)
                        else:
                            epv = None
                        self.add_param(parentItem, nkey, nvalue, epv=epv)
                        self.original_data[nkey] = nvalue
            else:
                if epicsTree is not None:
                    epv = epicsTree.get(key)
                else:
                    epv = None
                self.original_data[key] = str(value)
                if key in raycing.derivedArgSet and not isStage:
                    spVal = raycing.parametrize(initDict.get(key))
                    rawValue = getattr(self.editorObject, f'_{key}', None)
                    if key in raycing.calculatedArgSet and\
                            isinstance(rawValue, (list, tuple)):
                        spVal = copy.deepcopy(rawValue)
                    if spVal is None:
                        spVal = value
                    self.original_data[key] = str(spVal)
                    self.add_param(parentItem, key, spVal, epv=epv)
                    self.add_param(parentItem, f"{key} rbk", value)
                elif hasattr(self.editorObject, f'_{key}Init'):
                    spVal = copy.deepcopy(
                        getattr(self.editorObject, f'_{key}Init'))
                    self.original_data[key] = str(spVal)
                    child0, child1 = self.add_param(
                        parentItem, key, spVal, epv=epv)
                    qt.set_param_tooltip(
                        child0, child1, key,
                        _getArgumentUnit(key, self.editorObject),
                        calculated=value)
                else:
                    c0, c1 = self.add_param(parentItem, key, value, epv=epv)
                    self.add_combobox_tooltip(self.model, key, c0, c1)
                    if key in ['x', 'z']:
                        self.add_param(parentItem, f"{key} rbk", value)

#        for item in self.itemGroups.values():
        self.changed_data = {}
        self._pose_mounted = False
        self.refresh_mounted_pose()
        self.model.itemChanged.connect(self.on_item_changed)
        self.highlight_color = qt.QColor("#fffacd")

#        self.table = qt.QTableView()
        self.table = qt.QTreeView()
        self.table.setModel(self.model)
#        self.table.horizontalHeader().setStretchLastSection(True)
#        self.table.resizeRowsToContents()
        self.table.setAlternatingRowColors(True)
        self.table.setContextMenuPolicy(qt.Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(
                self.show_context_menu)
        self.table.expandAll()
        self.table.setUniformRowHeights(False)
#        self.table.setStyleSheet("""
#            QHeaderView::section {
#                background-color: #002080;
#                color: white;
#            }
#            """)
        self.openClDevList = list(ALL_CL_DEVICES.keys())
        self.table.setItemDelegateForColumn(1, self.comboDelegate)
#        self.table.expanded.connect(
#            lambda _index: self.table.resizeColumnToContents(0))
#        self.table.expandToDepth(2)  # or restore expansion state
#        qt.QTimer.singleShot(0, lambda: self.table.resizeColumnToContents(0))

        if all(arg in dataDict for arg in oeDiagnosticArgs):
            self.update_param((elementId, None, None))

        # Buttons
        self.button_box = qt.QDialogButtonBox()
        self.ok_button = self.button_box.addButton(
                "OK", qt.QDialogButtonBox.AcceptRole)
        if not viewOnly:
            self.apply_button = self.button_box.addButton(
                    "Apply", qt.QDialogButtonBox.ApplyRole)
            self.cancel_button = self.button_box.addButton(
                    "Cancel", qt.QDialogButtonBox.RejectRole)
            self.apply_button.clicked.connect(self.apply_changes)
            self.cancel_button.clicked.connect(self.reject)

        self.button_box.accepted.connect(self.on_ok_clicked)
        self.ok_button.clicked.connect(self.accept)

        layout = qt.QHBoxLayout(self)

        widgetL = qt.QWidget()
        layoutL = qt.QVBoxLayout(widgetL)
        layoutL.addWidget(self.table)
        layoutL.addWidget(self.button_box)

        if self.beamLine is None:
            self.liveUpdateEnabled = False
            self.dynamicPlotWidget = None
        elif self.beamLine.materialsDict.get(elementId) is not None:
            self.widgetType = 'mat'
            self.dynamicPlotWidget = Curve1dWidget(
                beamLine=beamLine, elementId=elementId)
        elif self.beamLine.fesDict.get(elementId) is not None:
            self.widgetType = 'fe'
            self.dynamicPlotWidget = SurfacePlotWidget(
                    beamLine=beamLine, elementId=elementId)
        elif isStage or self.beamLine.beamsDictU.get(elementId) is None:
            self.liveUpdateEnabled = False
            self.dynamicPlotWidget = None
        else:  # create dynamicPlotWidget
            plotDefArgs = dict(raycing.get_params("xrt.plotter.XYCPlot"))
            axDefArgs = dict(raycing.get_params("xrt.plotter.XYCAxis"))
            plotProps = plotDefArgs
            axHints = {'xaxis': {'label': 'x', 'unit': 'mm'},
                       'yaxis': {'label': 'y', 'unit': 'mm'},
                       'caxis': {'label': 'energy', 'unit': 'eV'}}

            beamDict = self.beamLine.beamsDictU.get(elementId)
            realBeamKeys = [beamKey for beamKey in beamDict.keys()
                            if beamKey != 'beamAbsorb']
            for beamKey in ['beamLocal2', 'beamLocal', 'beamGlobal']:
                if beamKey in realBeamKeys:
                    defBeam = beamKey
                    break
            else:
                defBeam = realBeamKeys[0]
            plotProps['beam'] = (elementId, defBeam)
            oeLine = self.beamLine.oesDict.get(elementId)
            oeObj = oeLine[0] if oeLine is not None else None

            if is_screen(oeObj) or is_aperture(oeObj):
                axHints['yaxis']['label'] = r"z"
            elif is_parametric_oe(oeObj):
                if is_closed_surface(oeObj):
                    axHints['xaxis'] = {'label': 'phi', 'unit': 'rad'}
                    axHints['yaxis'] = {'label': 's', 'unit': 'mm'}
                else:
                    axHints['xaxis'] = {'label': 'x', 'unit': 'mm'}
                    axHints['yaxis'] = {'label': 'y', 'unit': 'mm'}
                plotProps['aspect'] = 'auto'
            elif defBeam.endswith('lobal'):
                axHints['yaxis']['label'] = r"z"
            elif len(realBeamKeys) > 1:
                axHints['yaxis']['label'] = r"y"
                plotProps['aspect'] = 'auto'
            else:
                axHints['yaxis']['label'] = r"z"

            for pname in ['xaxis', 'yaxis', 'caxis']:
                plotProps[pname] = copy.deepcopy(axDefArgs)
                plotProps[pname].update(axHints[pname])

            hiddenProps = {'xPos', 'yPos', 'ePos', 'contourLevels',
                           'contourColors', 'contourFmt', 'contourFactor',
                           'saveName', 'persistentName', 'oe',
                           'raycingParam',
                           'beamState', 'beamC', 'useQtWidget', 'title',
                           # 'rayFlag',
                           'density', 'outline', 'fluxUnit',
                           'beamAbsorb', 'name'}

            self.dynamicPlotWidget = ConfigurablePlotWidget(
                    plotProps, parent=self, viewOnly=viewOnly,
                    beamLine=self.beamLine,
                    plotId=self.elementId,
                    hiddenProps=hiddenProps,
                    allowAddToPlots=True)
            self.dynamicPlotWidget.addToPlotsRequested.connect(
                    self.plotConfigCreated.emit)

        if self.dynamicPlotWidget is not None:
            splitter = qt.QSplitter()
            splitter.setChildrenCollapsible(False)
            splitter.addWidget(widgetL)
            splitter.addWidget(self.dynamicPlotWidget)
            if hasattr(self.dynamicPlotWidget, 'rWidget'):
                splitter.addWidget(self.dynamicPlotWidget.rWidget)
            layout.addWidget(splitter)
        else:
            layout.addWidget(widgetL)

        self.edited_data = {}
        self.scanItems = []

    def editor_object(self, elementId):
        if self.beamLine is None:
            return None
        if elementId in self.beamLine.oesDict:
            return self.beamLine.oesDict[elementId][0]
        if elementId in self.beamLine.materialsDict:
            return self.beamLine.materialsDict[elementId]
        if elementId in self.beamLine.fesDict:
            return self.beamLine.fesDict[elementId]
        return self.beamLine.stagesDict.get(elementId)

    def getArgumentEditorHint(self, argName, index=None):
        return raycing.get_argument_editor_hint(self.editorObject, argName)

    def add_blades_params(self, parentItem, value, epicsTree):
        blades = value if isinstance(value, dict) else\
            raycing.parametrize(value)
        if not isinstance(blades, dict):
            blades = {}
        for field in ['left', 'right', 'bottom', 'top']:
            nkey = f"blades.{field}"
            nvalue = blades.get(field, None)
            nvalue = '0.0' if nvalue is None else str(nvalue)
            epv = epicsTree.get(nkey) if epicsTree is not None else None
            child0, child1 = self.add_param(parentItem, nkey, nvalue, epv=epv)
            self.configure_blade_row(child0, child1,
                                     blades.get(field) is not None)
            self.original_data[nkey] = \
                nvalue if blades.get(field) is not None else None
        self.add_param(parentItem, "blades rbk", value)

    def configure_blade_row(self, keyItem, valueItem, isEnabled):
        keyItem.setFlags(self.checkFlag)
        keyItem.setCheckable(True)
        keyItem.setCheckState(qt.Qt.Checked if isEnabled else qt.Qt.Unchecked)
        valueItem.setEditable(not self.viewOnly and isEnabled)

    def is_blade_row(self, item):
        rowItem = item if item.column() == 0 else item.parent().child(
            item.row(), 0)
        return rowItem is not None and str(rowItem.text()).startswith('blades.')

    def add_prop(self, parent, propName):
        """Add non-editable Item"""
        child0 = qt.QStandardItem(str(propName))
        child0.setFlags(self.paramFlag)
        child1 = qt.QStandardItem()
        child1.setFlags(self.paramFlag)
        child0.setDropEnabled(False)
        child0.setDragEnabled(False)
        child0.setBackground(qt.QColor("#001a66"))   # dark blue
        child0.setForeground(qt.QColor("white"))     # font color
        child1.setBackground(qt.QColor("#001a66"))   # dark blue
        parent.appendRow([child0, child1])
        return child0

    def add_param(self, parent, paramName, value, epv=None, source=None,
                  unit=None):
        """Add a pair of Parameter-Value Items"""
        child0 = qt.QStandardItem(str(paramName))
        child0.setFlags(self.paramFlag)
        editorHint = self.getArgumentEditorHint(paramName)
        child1 = qt.QStandardItem()
        qt.set_param_tooltip(
            child0, child1, paramName,
            _getArgumentUnit(paramName, self.editorObject),
            obj=self.editorObject)
        if editorHint is not None:
            child0.setData(editorHint, qt.EDITOR_HINT_ROLE)
            child1.setData(editorHint, qt.EDITOR_HINT_ROLE)

        if str(paramName) == 'name' or paramName.endswith('rbk') or\
                parent is self.itemGroups.get('Diagnostic'):
            ch1flag = self.paramFlag
        elif str(paramName) in ['uuid']:
            ch1flag = self.objectFlag
        else:
            ch1flag = self.valueFlag

        child1.setFlags(ch1flag)

        stageReadOnly = (
            isinstance(self.editorObject, MountingFrame) and
            self.editorObject.mount is not None and
            paramName.split('.')[0] in _MOUNT_POSE_FIELDS)
        if self.viewOnly or stageReadOnly:
            child1.setEditable(False)

        if stageReadOnly or paramName.endswith('rbk') or\
                parent is self.itemGroups.get('Diagnostic'):
            child1.setBackground(self.read_only_color)
            child0.setBackground(self.read_only_color)

        if unit is not None:
            child1u = qt.QStandardItem(str(unit))
            child1u.setFlags(self.valueFlag)
#            child1u.setEditable(not self.viewOnly)

        if epv is not None:
            child1e = qt.QStandardItem(str(epv))
            child1e.setFlags(self.valueFlag)
            child1e.setEditable(False)

        child0.setDropEnabled(False)
        child0.setDragEnabled(False)
        self.set_param_item_value(child1, paramName, value)
        row = [child0, child1]
        if unit is not None:
            row.append(child1u)
        if epv is not None:
            row.append(child1e)

        if not isinstance(source, qt.QStandardItem):
            parent.appendRow(row)
        else:
            parent.insertRow(source.row() + 1, row)

        return child0, child1

    def set_param_item_value(self, item, paramName, value):
        editorHint = item.data(qt.EDITOR_HINT_ROLE)
        rawValue = raycing.serialize_editor_value(
            value, editorHint, getattr(self, 'beamLine', None))
        if paramName in ('saveName', 'persistentName') or (
                isinstance(editorHint, dict) and
                editorHint.get('editor') == 'dict'):
            displayValue = rawValue
        else:
            displayValue = _format_display_value(value)

        if value is not None:
            unit = {'RsagFit': 'mm', 'RmerFit': 'mm',
                    'fitRmsError': 'µm'}.get(paramName)
            if unit is not None:
                displayValue += ' ' + unit

        model = item.model()
        signalsBlocked = model.signalsBlocked() if model is not None else None
        if model is not None:
            model.blockSignals(True)
        try:
            item.setData(rawValue, qt.RAW_VALUE_ROLE)
            item.setText(displayValue)
        finally:
            if model is not None:
                model.blockSignals(signalsBlocked)

#    def add_row(self, key, value):
#        key_item = qt.QStandardItem(key)
#        key_item.setEditable(False)
#        val_item = qt.QStandardItem(str(value))
#        val_item.setEditable(not self.viewOnly)
#        self.model.appendRow([key_item, val_item])

    def on_item_changed(self, item):
        if item.column() == 0 and self.is_blade_row(item):
            key = str(item.text())
            parent = item.parent() or item.model().invisibleRootItem()
            valueItem = parent.child(item.row(), 1)
            isEnabled = item.checkState() == qt.Qt.Checked
            valueItem.setEditable(not self.viewOnly and isEnabled)
            if isEnabled:
                value = raycing.parametrize(valueItem.text())
                if value is None:
                    valueItem.setText('0.0')
                    value = 0.0
                self.changed_data[key] = value
            else:
                self.changed_data[key] = None
            self.set_row_highlight(valueItem, True)
            return

        if item.column() != 1:
            return

        row = item.row()
        parent = item.parent() or item.model().invisibleRootItem()
        key = str(parent.child(row, 0).text())
        if key.endswith('rbk') or key in raycing.diagnosticArgs:
            return
        value_str = str(item.text())

        try:
            value = raycing.parametrize(value_str)
        except Exception:
            value = value_str

        original_value = self.original_data.get(key)
        if key.startswith('blades.') and\
                parent.child(row, 0).checkState() != qt.Qt.Checked:
            value_changed = key in self.changed_data
        else:
            value_changed = value_str != original_value

        # Update the changed_data dictionary
        if value_changed:
            self.changed_data[key] = value
            self.set_row_highlight(item, True)
        else:
            self.changed_data.pop(key, None)
            self.set_row_highlight(item, False)

    def set_row_highlight(self, item, highlight=True, *, readOnly=False):
        row = item.row()
        parent = item.parent() or item.model().invisibleRootItem()
        signalsBlocked = item.model().blockSignals(True)
        for col in range(self.model.columnCount()):
            itemH = parent.child(row, col)
            if itemH is None:
                continue
            if highlight:
                itemH.setBackground(self.highlight_color)
            elif readOnly and col < 2:
                itemH.setBackground(self.read_only_color)
            else:
                itemH.setBackground(qt.QBrush(qt.Qt.NoBrush))
        item.model().blockSignals(signalsBlocked)

    def show_context_menu(self, position):
        index = self.table.indexAt(position)
        if not index.isValid():
            return

        menu = qt.QMenu(self.table)
        copy_action = qt.QAction("Copy value", self)
        menu.addAction(copy_action)
        scan_action = None

        targetName = self.elementName
        isStage = isinstance(self.editorObject, Stage)
        if isStage:
            targetName = SCAN_STAGE_PREFIX + self.editorObject.name
        if index.parent().isValid() or isStage:
            keyIndex = index.sibling(index.row(), 0)
            valueIndex = index.sibling(index.row(), 1)
            keyItem = self.model.itemFromIndex(keyIndex)
            valueItem = self.model.itemFromIndex(valueIndex)
            if keyItem is not None and valueItem is not None:
                propName = str(keyItem.text())
                scanProperty = find_catalog_property(
                    self.scanInstructionCatalog(), targetName, propName)
                if scanProperty is not None:
                    scan_action = qt.QAction("Create scan...", self)
                    menu.addAction(scan_action)

        def copy_value():
            value = self.model.itemFromIndex(index).text()
            qt.QApplication.clipboard().setText(value)

        def create_scan():
            parent = self.parent()
            glowObj = getattr(parent, 'blViewer', None) or parent
            dialog = ScanInstructionDialog(
                self.scanInstructionCatalog(), parent=self,
                beam_names=glowObj.customGlWidget.beamline.beamNamesDict,
                scan_targets=glowObj.scanDescription.get('scanTargets', []),
                plots_by_beam=glowObj._scan_plot_names_by_beam(),
                initial_property=(targetName, propName))
            dialog.targetsChanged.connect(glowObj.setScanTargets)
            dialog.scanCreated.connect(self.add_scan_item)
            dialog.exec_()

        copy_action.triggered.connect(copy_value)
        if scan_action is not None:
            scan_action.triggered.connect(create_scan)
        menu.exec_(self.table.viewport().mapToGlobal(position))

    def scanInstructionCatalog(self):
        parent = self.parent()
        try:
            if hasattr(parent, 'scanInstructionCatalog'):
                return parent.scanInstructionCatalog()
        except Exception:
            return []
        glowObj = getattr(parent, 'blViewer', None)
        try:
            if hasattr(glowObj, 'scanInstructionCatalog'):
                return glowObj.scanInstructionCatalog()
        except Exception:
            return []
        return []

    def add_scan_item(self, item):
        self.scanItems.append(copy.deepcopy(item))
        self.scanCreated.emit(item)

    def on_ok_clicked(self):
        self.apply_changes()  # apply changes before accepting
        self.accept()

    def apply_changes(self):  # test vs. materials viewer
        if not self.changed_data:
            return  # nothing to do

        changedData = self.collapse_compound_changes(copy.deepcopy(
            self.changed_data))
        self.propertiesChanged.emit(changedData)

        if isinstance(self.editorObject, MountingFrame):
            self.changed_data.clear()
            self.refresh_mounted_pose()
        elif self.widgetType == 'oe':
            for row in range(self.modelRoot.rowCount()):
                catItem = self.modelRoot.child(row, 0)
                for j in range(catItem.rowCount()):
                    key = str(catItem.child(j, 0).text())
                    if key in self.changed_data:
                        new_value = self.changed_data[key]
                        if key.startswith('blades.') and new_value is None:
                            self.original_data[key] = None
                        else:
                            self.original_data[key] = str(new_value)
                            self.set_param_item_value(
                                catItem.child(j, 1), key, new_value)
                        self.set_row_highlight(catItem.child(j, 0), False)
            self.refresh_mounted_pose()
        elif self.widgetType in ['mat', 'fe']:
            rootItem = self.modelRoot
            for j in range(rootItem.rowCount()):
                key = str(rootItem.child(j, 0).text())
                if key in self.changed_data:
                    new_value = self.changed_data[key]
                    self.original_data[key] = str(new_value)
                    self.set_param_item_value(
                        rootItem.child(j, 1), key, new_value)
                    self.set_row_highlight(rootItem.child(j, 0), False)
        self.changed_data.clear()

    def collapse_compound_changes(self, changedData):
        bladeKeys = [key for key in changedData if
                     key.startswith('blades.')]
        if bladeKeys:
            blades = {}
            for field in ['left', 'right', 'bottom', 'top']:
                itemValue = changedData.get(
                    f'blades.{field}', raycing.parametrize(
                        self.original_data.get(f'blades.{field}', 'None')))
                if itemValue is not None:
                    blades[field] = itemValue
            changedData['blades'] = blades
            for key in bladeKeys:
                changedData.pop(key, None)
        return changedData

    def refresh_mounted_pose(self):
        """Refresh stage settings and mounted pose readbacks."""
        obj = self.editorObject
        if isinstance(obj, MountingFrame):
            values = raycing.get_init_kwargs(obj, compact=False)
            values.update(zip(('center.x', 'center.y', 'center.z'), obj.center))
            for row in range(self.modelRoot.rowCount()):
                keyItem = self.modelRoot.child(row, 0)
                key = keyItem.text()
                if key not in values:
                    continue
                poseField = key.split('.')[0] in _MOUNT_POSE_FIELDS
                readOnly = poseField and obj.mount is not None
                if key in self.changed_data and not readOnly:
                    continue
                value = values[key]
                kind = raycing.ref_kind_for_arg(key)
                if kind is not None:
                    value = raycing.normalize_ref(
                        value, self.beamLine, kind, target='display')
                valueItem = self.modelRoot.child(row, 1)
                self.set_param_item_value(valueItem, key, value)
                self.original_data[key] = str(value)
                self.changed_data.pop(key, None)
                if poseField:
                    valueItem.setEditable(not self.viewOnly and not readOnly)
                self.set_row_highlight(keyItem, False, readOnly=readOnly)
            return
        mounted = getattr(obj, 'mount', None) is not None
        if not mounted and not self._pose_mounted:
            return
        self._pose_mounted = mounted

        parent = self.itemGroups.get('Position', self.modelRoot)
        signalsBlocked = self.model.blockSignals(True)
        try:
            for row in range(parent.rowCount()):
                label = parent.child(row, 0)
                key = label.text()
                field, _, component = key.removesuffix(' rbk').partition('.')
                if field not in _MOUNT_POSE_FIELDS:
                    continue
                item = parent.child(row, 1)
                readback = key.endswith(' rbk')
                value = getattr(obj, field)
                if mounted and field in _MOUNT_ANGLES:
                    value = f'{_format_display_value(np.degrees(value))} deg'
                if not readback:
                    if not mounted:
                        value = getattr(obj, f'_{field}Init', value)
                    if component:
                        value = raycing.parametrize(value)
                        if isinstance(value, str):
                            value = value.strip('([])').split(',')
                        value = value[raycing.compoundArgs['center'].index(component)]
                    item.setEditable(not mounted and not self.viewOnly)
                    qt.set_param_tooltip(
                        label, item, key, _getArgumentUnit(key, obj))
                    self.original_data[key] = str(value)
                    self.changed_data.pop(key, None)
                    self.set_row_highlight(item, False, readOnly=mounted)
                self.set_param_item_value(item, key, value)
        finally:
            self.model.blockSignals(signalsBlocked)

    def update_param(self, pTuple):
        if pTuple[0] == self.elementId and pTuple[1] in (
                None, 'mount', 'mountOffset', 'rotationSequence', 'positionRoll'):
            self.refresh_mounted_pose()
            self.table.viewport().update()

        if self.beamLine is not None and\
                all(arg in self.original_data for arg in oeDiagnosticArgs):
            incomingIds = []
            flowLine = self.beamLine.flowU.get(self.elementId, {})
            for operation in flowLine.values():
                for incomingId in raycing.beam_input_ids(
                        operation.get('beam')):
                    if (incomingId in self.beamLine.oesDict and
                            incomingId != self.elementId and
                            incomingId not in incomingIds):
                        incomingIds.append(incomingId)

            if pTuple[1] is None or pTuple[0] == self.elementId or\
                    pTuple[0] in incomingIds:
                values = {arg: '—' for arg in oeDiagnosticArgs}
                if len(incomingIds) > 1:
                    values['incoming from'] = ', '.join(
                        self.beamLine.oesDict[source][0].name
                        for source in incomingIds)
                elif len(incomingIds) == 1:
                    incomingObj = self.beamLine.oesDict[incomingIds[0]][0]
                    currentLine = self.beamLine.oesDict.get(self.elementId)
                    currentObj = currentLine[0] if currentLine is not None\
                        else None
                    values['incoming from'] = getattr(
                        incomingObj, 'name', incomingIds[0])
                    try:
                        incomingCenter = np.asarray(
                            incomingObj.center, dtype=float)
                        currentCenter = np.asarray(
                            currentObj.center, dtype=float)
                        displacement = currentCenter - incomingCenter
                        distance = np.linalg.norm(displacement)
                        if np.isfinite(distance):
                            values['center distance (mm)'] = f'{distance:.8g}'

                            mesh = self.transformDict.get(self.elementId) if\
                                self.transformDict is not None else None
                            transform = mesh.transMatrix.get(0) if\
                                mesh is not None else None
                            unresolved = any(raycing.is_auto_align_value(
                                getattr(currentObj, arg)) for arg in (
                                    'pitch', 'roll', 'yaw', 'positionRoll',
                                    'extraPitch', 'extraRoll', 'extraYaw',
                                    'alpha', 'bragg', 'braggOffset',
                                    'cryst1roll', 'cryst2roll', 'cryst2pitch',
                                    'cryst2finePitch') if
                                hasattr(currentObj, arg))

                            if transform is not None and distance > 0 and\
                                    not unresolved:
                                if is_screen(currentObj) or\
                                        is_aperture(currentObj):
                                    localNormal = qt.QVector4D(
                                        0., 1., 0., 0.)
                                else:
                                    localNormal = qt.QVector4D(
                                        0., 0., 1., 0.)
                                globalNormal = transform * localNormal
                                normal = np.array([globalNormal.x(),
                                                   globalNormal.y(),
                                                   globalNormal.z()])
                                normalLength = np.linalg.norm(normal)
                                if np.isfinite(normalLength) and\
                                        normalLength > 0:
                                    sineGrazing = np.clip(abs(np.dot(
                                        displacement / distance,
                                        normal / normalLength)), 0., 1.)
                                    grazing = np.degrees(
                                        np.arcsin(sineGrazing))
                                    values['grazing angle (°)'] =\
                                        f'{grazing:.8g}'
                                    values['incidence angle (°)'] =\
                                        f'{90. - grazing:.8g}'
                    except (AttributeError, TypeError, ValueError):
                        pass

                diagnosticItem = self.itemGroups.get('Diagnostic')
                if diagnosticItem is not None:
                    for row in range(diagnosticItem.rowCount()):
                        keyItem = diagnosticItem.child(row, 0)
                        key = str(keyItem.text())
                        if key in values:
                            self.set_param_item_value(
                                diagnosticItem.child(row, 1), key,
                                values[key])

        parentItem = None
        if pTuple[0] == self.elementId:
            if self._pose_mounted and pTuple[1] in _MOUNT_POSE_FIELDS:
                return
            if self.categoriesDict is not None:
                for igName, igSet in self.categoriesDict.items():
                    if pTuple[1] in igSet:
                        parentItem = self.itemGroups.get(igName)
                        break
                else:
                    parentItem = self.itemGroups.get('Other')
            else:
                parentItem = self.modelRoot
            if parentItem is not None:
                if pTuple[1] == 'blades':
                    blades = pTuple[2] if isinstance(pTuple[2], dict) else\
                        raycing.parametrize(pTuple[2])
                    if not isinstance(blades, dict):
                        blades = {}
                    for field in ['left', 'right', 'bottom', 'top']:
                        for i in range(parentItem.rowCount()):
                            child0 = parentItem.child(i, 0)
                            if str(child0.text()) == f'blades.{field}':
                                child1 = parentItem.child(i, 1)
                                value = blades.get(field, None)
                                if value is not None:
                                    self.set_param_item_value(
                                        child1, f'blades.{field}', value)
                                self.configure_blade_row(
                                    child0, child1, value is not None)
                                break
                    for i in range(parentItem.rowCount()):
                        child0 = parentItem.child(i, 0)
                        if str(child0.text()) == 'blades rbk':
                            self.set_param_item_value(
                                parentItem.child(i, 1), 'blades rbk',
                                pTuple[2])
                            break
                    return
                for i in range(parentItem.rowCount()):
                    child0 = parentItem.child(i, 0)
                    if str(child0.text()) == f'{pTuple[1]} rbk':
                        child1 = parentItem.child(i, 1)
                        self.set_param_item_value(
                            child1, f'{pTuple[1]} rbk', pTuple[2])
                    elif parentItem is self.itemGroups.get('Diagnostic') and\
                            str(child0.text()) == f'{pTuple[1]}':
                        child1 = parentItem.child(i, 1)
                        self.set_param_item_value(child1, pTuple[1], pTuple[2])
                    elif str(child0.text()) == f'{pTuple[1]}' and\
                            pTuple[1] not in raycing.derivedArgSet:
                        child1 = parentItem.child(i, 1)
                        value = getattr(
                            self.editorObject, f'_{pTuple[1]}Init', pTuple[2])
                        self.set_param_item_value(child1, pTuple[1], value)
                        self.original_data[pTuple[1]] = str(value)
                        if hasattr(self.editorObject, f'_{pTuple[1]}Init'):
                            qt.set_param_tooltip(
                                child0, child1, pTuple[1],
                                _getArgumentUnit(pTuple[1], self.editorObject),
                                calculated=pTuple[2])
                        self.changed_data.pop(pTuple[1], None)
                        self.set_row_highlight(child1, False)
                self.table.viewport().update()

    def update_beam(self, beamTag):
        if not self.liveUpdateEnabled:
            return
        updateBeam = getattr(self.dynamicPlotWidget, 'update_beam', None)
        if updateBeam is not None:
            updateBeam(beamTag)

    def add_combobox_tooltip(self, model, arg, c0, c1):
        signalsBlocked = model.blockSignals(True)
        try:
            self.comboDelegate.setComboTooltip(c0, c1)
        finally:
            model.blockSignals(signalsBlocked)


class ConfigurablePlotWidget(qt.QWidget):
    addToPlotsRequested = qt.Signal(dict)
    plotParamChanged = qt.Signal(tuple)
    propagationRequested = qt.Signal()

    def __init__(self, plotProps, parent=None, viewOnly=False,
                 beamLine=None, plotId=None, hiddenProps={},
                 allowAddToPlots=False):
        super().__init__(parent)
#        self.setAttribute(qt.Qt.WA_DeleteOnClose)
#        self.setWindowTitle("Live Plot Builder")
        self.plotId = plotId
        self.hiddenProps = hiddenProps
        self.allowAddToPlots = allowAddToPlots
        plotInitProps = copy.deepcopy(plotProps)
        plotInitProps['useQtWidget'] = True
        plotInit = {'Project': {'plots': {'plot': plotInitProps}}}
        plotObj = deserialize_plots(plotInit, beamLine=beamLine)

        self.objectFlag = qt.Qt.ItemFlags(0)
        self.paramFlag = qt.Qt.ItemFlags(
            qt.Qt.ItemIsEnabled | qt.Qt.ItemIsSelectable)
        self.valueFlag = qt.Qt.ItemFlags(
            qt.Qt.ItemIsEnabled | qt.Qt.ItemIsEditable |
            qt.Qt.ItemIsSelectable)
        self.checkFlag = qt.Qt.ItemFlags(
            qt.Qt.ItemIsEnabled | qt.Qt.ItemIsUserCheckable |
            qt.Qt.ItemIsSelectable)

        self.plotProps = plotProps
        self.liveUpdateEnabled = True
        self.yAxisUserSet = False
        self.yAxisUnitUserSet = False
        self.beamLine = beamLine
        self.comboDelegate = qt.DynamicArgumentDelegate(bl=beamLine,
                                                        mainWidget=self)
        beamModel = getattr(parent, 'beamModel', None)
        if beamModel is not None:
            self.beamModel = beamModel
        self.dynamicPlot = plotObj[0]
        self.accumulationEnabled = False
        self._finishingAccumulation = False

        self.set_beam(plotProps.get('beam'))

        layout = qt.QHBoxLayout(self)
        self.dynamicPlot.canvas.setSizePolicy(
            qt.QSizePolicy.Minimum, qt.QSizePolicy.Minimum)
        layout.addWidget(self.dynamicPlot.canvas)

        self.fluxLabelList = raycing.allBeamFields
        self.fluxDataList = ['auto'] + list(self.fluxLabelList)
        self.lengthUnitList = list(raycing.allUnitsLenStr.values())
        self.angleUnitList = list(raycing.allUnitsAngStr.values())
        self.energyUnitList = list(raycing.allUnitsEnergyStr.values())

        if not viewOnly:
            self.init_tabs()
            tabs = qt.QTabWidget()
            tabs.addTab(self.trees['top'], "Plot")
            tabs.addTab(self.trees['xaxis'], "X-Axis")
            tabs.addTab(self.trees['yaxis'], "Y-Axis")
            tabs.addTab(self.trees['caxis'], "Color Axis")
            tabs.setTabPosition(qt.QTabWidget.West)
            tabs.tabBar().setStyleSheet("""
                QTabBar::tab {
                    background: #001a66;
                    color: white;
                    padding: 6px 12px;
                    margin-top: 2px;
                    border: 1px solid #009999;
                }

                QTabBar::tab:selected {
                    background: #0033cc;
                    color: white;
                }

                QTabBar::tab:hover {
                    background: #0033cc;
                    color: white;
                }
            """)

            self.rWidget = qt.QWidget()  # will be added to the main splitter
            layoutCtrl = qt.QVBoxLayout()
            layoutCtrl.addWidget(tabs)
            layoutCtrl.addWidget(self.exportsPanel)
            self.rWidget.setLayout(layoutCtrl)

        self.plot_beam()

    def init_tabs(self):
        headerLine = ["Property", "Value"]
        self.models = {}
        self.trees = {}
        for mLabel in ['top', 'xaxis', 'yaxis', 'caxis']:
            model = qt.QStandardItemModel()
            model.setHorizontalHeaderLabels(headerLine)
            model.itemChanged.connect(self.on_item_changed)
            model.invisibleRootItem().setData(mLabel, qt.Qt.UserRole)
            self.models[mLabel] = model

            table = qt.QTreeView()
            table.setItemDelegateForColumn(1, self.comboDelegate)
            table.setModel(model)
            table.setAlternatingRowColors(True)
            table.expandAll()
            table.setUniformRowHeights(False)
#            table.setStyleSheet("""
#                QHeaderView::section {
#                    background-color: #002080;
#                    color: white;
#                }
#                """)
            self.trees[mLabel] = table

        for key, value in self.plotProps.items():
            if key.endswith('axis'):
                model = self.models[key]
                parentItem = model.invisibleRootItem()
                for axkey, axval in value.items():
                    if axkey not in self.hiddenProps:
                        c0, c1 = self.add_param(parentItem, axkey, axval)
                        self.add_combobox_tooltip(model, axkey, c0, c1)
            else:
                model = self.models['top']
                parentItem = model.invisibleRootItem()
                if key in ['beam'] and raycing.is_sequence(value) and\
                        len(value) == 2:
                    beamModel = getattr(self, 'beamModel', None)
                    if beamModel is None:
                        value = value[-1]
                    else:
                        value = _getBeamName(beamModel, value[0], value[1])\
                            or value[-1]

                if key not in self.hiddenProps:
                    c0, c1 = self.add_param(parentItem, key, value)
                    self.add_combobox_tooltip(model, key, c0, c1)

        self.exportsPanel = qt.QGroupBox(self)
        self.exportsPanel.setSizePolicy(qt.QSizePolicy.Minimum,
                                        qt.QSizePolicy.Minimum)
        # self.exportsPanel.setFlat(False)
        # self.exportsPanel.setTitle("File Export")
        exportLayout = qt.QVBoxLayout(self.exportsPanel)
        exportLayout.setSpacing(0)
        exportLayout.setContentsMargins(0, 0, 0, 0)

        self.accumulateButton = qt.QPushButton('Accumulate')
        self.accumulateButton.setCheckable(True)
        self.accumulateButton.setToolTip(
            'Sum incoming beams into this plot and repeat propagation while '
            'pressed. Release to finish the current pass and keep the result.')
        self.accumulateButton.toggled.connect(self.set_accumulation)
        exportLayout.addWidget(self.accumulateButton)
        self.accumulateButton.setVisible(ACCUMULATION_ENABLED)
        self.accumulationVisibilityShortcut = qt.QShortcut(self)
        self.accumulationVisibilityShortcut.setKey('Ctrl+Shift+A')
        self.accumulationVisibilityShortcut.setContext(qt.Qt.WindowShortcut)
        self.accumulationVisibilityShortcut.activated.connect(
            lambda: self.accumulateButton.setVisible(
                self.accumulateButton.isHidden()))

        self.set_accumulation(False)

        butLayout = qt.QHBoxLayout()
        butLayout.setContentsMargins(0, 0, 0, 0)
        for label in ['Save plot', 'Pickle plot', 'Export beam']:
            button = qt.QPushButton(label)
            func = getattr(self, label.lower().replace(' ', '_'))
            button.clicked.connect(func)
            butLayout.addWidget(button)
        exportLayout.addLayout(butLayout)

        if self.allowAddToPlots:
            button = qt.QPushButton('Add to Plots')
            button.setToolTip('Add this plot definition to the Plots tab')
            button.clicked.connect(self.addToPlots)
            exportLayout.addWidget(button)

    def currentPlotProps(self):
        plotProps = copy.deepcopy(self.plotProps)
        for modelName, model in self.models.items():
            parentItem = model.invisibleRootItem()
            for row in range(parentItem.rowCount()):
                paramItem = parentItem.child(row, 0)
                valueItem = parentItem.child(row, 1)
                if paramItem is None or valueItem is None:
                    continue

                paramName = str(paramItem.text())
                paramValue = raycing.parametrize(valueItem.text())
                if modelName == 'top':
                    if paramName == 'beam':
                        paramValue = self.get_beam_tag(paramValue)
                    plotProps[paramName] = paramValue
                else:
                    axisProps = plotProps.setdefault(modelName, {})
                    axisProps[paramName] = paramValue

        plotProps.pop('useQtWidget', None)
        return plotProps

    def addToPlots(self):
        self.addToPlotsRequested.emit(self.currentPlotProps())

    def add_param(self, parent, paramName, value):
        """Add a pair of Parameter-Value Items"""
        toolTip = None
        child0 = qt.QStandardItem(str(paramName))
        child0.setFlags(self.paramFlag)
        child1 = qt.QStandardItem(str(value))
        group = parent.data(qt.Qt.UserRole)
        obj = (self.dynamicPlot if group == 'top' else
               getattr(self.dynamicPlot, group))
        qt.set_param_tooltip(
            child0, child1, paramName, _getArgumentUnit(paramName), obj=obj)

        ch1flag = (self.paramFlag if paramName == 'name'
                   else self.valueFlag)
        child1.setFlags(ch1flag)

        child0.setDropEnabled(False)
        child0.setDragEnabled(False)
        if toolTip is not None:
            child1.setToolTip(str(toolTip))
        row = [child0, child1]
        parent.appendRow(row)

        return child0, child1

    def on_item_changed(self, item):
        parent = item.model().invisibleRootItem()
        if item.column() == 0:
            return

        elif item.column() == 1 and item.isEnabled():
            autoUnit = None
            paramValue = raycing.parametrize(item.text())
            objChng = str(parent.data(qt.Qt.UserRole))

            row = item.row()
            paramName = str(parent.child(row, 0).text())
            if paramName == "label":
                unit, factor = raycing.auto_unit(paramValue, "")
                autoUnit = unit
                # unit: +1; factor: +2; data: +3
                parent.child(row+3, 1).setText("auto")
                parent.child(row+2, 1).setText("None")
                item.model().blockSignals(True)
                parent.child(row+1, 1).setText(unit)
                item.model().blockSignals(False)

            if paramName == 'beam':
                paramValue = self.get_beam_tag(paramValue)
            plotParamTuple = self.plotId, objChng, paramName, paramValue
            try:
                self.update_plot_param(plotParamTuple)
                self.plotParamChanged.emit(plotParamTuple)
                if autoUnit is not None:
                    self.plotParamChanged.emit(
                        (self.plotId, objChng, 'unit', autoUnit))
            except Exception as e:
                print(e)
            if paramName == 'aspect':
                self.resizeEvent()
                self.dynamicPlot.plot_plots()

    def get_beam_tag(self, value):
        if raycing.is_sequence(value) and len(value) == 2:
            return tuple(value)
        beamModel = getattr(self, 'beamModel', None)
        if beamModel is not None:  # plot name, run from Qook
            return _getBeamTag(beamModel, value)
        else:  # oe inspector; value contains a local/global beam key
            return (self.plotId, value)

    def update_plot_param(self, paramTuple):
        """(PlotUUID, obj: XYCPlot or XYCAxis, pName, pValue)"""
        if paramTuple[0] != self.plotId:
            return

        if paramTuple[2] == 'name':
            name = str(paramTuple[3])
            self.dynamicPlot.name = name
            self.plotProps['name'] = name
            model = self.models.get('top')
            if model is not None:
                signalsBlocked = model.blockSignals(True)
                try:
                    root = model.invisibleRootItem()
                    for row in range(root.rowCount()):
                        if str(root.child(row, 0).text()) == 'name':
                            root.child(row, 1).setText(name)
                            break
                finally:
                    model.blockSignals(signalsBlocked)
            return

        if paramTuple[1] == 'yaxis' and paramTuple[2] in ['label', 'data']:
            self.yAxisUserSet = True
        elif paramTuple[1] == 'yaxis' and paramTuple[2] == 'unit':
            self.yAxisUnitUserSet = True

        if paramTuple[2] == 'beam':
            self.set_beam(paramTuple[3])
        elif paramTuple[1].endswith('axis'):  # we only check if it's 'axis'
            axis = getattr(self.dynamicPlot, paramTuple[1])
            setattr(axis, paramTuple[2], paramTuple[3])
        elif paramTuple[2] in ['negative']:
            self.dynamicPlot.set_negative()
        elif paramTuple[2] in ['invertColorMap']:
            self.dynamicPlot.set_invert_colors()
        else:
            setattr(self.dynamicPlot, paramTuple[2], paramTuple[3])

        self.set_accumulation(self.accumulationEnabled)

        if paramTuple[2] in ['bins', 'ppb', 'ePos', 'xPos', 'yPos']:
            self.dynamicPlot.reset_bins2D()
            self.dynamicPlot.reset_fig_layout()

        if paramTuple[2] not in [
                'negative', 'invertColorMap', 'drawOeArea']:
            self.dynamicPlot.clean_plots()
            self.plot_beam()

    def set_beam(self, beamTag):
        beamTag = self.get_beam_tag(beamTag)
        plot = self.dynamicPlot
        if len(beamTag) != 2:
            self.elementId = None
            self.beamDict = {}
            plot.beam = 'None'
            plot.beamAbsorb = None
            return
        elementId, beamKey = beamTag
        self.elementId = elementId
        bdu = self.beamLine.beamsDictU
        sourceBeamDict = bdu.get(elementId)
        if sourceBeamDict is None:
            self.beamDict = {}
            plot.beam = str(beamKey)
            plot.beamAbsorb = None
            return
        self.beamDict = copy.copy(sourceBeamDict)
        plot.beam = beamTag

        flowLine = self.beamLine.flowU.get(self.elementId)
        incomingIds = ()
        beamAbsorb = None
        plot.beamAbsorb = None
        _ = self.beamDict.pop('beamAbsorb', None)

        if flowLine is not None:
            for prpMeth, prpProps in flowLine.items():
                incomingIds = raycing.beam_input_ids(prpProps.get('beam'))

        if incomingIds:
            if beamKey in ['beamLocal', 'beamLocal1', 'beamGlobal']:
                inputs = [bdu.get(source, {}).get('beamGlobal')
                          for source in incomingIds]
                if all(beam is not None for beam in inputs):
                    if len(inputs) == 1:
                        beamAbsorb = inputs[0]
                    else:
                        from ....backends.raycing.sources.beams import merge_beams
                        beamAbsorb, _ = merge_beams(inputs)
            elif beamKey in ['beamLocal2']:
                beamAbsorb = sourceBeamDict.get('beamLocal1')

            if beamAbsorb is not None:
                self.beamDict['beamAbsorb'] = beamAbsorb
                plot.beamAbsorb = 'beamAbsorb'

        oeLine = self.beamLine.oesDict.get(self.elementId)
        oeObj = oeLine[0] if oeLine is not None else None
        if not self.yAxisUserSet:
            yAxisUnit = plot.yaxis.unit
            realBeamKeys = [key for key in sourceBeamDict.keys()
                            if key != 'beamAbsorb']
            if is_screen(oeObj) or is_aperture(oeObj) or\
                    beamKey.endswith('lobal'):
                plot.yaxis.label = r"z"
                plot.yaxis.data = 'auto'
            elif len(realBeamKeys) > 1:
                plot.yaxis.label = r"y"
                plot.yaxis.data = 'auto'
            else:
                plot.yaxis.label = r"z"
                plot.yaxis.data = 'auto'
            if self.yAxisUnitUserSet:
                plot.yaxis.unit = yAxisUnit

    def set_accumulation(self, enabled):
        supportsAccumulation = not self.dynamicPlot.fluxKind.lower().endswith(
            'pca')
        previous = self.accumulationEnabled
        self.accumulationEnabled = bool(enabled) and supportsAccumulation
        if self.accumulationEnabled:
            self._finishingAccumulation = False
        elif previous:
            self._finishingAccumulation = supportsAccumulation
        button = getattr(self, 'accumulateButton', None)
        if button is not None:
            blocked = button.blockSignals(True)
            button.setChecked(self.accumulationEnabled)
            button.setEnabled(supportsAccumulation)
            button.blockSignals(blocked)
        if self.accumulationEnabled and not previous:
            self.propagationRequested.emit()

    def stop_accumulation(self):
        self.set_accumulation(False)
        self._finishingAccumulation = False

    def on_propagation_complete(self, message):
        self._finishingAccumulation = False
        if self.accumulationEnabled and self.liveUpdateEnabled:
            self.propagationRequested.emit()

    def update_beam(self, beamTag):
        currentTag = (getattr(self, 'elementId', None), self.dynamicPlot.beam)
        if self.liveUpdateEnabled and beamTag == currentTag:
            if not (self.accumulationEnabled or self._finishingAccumulation):
                self.dynamicPlot.clean_plots()
            self.set_beam(beamTag)
            self.plot_beam()

    def update_plot(self, outList, iteration=0):
        plot = self.dynamicPlot
        plot.nRaysAll += outList[13]
        nRaysVarious = outList[14]
        plot.nRaysAlive += nRaysVarious[0]
        plot.nRaysGood += nRaysVarious[1]
        plot.nRaysOut += nRaysVarious[2]
        plot.nRaysOver += nRaysVarious[3]
        plot.nRaysDead += nRaysVarious[4]
        plot.nRaysAccepted += nRaysVarious[5]
        plot.nRaysAcceptedE += nRaysVarious[6]
        plot.nRaysSeeded += nRaysVarious[7]
        plot.nRaysSeededI += nRaysVarious[8]
        plot.displayAsAbsorbedPower = outList[15]

        for iaxis, axis in enumerate([plot.xaxis, plot.yaxis, plot.caxis]):
            if (iaxis == 2) and (not plot.ePos):
                continue
            axis.total1D += outList[0+iaxis*3]
            axis.total1D_RGB += outList[1+iaxis*3]
            if iteration == 0:
                axis.binEdges = outList[2+iaxis*3]

        plot.total2D += outList[9]
        plot.total2D_RGB += outList[10]
        if plot.fluxKind.lower().endswith('4d'):
            plot.total4D += outList[11]
        elif plot.fluxKind.lower().endswith('pca'):
            plot.total4D.append(outList[11])
        plot.intensity += outList[12]

        if plot.fluxKind.startswith('E') and \
                plot.fluxKind.lower().endswith('pca'):
            xbin, zbin = plot.xaxis.bins, plot.yaxis.bins
            plot.total4D = np.concatenate(plot.total4D).reshape(-1, xbin, zbin)
            plot.field3D = plot.total4D
        plot.textStatus.set_text(
            f'{iteration + 1} passes' if (
                self.accumulationEnabled or self._finishingAccumulation) else '')
        plot.plot_plots()
        self.resizeEvent()
        plot.plot_plots()

    def plot_beam(self, key=None):
        locCard = self.dynamicPlot.runCardVals
        if locCard is None:
            locCard = RunCardVals(threads=0,
                                  processes=1,
                                  repeats=1,
                                  updateEvery=1,
                                  pickleEvery=0,
                                  backend='raycing',
                                  globalNorm=False,
                                  runfile=None)

        locCard.beamLine = self.beamLine

        self.dynamicPlot.runCardVals = locCard
        sproc = GP(locCard=locCard,
                   plots=[self.dynamicPlot.card_copy()],
                   outPlotQueues=[None],
                   alarmQueue=[None],
                   idLoc=0,
                   beamDict=self.beamDict)
        try:
            outList = sproc.run()
            self.update_plot(outList, iteration=locCard.iteration)
            locCard.iteration += 1
        except Exception as e:
            print(e)

    def save_plot(self):
        saveDialog = qt.QFileDialog()
        saveDialog.setFileMode(qt.QFileDialog.AnyFile)
        saveDialog.setAcceptMode(qt.QFileDialog.AcceptSave)
#        saveDialog.selectFile("plotname.jpg")
        saveDialog.setNameFilter(
            "JPG files (*.jpg);;PDF files (*.pdf);;SVG files (*.svg);;"
            "PNG files (*.png);;TIFF files (*.tif)")
        saveDialog.selectNameFilter("JPG files (*.jpg)")

        section, what = 'Inspector', 'plot'
        if config.configPaths.has_option(section, what):
            saveDialog.setDirectory(config.path(section, what))

        if (saveDialog.exec_()):
            filename = saveDialog.selectedFiles()[0]
            extension =\
                str(saveDialog.selectedNameFilter())[-5:-1].strip('.')
            if not filename.endswith(extension):
                filename = "{0}.{1}".format(filename, extension)
            try:
                self.dynamicPlot.saveName = filename
                self.dynamicPlot.save()
                self.dynamicPlot.saveName = None
                config.put(config.configPaths, section, what, filename)
                config.write_configs()
            except Exception as e:
                print(e)

    def pickle_plot(self):
        saveDialog = qt.QFileDialog()
        saveDialog.setFileMode(qt.QFileDialog.AnyFile)
        saveDialog.setAcceptMode(qt.QFileDialog.AcceptSave)
#        saveDialog.selectFile("plotname.pickle")
        saveDialog.setNameFilter(
            "Matlab files (*.mat);;"
            "Pickle files (*.pickle)")
        saveDialog.selectNameFilter("Pickle files (*.pickle)")

        section, what = 'Inspector', 'plotpickle'
        if config.configPaths.has_option(section, what):
            saveDialog.setDirectory(config.path(section, what))

        if (saveDialog.exec_()):
            filename = saveDialog.selectedFiles()[0]
            extension =\
                str(saveDialog.selectedNameFilter())[-5:-1].strip('.')
            if not filename.endswith(extension):
                filename = "{0}.{1}".format(filename, extension)
            try:
                self.dynamicPlot.persistentName = filename
                self.dynamicPlot.store_plots()
                self.dynamicPlot.persistentName = None
                config.put(config.configPaths, section, what, filename)
                config.write_configs()
            except Exception as e:
                print(e)

    def export_beam(self):
        saveDialog = qt.QFileDialog()
        saveDialog.setFileMode(qt.QFileDialog.AnyFile)
        saveDialog.setAcceptMode(qt.QFileDialog.AcceptSave)
#        saveDialog.selectFile("beamname.npy")
        saveDialog.setNameFilter(
            "Matlab files (*.mat);;NPY files (*.npy);;"
            "Pickle files (*.pickle)")
        saveDialog.selectNameFilter("NPY files (*.npy)")

        section, what = 'Inspector', 'beam'
        if config.configPaths.has_option(section, what):
            saveDialog.setDirectory(config.path(section, what))

        if (saveDialog.exec_()):
            filename = saveDialog.selectedFiles()[0]
            extension = str(saveDialog.selectedNameFilter())[-5:-1].strip('.')
            if not filename.endswith(extension):
                filename = "{0}.{1}".format(filename, extension)
            beam = self.beamDict.get(self.dynamicPlot.beam)
            if beam is not None:
                try:
                    beam.export_beam(filename, fformat=extension)
                    config.put(config.configPaths, section, what, filename)
                    config.write_configs()
                except Exception as e:
                    print(e)

    def resizeEvent(self, event=None):
        plot = self.dynamicPlot
        b2 = plot.ax2dHist.get_position().bounds
        x1 = plot.ax1dHistX.get_position().bounds
        y1 = plot.ax1dHistY.get_position().bounds
        xp = plot.xaxis.pixels
        yp = plot.yaxis.pixels
        if plot.ePos != 0:
            e1 = plot.ax1dHistE.get_position().bounds
            b1 = plot.ax1dHistEbar.get_position().bounds
            ep = plot.caxis.pixels

        plot.ax1dHistX.set_position([b2[0], x1[1], b2[2], x1[3]])
        plot.ax1dHistY.set_position([y1[0], b2[1], y1[2], b2[3]])

        if plot.ePos == 1:
            plot.ax1dHistE.set_position([e1[0], b2[1], e1[2], b2[3]*ep/yp])
            plot.ax1dHistEbar.set_position([b1[0], b2[1], b1[2], b2[3]*ep/yp])
        elif plot.ePos == 2:
            plot.ax1dHistE.set_position([b2[0], e1[1], b2[2]*ep/xp, e1[3]])
            plot.ax1dHistEbar.set_position([b2[0], b1[1], b2[2]*ep/xp, b1[3]])

    def add_combobox_tooltip(self, model, arg, c0, c1):
        signalsBlocked = model.blockSignals(True)
        try:
            self.comboDelegate.setComboTooltip(c0, c1)
        finally:
            model.blockSignals(signalsBlocked)


class Curve1dWidget(qt.QWidget):

    allCurves = {'σ': '-', 'π': '--'}  # can also be marker+linestyle, e.g 'd-'

    allColors = []
    for color in TABLEAU_COLORS.keys():
        colorName = color.split(":")[-1]
        allColors.append(colorName)

    initParams = dict(
        common1=[("E from Source", None), ("Emin (eV)", 5000.),
                 ("Emax (eV)", 15000.), ("N points", 1000)],
        plate=[],
        mirror=[(u"θ from OE", None), (u"Grazing angle θ (mrad)", 5.),
                ("Curves", ['σ', ])],
        FZP=[("Diffraction order", 0), ("Curves", ['σ', ])],
        crystal=[(u"θ from OE", None), (u"Grazing angle θ (°)", 15.),
                 ("Asymmetry angle", 0), ("Curves", ['σ', ])],
        common2=[("Curve Color", "blue")],
        )

    def __init__(self, beamLine=None, elementId=None):
        super().__init__()

        self.beamLine = beamLine
        self.elementId = elementId
        self.layout = qt.QHBoxLayout()

        # Create a QVBoxLayout for the plot and the toolbar
        plot_widget = qt.QWidget(self)
        self.plot_layout = qt.QVBoxLayout()

        self.allIcons = {}
        for colorName, colorCode in zip(
                self.allColors, TABLEAU_COLORS.values()):
            self.allIcons[colorName] = self.create_colored_icon(colorCode)

        self.figure = Figure()
        self.canvas = qt.FigCanvas(self.figure)
        self.axes = self.figure.add_subplot(111)
        self.figure.tight_layout()
        self.angleUnitList = list(raycing.allUnitsAng.keys())

        self.plot_lines = {}

        # Add the Matplotlib toolbar to the QVBoxLayout
        self.toolbar = qt.NavigationToolbar(self.canvas, self)
        self.plot_layout.addWidget(self.toolbar)

        # Add the canvas to the QVBoxLayout
        self.plot_layout.addWidget(self.canvas)

        plot_widget.setLayout(self.plot_layout)
        self.layout.addWidget(plot_widget)

        self.rWidget = qt.QWidget(self)  # will be added to the main splitter
        self.tree_layout = qt.QVBoxLayout()
        self.model = qt.QStandardItemModel()
        self.tree_view = qt.QTreeView(self)
        self.tree_view.setModel(self.model)
        self.tree_view.setHeaderHidden(True)

        self.tree_view.setAlternatingRowColors(True)
#        self.tree_view.setContextMenuPolicy(qt.Qt.CustomContextMenu)
#        self.tree_view.customContextMenuRequested.connect(
#                self.show_context_menu)
        comboDelegate = qt.DynamicArgumentDelegate(bl=beamLine, mainWidget=self)
        self.tree_view.setItemDelegateForColumn(1, comboDelegate)
#        self.add_plot_button = qt.QPushButton("Add curve")
#        self.add_plot_button.clicked.connect(self.add_plot)

        self.export_button = qt.QPushButton("Export curve")

        self.buttons_layout = qt.QHBoxLayout()
#        self.buttons_layout.addWidget(self.add_plot_button)
        self.buttons_layout.addWidget(self.export_button)
        self.tree_layout.addWidget(self.tree_view)
        self.tree_layout.addLayout(self.buttons_layout)

        self.rWidget.setLayout(self.tree_layout)
        self.setLayout(self.layout)

#       keep it here for crystals
#        self.xlabel_base_e = r'$E - E_B$'
        self.xlabel_base_e = r'$E$'
        self.axes.set_xlabel('{0} (eV)'.format(self.xlabel_base_e))

        self.default_plot = self.add_plot()
        self.setCurveColor(self.allColors[0])
        self.calculate()
#        self.resize(1100, 700)
#        self.mainSplitter.setSizes([700, 400])
        self.tree_view.resizeColumnToContents(0)
        self.tree_view.clicked.connect(self.on_item_clicked)
        self.model.itemChanged.connect(self.on_item_changed)
        self.export_button.clicked.connect(self.export_curve)

    def add_plot(self):
        eMin = eMax = None
        angle_rad = None
        diffractionOrder = 0
        srcName = "None"
        fromOeTxt = "None"
        self.kindParams = None
        if self.beamLine is not None and self.elementId is not None:
            mat = self.beamLine.materialsDict.get(self.elementId)
            matName = mat.name if mat is not None else ''
            matKind = mat.kind if mat is not None else None
            if matKind == 'auto':
                matKind = 'mirror'
            plot_name = f"{matName}"
            # if hasattr(mat, 'efficiency') and mat.efficiency is not None:
            #     plot_name = f"{matName} efficiency"
            if matKind in ('plate', 'lens'):
                plot_name = f"{matName} abs coeff"
                self.axes.set_ylabel('Absorption coefficient (cm⁻¹)')
                self.kindParams = 'plate'
            elif matKind in ('mirror', 'multilayer', 'grating'):
                if hasattr(mat, 'geom'):
                    if mat.geom.endswith('transmitted'):
                        plot_name = f"{matName} transmittivity"
                    else:
                        plot_name = f"{matName} reflectivity"
                self.axes.set_ylabel(plot_name)
                self.kindParams = 'mirror'
            elif matKind is not None and 'crystal' in matKind:
                if hasattr(mat, 'geom'):
                    if hasattr(mat, 'geom') and mat.geom.endswith('mitted'):
                        plot_name = f"{matName} transmittivity"
                    else:
                        plot_name = f"{matName} reflectivity"
                self.axes.set_ylabel(plot_name)
                self.kindParams = 'crystal'
            elif matKind == 'FZP':
                plot_name = f"{matName} efficiency"
                self.axes.set_ylabel('Efficiency')
                self.kindParams = 'FZP'
                if getattr(mat, 'efficiency', None) is not None:
                    diffractionOrder = mat.efficiency[0][0]

            for oeLine in self.beamLine.oesDict.values():
                oeObj = oeLine[0]
                if hasattr(oeObj, 'nrays') and eMin is None:
                    srcName = oeObj.name
                    eMin, eMax = self.get_source_range(srcName)

                if hasattr(oeObj, 'material') and angle_rad in [0, None]:
                    if raycing.is_valid_uuid(oeObj.material):
                        oeMatId = oeObj.material
                    else:
                        oeMatId = getattr(oeObj.material, 'uuid', None)

                    if oeMatId == self.elementId:
                        oeName = oeObj.name
                        angle_rad = self.get_oe_angle(oeName, 'beam')
                        fromOeTxt = oeName + ': local beam'
                        if angle_rad is None:
                            angle_rad = self.get_oe_angle(oeName, 'pitch')
                            fromOeTxt = oeName + ': pitch'

        plot_uuid = raycing.uuid.uuid4()
        plots = []
        for k, v in self.allCurves.items():
            if v[0] in Line2D.markers:
                kw = dict(linestyle=v[1:], marker=v[0])
            else:
                kw = dict(linestyle=v)
            line = Line2D([], [], label=k, **kw)
            plots.append(line)
            self.axes.add_line(line)
            if self.kindParams == 'plate':
                self.axes.set_yscale('log')
        self.plot_lines[plot_uuid] = plots

        plot_item = qt.QStandardItem()
        plot_item.setFlags(plot_item.flags() | qt.Qt.ItemIsEditable)
        plot_item.plot_index = plot_uuid
        plot_item.skipRecalculation = False
        plot_item.fwhms = [None for label in self.allCurves]

        cbk_item = qt.QStandardItem()
        cbk_item.setFlags(qt.Qt.NoItemFlags)
        self.model.appendRow([plot_item, cbk_item])

        self.params = self.initParams['common1'] + \
            self.initParams[self.kindParams] + self.initParams['common2']
        for iname, ival in self.params:
            item_name = qt.QStandardItem(iname)
            item_name.setFlags(item_name.flags() & ~qt.Qt.ItemIsEditable)
            if iname.startswith("Curves"):
                item_value = qt.QStandardItem()
                item_value.setFlags(item_value.flags())
                w = qt.StateButtons(
                    self.tree_view, list(self.allCurves.keys()), ival)
                w.statesActive.connect(partial(
                    self.on_item_changed, item_value))
                plot_item.appendRow([item_name, item_value])
                self.tree_view.setIndexWidget(item_value.index(), w)
            else:
                item_value = qt.QStandardItem(str(ival))
                item_value.setFlags(
                        item_value.flags() | qt.Qt.ItemIsEditable)
                plot_item.appendRow([item_name, item_value])

            if "emin" in iname.lower() and eMin is not None:
                item_value.setText(str(eMin))
            elif "emax" in iname.lower() and eMin is not None:
                item_value.setText(str(eMax))
            elif "grazing" in iname.lower():
                if angle_rad in [0, None]:
                    angle_val = ival
                    if '(°)' in iname:
                        angle_rad = np.radians(angle_val)
                    elif '(mrad)' in iname:
                        angle_rad = angle_val*1e-3
                    else:
                        angle_rad = angle_val
                else:
                    if '(°)' in iname:
                        angle_val = np.degrees(angle_rad)
                    elif '(mrad)' in iname:
                        angle_val = angle_rad*1e3
                    else:
                        angle_val = angle_rad
                item_value.setText(str(angle_val))
                item_value.setData(float(angle_rad), role=qt.Qt.UserRole)
            elif "from source" in iname.lower():
                item_value.setText(srcName)
            elif "from oe" in iname.lower():
                item_value.setText(fromOeTxt)
            elif "asymmetry" in iname.lower():
                # if not hasattr(mat, 'get_Bragg_angle'):
                #     item_name.setEnabled(False)
                #     item_value.setEnabled(False)
                item_value.setData(0, role=qt.Qt.UserRole)
            elif iname == "Diffraction order":
                item_value.setText(str(diffractionOrder))
            elif iname == "Curve Color":
                cb = qt.QComboBox()
                cb.setMaxVisibleItems(25)
                model = qt.QStandardItemModel()
                cb.setModel(model)
                for color in self.allColors:
                    item = qt.QStandardItem(color)
                    item.setIcon(self.allIcons[color])
                    model.appendRow(item)
                cb.setCurrentText(ival)
                self.tree_view.setIndexWidget(item_value.index(), cb)
                cb.currentTextChanged.connect(self.setCurveColor)

        plot_item.setText(plot_name)
        if self.kindParams != 'plate':
            self.add_legend()

        plot_index = self.model.indexFromItem(plot_item)
        self.tree_view.expand(plot_index)
        return plot_item

    def add_legend(self):
        if self.axes.get_legend() is not None:
            self.axes.get_legend().remove()
        lines, labels = [], []
        for plots in self.plot_lines.values():
            for line in plots:
                if line.get_visible():
                    lines.append(line)
                    labels.append(line.get_label())
        self.axes.legend(lines, labels)

    def create_colored_icon(self, color):
        pixmap = qt.QPixmap(16, 16)
        pixmap.fill(qt.QColor(color))
        return qt.QIcon(pixmap)

    def on_item_changed(self, item):
        if item.index().column() == 1:
            pname = self.default_plot.child(item.index().row(), 0).text()
            pvalue = item.text()
            dest = self.default_plot.child(item.index().row(), 1)

            if "grazing" in pname.lower():
                try:
                    pvalue = float(pvalue)
                except ValueError as e:
                    print(e)
                    return
                if '(°)' in pname:
                    angle = np.radians(pvalue)
                elif '(mrad)' in pname:
                    angle = pvalue*1e-3
                else:
                    angle = pvalue
                self.model.blockSignals(True)
                dest.setData(angle, role=qt.Qt.UserRole)
                self.model.blockSignals(False)
            elif "asymmetry" in pname.lower():
                try:
                    pvalue = float(pvalue)
                except ValueError as e:
                    print(e)
                    return
                angle = np.radians(pvalue)
                self.model.blockSignals(True)
                dest.setData(angle, role=qt.Qt.UserRole)
                self.model.blockSignals(False)
            elif "from source" in pname.lower():
                eMin, eMax = self.get_source_range(pvalue)
                self.model.blockSignals(True)
                if eMin is not None:
                    ind = self.findIndexFromText("Emin")
                    self.default_plot.child(ind, 1).setText(str(eMin))
                if eMax is not None:
                    ind = self.findIndexFromText("Emax")
                    self.default_plot.child(ind, 1).setText(str(eMax))
                self.model.blockSignals(False)
            elif "from oe" in pname.lower():
                try:
                    oeName, fromWhat = pvalue.split(': ')
                except ValueError:
                    return
                angle_rad = self.get_oe_angle(oeName, fromWhat)
                if angle_rad is None:
                    return
                self.model.blockSignals(True)
                if self.kindParams == 'mirror':  # mrad
                    angle_val = angle_rad*1e3
                elif self.kindParams == 'crystal':  # deg
                    angle_val = np.degrees(angle_rad)
                else:
                    angle_val = angle_rad
                ind = self.findIndexFromText("Grazing")
                grdest = self.default_plot.child(ind, 1)
                grdest.setText(str(angle_val))
                grdest.setData(angle_rad, role=qt.Qt.UserRole)
                self.model.blockSignals(False)

            if pname not in ["Curves", "Curve Color"]:
                self.calculate()
            else:
                xaxis, curS, curP = copy.copy(self.default_plot.curves)
                self.on_calculation_result((xaxis, curS, curP, 0))

    def get_oe_angle(self, oeName, fromWhat='pitch'):
        angle_rad = None
        if self.beamLine is not None and oeName != 'None':
            oeid = self.beamLine.oenamesToUUIDs.get(oeName)
            oeLn = self.beamLine.oesDict.get(oeid)
            if oeLn is not None:
                oeObj = oeLn[0]
                if fromWhat == 'pitch':
                    angle_rad = getattr(oeObj, '_braggVal', None)
                    if angle_rad in [0, None]:
                        angle_rad = getattr(oeObj, '_pitchVal', None)
                else:  # from 'beam.theta'
                    try:
                        beamDict = self.beamLine.beamsDictU[oeid]
                        if 'beamLocal1' in beamDict:
                            beam = beamDict['beamLocal1']
                        elif 'beamLocal' in beamDict:
                            beam = beamDict['beamLocal']
                        else:
                            beam = beamDict['beamGlobal']
                        good = (beam.state == 1)
                        angle_rad = beam.theta[good].mean()
                    except Exception:
                        angle_rad = None
        if angle_rad is not None:
            angle_rad = abs(angle_rad)
        return angle_rad

    def get_source_range(self, srcName):
        eMin = eMax = None
        if self.beamLine is not None and srcName != 'None':
            oeid = self.beamLine.oenamesToUUIDs.get(srcName)
            srcLn = self.beamLine.oesDict.get(oeid)
            if srcLn is not None:
                srcObj = srcLn[0]
            if hasattr(srcObj, 'eMin'):
                eMin = getattr(srcObj, 'eMin', None)
                eMax = getattr(srcObj, 'eMax', None)
            elif hasattr(srcObj, 'energies'):
                energies = getattr(srcObj, 'energies', None)
                distE = getattr(srcObj, 'distE', None)
                if distE == 'flat':
                    eMin = np.min(energies)
                    eMax = np.max(energies)
                elif distE == 'normal':
                    try:
                        eMin = energies[0] - energies[-1]*5
                        eMax = energies[0] + energies[-1]*5
                    except Exception:
                        commons = self.initParams['common1']
                        eMin = commons[0][1]
                        eMax = commons[1][1]
                elif distE == 'lines':
                    eMin = np.min(energies)
                    eMax = np.max(energies)
                    if eMin == eMax:
                        eMin = eMin * 0.9
                        eMax = eMax * 1.1
        return eMin, eMax

    def findIndexFromText(self, text):
        for i, param in enumerate(self.params):
            if param[0].startswith(text):
                return i
        print(f'Could not find index of "{text}"!')

    def get_e_min(self, item):
        ind = self.findIndexFromText("Emin")
        try:
            return float(item.child(ind, 1).text())
        except ValueError:
            return float(self.params[ind][1])

    def get_e_max(self, item):
        ind = self.findIndexFromText("Emax")
        try:
            return float(item.child(ind, 1).text())
        except ValueError:
            return float(self.params[ind][1])

    def get_npoints(self, item):
        ind = self.findIndexFromText("N ")
        try:
            return int(item.child(ind, 1).text())
        except ValueError:
            return int(self.params[ind][1])

    def get_theta0(self, item):
        ind = self.findIndexFromText("Grazing")
        try:
            theta = float(item.child(ind, 1).data(qt.Qt.UserRole))
            return theta
        except ValueError:
            return 1e-2

    def get_alpha(self, item):
        ind = self.findIndexFromText("Asymmetry")
        try:
            alpha = float(item.child(ind, 1).data(qt.Qt.UserRole))
            return alpha
        except ValueError:
            return 0

    def get_curve_types(self, item):
        ind = self.findIndexFromText("Curves")
        modelIndex = self.model.indexFromItem(item.child(ind, 1))
        w = self.tree_view.indexWidget(modelIndex)
        return w.getActive()

    def get_color(self, item):
        ind = self.findIndexFromText("Curve Color")
        return item.child(ind, 1).text()

    def setCurveColor(self, txt):
        plot_item = self.default_plot
        plots = self.plot_lines[plot_item.plot_index]
        color = "tab:" + txt
        for line in plots:
            line.set_color(color)
        if self.kindParams != 'plate':
            self.add_legend()
        self.canvas.draw()

    def calculate(self):
        plot_item = self.default_plot
        eMin = self.get_e_min(plot_item)
        eMax = self.get_e_max(plot_item)
        nPoints = self.get_npoints(plot_item)
        xenergy = np.linspace(eMin, eMax, nPoints)
        if self.kindParams in ('mirror', 'crystal'):
            theta0 = self.get_theta0(plot_item)
        mat = self.beamLine.materialsDict.get(self.elementId)
        originalMatKind = getattr(mat, 'kind', None)
        try:
            if isinstance(mat, rmats.Crystal):
                geometry = getattr(mat, 'geom', None)
                alpha = self.get_alpha(plot_item)
                if geometry is not None:
                    if geometry.startswith("B"):
                        gamma0 = -np.sin(theta0+alpha)
                        gammah = np.sin(theta0-alpha)
                    else:
                        gamma0 = -np.cos(theta0+alpha)
                        gammah = -np.cos(theta0-alpha)
                    hns0 = np.sin(alpha)*np.cos(theta0+alpha) -\
                        np.cos(alpha)*np.sin(theta0+alpha)
                    ampS, ampP = mat.get_amplitude(
                        xenergy, gamma0, gammah, hns0)
            elif isinstance(mat, rmats.Multilayer):
                ampS, ampP = mat.get_amplitude(xenergy, np.sin(theta0))
            elif self.kindParams == 'mirror':
                ampS, ampP = mat.get_amplitude(xenergy, np.sin(theta0))[0:2]
            elif self.kindParams == 'plate':
                ampS = mat.get_amplitude(xenergy, 0.5)[2]
                ampP = np.zeros_like(xenergy)
            elif self.kindParams == 'FZP':
                if getattr(mat, 'efficiency', None) is None:
                    ampS, ampP = mat.get_amplitude(
                        xenergy, np.ones_like(xenergy))[0:2]
                else:
                    orderIndex = self.findIndexFromText("Diffraction order")
                    try:
                        diffractionOrder = int(
                            plot_item.child(orderIndex, 1).text())
                    except (AttributeError, TypeError, ValueError):
                        diffractionOrder = mat.efficiency[0][0]
                    efficiencyBeam = rs.Beam(nrays=len(xenergy))
                    efficiencyBeam.E = xenergy
                    efficiencyBeam.order = np.full(
                        xenergy.shape, diffractionOrder, dtype=int)
                    good = np.ones(xenergy.shape, dtype=bool)
                    ampS, ampP = mat.get_grating_efficiency(
                        efficiencyBeam, good)[0:2]
        except ValueError as e:
            print(e)
            ampS = np.zeros_like(xenergy)
            ampP = ampS
        finally:
            if originalMatKind == 'auto' and mat is not None:
                mat.kind = originalMatKind
        self.on_calculation_result((xenergy, ampS, ampP, 0))

    def on_calculation_result(self, res_tuple):
        energy, curS, curP, plot_nr = res_tuple
        plot_item = self.model.item(plot_nr)
        plot_item.curves = energy, curS, curP
        lines = self.plot_lines[plot_item.plot_index]
        if self.kindParams == 'plate':
            lines[0].set_xdata(energy)
            lines[0].set_ydata(curS)
        else:
            selected = self.get_curve_types(plot_item)
            for line, label in zip(lines, self.allCurves):
                if label in selected:
                    line.set_xdata(energy)
                    if label == 'σ':
                        ydata = abs(curS)**2
                    elif label == 'π':
                        ydata = abs(curP)**2
                    line.set_ydata(ydata)
                line.set_visible(label in selected)
            self.add_legend()

        self.axes.set_xlim(energy[0], energy[-1])
        self.rescale_axes()
        self.canvas.draw()

    def rescale_axes(self):
        self.axes.set_autoscalex_on(True)
        self.axes.set_autoscaley_on(True)
        self.axes.relim()
        self.axes.autoscale_view()

    def export_curve(self):
        plot_item = self.default_plot
        fileName = re.sub(r'[^a-zA-Z0-9_\-.]+', '_', plot_item.text())
        options = qt.QFileDialog.Options()
        options |= qt.QFileDialog.ReadOnly

        section, what = '1DCurve', 'plot'
        if config.configPaths.has_option(section, what):
            fileName = '/'.join([config.path(section, what), fileName])

        file_name, _ = qt.QFileDialog.getSaveFileName(
            self, "Save File", fileName,
            "Text Files (*.txt);;All Files (*)", options=options)
        if not file_name:
            return
        config.put(config.configPaths, section, what, file_name)
        config.write_configs()

        lines = self.plot_lines[plot_item.plot_index]
        names = self.allCurves.keys()
        outLines, outNames = [], []
        for line, name in zip(lines, names):
            if line.get_visible():
                xdata = line.get_xdata()
                if len(xdata) == 0:
                    continue
                outLines.append(xdata)
                outNames.append('energy')
                break
        for line, name in zip(lines, names):
            if line.get_visible():
                ydata = line.get_ydata()
                if len(ydata) == 0:
                    continue
                outLines.append(ydata)
                outNames.append(name)
        what = self.axes.get_ylabel()
        now = datetime.now()
        nowStr = now.strftime("%d/%m/%Y %H:%M:%S")
        header = f"{what} calculated by xrt on {nowStr}\n"
        header += "\t".join(outNames)
        shapes = [line.shape for line in outLines]
        print(f'{shapes=}')
        np.savetxt(file_name, np.array(outLines).T, fmt='%#.7g',
                   delimiter='\t', header=header, encoding='utf-8')

    def on_item_clicked(self, index):
        while index.parent().isValid():
            index = index.parent()  # of plot_item
        if index.column() == 1:  # the empty cell near the plot title
            return
#        plot_item = self.model.itemFromIndex(index)
#        self.update_thetaB(plot_item)
        self.canvas.draw()

#     def update_legend(self, item):
#         plot_index = item.plot_index
#         for line, label, fwhm in zip(
#                 self.plot_lines[plot_index], self.allCurves.keys(),
#                 item.fwhms):
#             tt = ''
# #            convFactor = self.allUnits[self.get_units(item)]
# #            unitsStr = self.get_units(item)
# #            unit = self.allUnitsStr[unitsStr]
# #            sp = '' if unit == '°' else ' '
# #            tt = '' if fwhm is None else\
# #                ": {0:#.3g}{1}{2}".format(fwhm/convFactor, sp, unit)
#             line.set_label("{0} {1}{2}".format(item.text(), label, tt))
#         self.add_legend()


class SurfacePlotWidget(qt.QWidget):
    def __init__(self, parent=None, beamLine=None, elementId=None):
        super().__init__(parent)

        self.beamLine = beamLine
        self.elementId = elementId

        self.figure = Figure()
        self.canvas = qt.FigCanvas(self.figure)
        self.ax = self.figure.add_subplot(111, projection="3d")
        self.toolbar = qt.NavigationToolbar(self.canvas, self)

        layout = qt.QVBoxLayout(self)
        toolbarLayout = qt.QHBoxLayout()
        toolbarLayout.addWidget(self.toolbar)
        toolbarLayout.addStretch()
        self.exportButton = qt.QPushButton("Export surface...", self)
        self.exportButton.clicked.connect(self.export_surface)
        toolbarLayout.addWidget(self.exportButton)
        layout.addLayout(toolbarLayout)
        layout.addWidget(self.canvas)

        self.surface = None
        self.cbar = None

        self.dims = [500, 500]
        self.update_surface(data=None, newPlot=True)

    def update_surface(self, data, newPlot=False):
        if self.beamLine is not None:
            surfObj = self.beamLine.fesDict.get(self.elementId)

        if surfObj is None:
            return

        xLim, yLim = surfObj.limPhysX, surfObj.limPhysY

        x = np.linspace(min(xLim), max(xLim), self.dims[0])
        y = np.linspace(min(yLim), max(yLim), self.dims[-1])

        xm, ym = np.meshgrid(x, y)

        z = surfObj.local_z_distorted(xm.flatten(), ym.flatten())

        if not newPlot:
            self.cbar.remove()
            self.cbar = None
            self.surface.remove()
            self.surface = None

        self.surface = self.ax.plot_surface(
            xm, ym, z.reshape(self.dims[-1], self.dims[0])*1e6,
            cmap="jet",
            linewidth=0,
            antialiased=True
        )

        self.cbar = self.figure.colorbar(
            self.surface,
            ax=self.ax,
            shrink=0.7,
            pad=0.1
        )
        self.cbar.set_label("Height [nm]")
        self.ax.set_title(f"{surfObj.name} height profile")
        self.ax.set_xlabel("X [mm]")
        self.ax.set_ylabel("Y [mm]")
        self.ax.set_zlabel("Z [nm]")

        self.canvas.draw_idle()

    def export_surface(self):
        if self.beamLine is None:
            return
        surfObj = self.beamLine.fesDict.get(self.elementId)
        if surfObj is None or not hasattr(surfObj, 'local_z_distorted'):
            return

        fileName = re.sub(r'[^a-zA-Z0-9_\-.]+', '_', surfObj.name)
        saveDialog = qt.QFileDialog()
        saveDialog.setFileMode(qt.QFileDialog.AnyFile)
        saveDialog.setAcceptMode(qt.QFileDialog.AcceptSave)
        saveDialog.setNameFilter("DAT files (*.dat);;All files (*)")
        saveDialog.selectNameFilter("DAT files (*.dat)")
        saveDialog.selectFile("{0}.dat".format(fileName))

        section, what = '2DSurface', 'plot'
        if config.configPaths.has_option(section, what):
            saveDialog.setDirectory(config.path(section, what))

        if not saveDialog.exec_():
            return

        fileName = saveDialog.selectedFiles()[0]
        if not fileName.lower().endswith('.dat'):
            fileName = "{0}.dat".format(fileName)

        x = getattr(surfObj, 'x2d', None)
        y = getattr(surfObj, 'y2d', None)
        if x is None or y is None:
            return
        z = surfObj.local_z_distorted(x, y) * 1e6
        data = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        try:
            np.savetxt(fileName, data)
            config.put(config.configPaths, section, what, fileName)
            config.write_configs()
        except Exception as e:
            print(e)

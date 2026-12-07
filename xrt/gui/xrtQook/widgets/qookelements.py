# -*- coding: utf-8 -*-
"""
Created on Wed Jan 28 12:27:36 2026

"""

__author__ = "Roman Chernikov, Konstantin Klementiev"
__date__ = "27 Jan 2026"

import copy  # analysis:ignore
from collections import OrderedDict  # analysis:ignore
from .qookbase import XrtQookBase  # analysis:ignore
from .._constants import _DEBUG_  # analysis:ignore
from ...commons import qt, ext  # analysis:ignore
from ...xrtGlow import is_screen, is_aperture  # analysis:ignore
from ...xrtGlow.widgets.inspector import _getBeamName  # analysis:ignore
from ....backends import raycing  # analysis:ignore
from .... import plotter as xrtplot


class XrtQookElements(XrtQookBase):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def addElement(self, name=None, obj=None, copyFrom=None, isRoot=False):
        """
        name: class name
        obj: class string including module
        copyFrom: dict with init kwargs (import from file) or another item

        """
        methodProps = None

        if isinstance(copyFrom, qt.QStandardItem):
            for i in range(copyFrom.rowCount()):
                if str(copyFrom.child(i, 0).text()) == '_object':
                    obj = str(copyFrom.child(i, 1).text())
                    name = obj.split('.')[-1]
                    break
        elif isinstance(copyFrom, dict):
            elementName = copyFrom['properties'].get('name')
            obj = copyFrom.get('_object')
            name = obj.split('.')[-1]

            for field, val in copyFrom.items():
                if field in ['properties', '_object']:
                    continue
                methodProps = {'parameters': val}
                break
        elif isRoot:
            elementName = 'BeamLine'
            obj = 'xrt.backends.raycing.BeamLine'

        if isRoot:
            tree = self.tree
            rootItem = self.beamLineModel.invisibleRootItem()
        elif 'materials' in obj:
            tree = self.matTree
            rootItem = self.rootMatItem
        elif 'figure' in obj:
            tree = self.feTree
            rootItem = self.rootFEItem
        elif obj.startswith('xrt.backends.raycing.stages.'):
            tree = self.stageTree
            rootItem = self.rootStageItem
        else:
            tree = self.tree
            rootItem = self.rootBLItem

        nameScope = ('global' if isRoot or tree in (
            self.matTree, self.feTree, self.stageTree) else 'oe')
        if isinstance(copyFrom, dict):
            elementName = self.validObjectName(elementName, nameScope)
            copyFrom['properties']['name'] = elementName
            if isRoot:
                self.beamLine.name = elementName

        if not isinstance(copyFrom, dict):  # None or another item
            if not isRoot:
                elementName = self.validObjectName(
                    self.classNameToStr(name) + '01', nameScope)
            else:
                elementName = self.validObjectName(elementName, nameScope)

        self.blUpdateLatchOpen = False
        elementItem, elementClassItem = self.addParam(rootItem,
                                                      elementName,
                                                      self.objToInstance(obj),
                                                      source=copyFrom)
        elementItem.model().blockSignals(True)
        elementClassItem.setFlags(self.objectFlag)
        elementClassItem.setToolTip(
                "Double click to see live object properties")
        if isRoot:
            self.rootBLItem = elementItem

        flags = qt.Qt.ItemFlags(qt.Qt.ItemIsEnabled | qt.Qt.ItemIsEditable |
                                qt.Qt.ItemIsSelectable |
                                qt.Qt.ItemIsDropEnabled)

        flags |= qt.Qt.ItemIsDropEnabled if isRoot else qt.Qt.ItemIsDragEnabled

        elementItem.setFlags(flags)

        if isinstance(copyFrom, qt.QStandardItem):
            propsDict = OrderedDict()
            for i in range(copyFrom.rowCount()):
                childLevel0 = copyFrom.child(i, 0)
                if str(childLevel0.text()) == 'properties':
                    for j in range(childLevel0.rowCount()):
                        propsDict[str(childLevel0.child(j, 0).text())] =\
                            str(childLevel0.child(j, 1).text())
                    break
            propsDict['uuid'] = str(raycing.uuid.uuid4())
        else:
            propsDict = dict(self.getParams(obj))
            propsDict['uuid'] = 'top' if isRoot else str(raycing.uuid.uuid4())

        if isinstance(copyFrom, dict):
            propsUpd = copyFrom.get('properties')
            if propsUpd is not None:
                propsDict.update(propsUpd)

        elementItem.setDragEnabled(True)
        elprops = self.addProp(elementItem, 'properties')
        self.addObject(tree, elementItem, obj)

        propsDict['name'] = elementName
        hiddenParams = set(getattr(
            self.getVal(obj), 'hiddenParams', ()))

        for arg, argVal in propsDict.items():
            if arg == 'uuid':
                elementItem.setData(argVal, qt.Qt.UserRole)
                continue
            if arg in hiddenParams or (
                    tree is self.stageTree and arg in ('bl', 'pose')):
                continue
            refKind = raycing.ref_kind_for_arg(arg)
            if refKind is not None:
                argVal = raycing.normalize_ref(
                    argVal, self.beamLine, refKind, target='display')
            editorHint = raycing.get_argument_editor_hint(obj, arg)
            c0, c1 = self.addParam(elprops, arg, argVal, editorHint=editorHint)
            # tooltips of c0 and c1 have been already set except for comboboxes
            self.addComboboxToolTip(arg, c0, c1)
        if not isRoot:
            self.showDoc(elementItem.index())

        tree.expand(rootItem.index())
        self.capitalize(tree, elementItem)
        self.blUpdateLatchOpen = True
        elementItem.model().blockSignals(False)

        if tree is self.tree:
            self.updateBeamline(elementItem, newElement=obj)
        elif tree is self.feTree:
            self.updateBeamlineFEs(elementItem, newElement=obj)
        elif tree is self.stageTree:
            if not self.updateBeamlineStages(
                    propsDict['uuid'], self.treeToDict(elementItem)):
                self.stagesModel.removeRow(elementItem.row())
                return
            self.paintStatus(elementClassItem, 0)
        else:
            self.updateBeamlineMaterials(elementItem, newElement=obj)

        if tree is self.tree and not isRoot:
            if isinstance(copyFrom, dict) and methodProps is not None:
                self.autoAssignMethod(elementItem, methodProps)
            elif not isinstance(copyFrom, dict):
                self.autoAssignMethod(elementItem)

        self.isEmpty = False
        self.tabs.setCurrentWidget(tree)
        tree.setCurrentIndex(elementItem.index())
        tree.resizeColumnToContents(0)

        if not copyFrom and not isRoot and tree is self.tree and \
                self.callWizard:
            self.newElementCreated.emit(propsDict['uuid'])

    def refreshMountDependents(self, affected):
        if affected:
            self.beamLine.sort_flow()
            for child_id, child in affected:
                self.updateBeamlineModel((child_id, {'mount': child.mount}))

    def deleteElement(self, view, item):
        """
        call beamline.delete_element_by_id(item.uuid)
        then item.parent.removeRow(item.index().row())

        """
        objuuid = item.data(qt.Qt.UserRole)
        if view is self.stageTree:
            if self.blViewer is None:
                affected = self.beamLine.delete_stage_by_id(objuuid)
                self.refreshMountDependents(affected)
            else:
                self.blViewer.customGlWidget.delete_object(objuuid)
            self.stagesModel.removeRow(item.row())
            self.refreshFlowPanel()
            return

        if self.blViewer is not None:
            if view is self.tree:
                self.blViewer.customGlWidget.deletionQueue.append(objuuid)
                # only delete oe when it is safe
            self.blViewer.customGlWidget.delete_object(objuuid)
        elif view is self.tree and objuuid is not None:
            self.beamLine.delete_oe_by_id(objuuid)
        elif view is self.matTree and objuuid is not None:
            affected = self.beamLine.delete_mat_by_id(objuuid)
            self.refreshMountDependents(affected.items())

        oldname = str(item.text())

        if item.parent() is not None:
            beams = self.beamModel.findItems(objuuid, column=2)
            bRows = []
            bNames = []
            for bItem in beams:
                row = bItem.row()
                bRows.append(row)
                bNameItem = self.beamModel.item(row, 0)
                if bNameItem is not None:
                    bNames.append(str(bNameItem.text()))

            item.parent().removeRow(item.index().row())

            for bName in bNames:
                self.iterateRename(self.rootBLItem, bName, "None", ['beam'])
                self.iterateRename(self.rootPlotItem, bName, "None", ['beam'])

            for row in sorted(bRows, reverse=True):
                self.beamModel.removeRow(row)
        elif view is self.feTree:
            self.iterateRename(
                    self.rootFEItem, oldname, "None",
                    ['baseFE'])
            self.iterateRename(self.rootBLItem, oldname, "None",
                               ['figureError'])
            item.model().invisibleRootItem().removeRow(item.index().row())

        else:
            self.iterateRename(
                    self.rootMatItem, oldname, "None",
                    ['tlay', 'blay', 'coat', 'substrate',
                     'materialsIndex'])
            self.iterateRename(self.rootBLItem, oldname, "None",
                               ['material'])
            item.model().invisibleRootItem().removeRow(item.index().row())

        self.refreshFlowPanel()

    def addMethod(self, name, parentItem, outBeams, methProps=None):
        self.beamModel.sort(3)
        hiddenParams = set(getattr(
            self.getVal(name), 'hiddenParams', ()))

        elstr = str(parentItem.text())
        eluuid = parentItem.data(qt.Qt.UserRole)

        methodOutputDict = OrderedDict()

        if methProps is not None:
            methodInputDict = methProps.get('parameters')
            if not isinstance(methodInputDict, dict):
                methodInputDict = OrderedDict()
            else:
                methodInputDict = OrderedDict(
                    (arg, value) for arg, value in methodInputDict.items()
                    if arg not in hiddenParams or arg == 'needNewGlobal')
            if 'beam' in methodInputDict:
                refs = raycing.beam_input_ids(methodInputDict['beam'])
                names = [_getBeamName(self.beamModel, ref, 'beamGlobal')
                         for ref in refs]
                names = [name for name in names if name is not None]
                methodInputDict['beam'] = names if len(names) > 1 else (
                    names[0] if names else 'None')
        else:
            methodInputDict = OrderedDict()
            for pName, pVal in self.getParams(name):
                if pName == 'bl':
                    pVal = self.rootBLItem.text()  # Ever a case?
                elif 'beam' in pName:
                    fModel0 = qt.QSortFilterProxyModel()
                    fModel0.setSourceModel(self.beamModel)
                    fModel0.setFilterKeyColumn(1)
                    fModel0.setFilterRegExp('Global')
                    fModel = qt.QSortFilterProxyModel()
                    fModel.setSourceModel(fModel0)
                    fModel.setFilterKeyColumn(3)
                    regexp = self.intToRegexp(
                        self.nameToBLPos(eluuid))
                    fModel.setFilterRegExp(regexp)
                    lastIndex = fModel.rowCount() - 1
                    if pName.lower() == 'accubeam':
                        lastIndex = 0
                    pVal = fModel.data(fModel.index(lastIndex, 0)) if\
                        fModel.rowCount() > 0 else "None"
                methodInputDict[pName] = pVal

        if ('needNewGlobal' in hiddenParams and name.endswith('.propagate')
                and raycing.parametrize(
                    methodInputDict.get('needNewGlobal')) is True
                and 'beamGlobal' not in outBeams):
            outBeams = ['beamGlobal', *outBeams]

        # Will always auto-generate with new naming scheme
        for outstr in outBeams:
            outval = outstr.strip()
            beamName = '{0}_{1}'.format(elstr, outval[4:].lower())
            methodOutputDict[outval] = beamName

        self.blUpdateLatchOpen = False
        methodItem = self.addProp(parentItem, name.split('.')[-1] + '()')
        self.setIItalic(methodItem)
        methodProps = self.addProp(methodItem, 'parameters')
        self.addObject(self.tree, methodItem, name)

        for arg, argVal in methodInputDict.items():
            child0, child1 = self.addParam(methodProps, arg, argVal)
            if arg in hiddenParams:
                self.tree.setRowHidden(child0.row(), methodProps.index(), True)
            else:
                self.addComboboxToolTip(arg, child0, child1)

        methodOut = self.addProp(methodItem, 'output')

        for outval, beamName in methodOutputDict.items():
            child0, child1 = self.addParam(methodOut, outval, beamName)
            # self.addComboboxToolTip(outval, child0, child1)  # not needed

            self.beamModel.appendRow([qt.QStandardItem(beamName),
                                      qt.QStandardItem(outval),
                                      qt.QStandardItem(str(eluuid)),
                                      qt.QStandardItem(str(self.nameToBLPos(
                                          eluuid)))])
            try:
                self.beamLine.beamsDict[beamName] = None
            except KeyError:
                if _DEBUG_:
                    raise
                else:
                    pass

        self.showDoc(methodItem.index())
        self.blUpdateLatchOpen = True
        self.updateBeamline(methodItem, newElement=True)  # TODO: support user-selected methods
        self.isEmpty = False

    def addPlot(self, copyFrom=None, plotName=None, beamName=None,
                plotId=None):
        plotDefArgs = dict(raycing.get_params("xrt.plotter.XYCPlot"))
        axDefArgs = dict(raycing.get_params("xrt.plotter.XYCAxis"))
        plotProps = plotDefArgs

        if isinstance(copyFrom, dict):
            oe = raycing.parametrize(copyFrom.pop('oe', None))
            if oe is not None:
                copyFrom['drawOeArea'] = True

        if plotName is None and isinstance(copyFrom, dict):
            plotName = copyFrom.get('name')
        plotName = self.validObjectName(
            plotName or 'plot01', 'plot', default='plot')

        plotProps['title'] = plotName
        axHints = {'xaxis': {'label': 'x', 'unit': 'mm'},
                   'yaxis': {'label': 'y', 'unit': 'mm'},
                   'caxis': {'label': 'energy', 'unit': 'eV'}}

        if beamName is not None:
            plotProps['beam'] = beamName
            oeid = None
            oeobj = None
            beamType = 'local'
            beams = self.beamModel.findItems(beamName, column=0)

            for bItem in beams:
                row = bItem.row()
                oeid = str(self.beamModel.item(row, 2).text())
                beamType = str(self.beamModel.item(row, 1).text())
                break

            if oeid is not None:
                oeLine = self.beamLine.oesDict.get(oeid)
                if oeLine is not None:
                    oeobj = oeLine[0]

            if beamType.endswith('lobal') or is_screen(oeobj) or\
                    is_aperture(oeobj):
                axHints['yaxis']['label'] = 'z'

            plotProps['title'] =\
                f'{plotName}-{beamName}-{axHints["caxis"]["label"]}'

        for pname in ['xaxis', 'yaxis', 'caxis']:
            plotProps[pname] = copy.deepcopy(axDefArgs)
            if isinstance(copyFrom, dict):
                pval = copyFrom.pop(pname, None)
                if pval is not None:
                    plotProps[pname].update(pval)
            else:
                plotProps[pname].update(axHints[pname])

            plotProps[pname]['_object'] = "xrt.plotter.XYCAxis"

        if isinstance(copyFrom, dict):
            plotProps.update(copyFrom)
            plotItem, plotViewItem = self.addParam(
                    self.rootPlotItem, plotName, "Preview plot")
        else:
            plotItem, plotViewItem = self.addParam(
                    self.rootPlotItem, plotName, "Preview plot",
                    source=copyFrom)
        plotItem.setEditable(True)
        plotProps['name'] = plotName
        plotItem.setData(plotId or str(raycing.uuid.uuid4()), qt.Qt.UserRole)
        self.paintStatus(plotViewItem, 0)
        plotViewItem.setToolTip("Double click to preview")
        plotProps['_object'] = "xrt.plotter.XYCPlot"

        if isinstance(copyFrom, qt.QStandardItem):
            self.cpChLevel = 0
            self.copyChildren(plotItem, copyFrom)
        else:
            for pname, pval in plotProps.items():
                if pname in ['_object']:
                    self.addObject(self.plotTree, plotItem,
                                   "xrt.plotter.XYCPlot")
                elif pname in ['useQtWidget', 'oe', 'bl']:
                    continue
                elif pname in ['xaxis', 'yaxis', 'caxis']:
                    child0 = self.addProp(plotItem, pname)
                    for axname, axval in pval.items():
                        if axname == '_object':
                            self.addObject(self.plotTree, child0,
                                           "xrt.plotter.XYCAxis")
                            continue
                        c0, c1 = self.addParam(
                            child0, axname, axval, obj=xrtplot.XYCAxis)
                        self.addComboboxToolTip(axname, c0, c1)
                else:
                    arg_value = pval
                    c0, c1 = self.addParam(
                        plotItem, pname, arg_value, obj=xrtplot.XYCPlot)
                    self.addComboboxToolTip(pname, c0, c1)

        self.setPlotItemName(plotItem, plotName)

        self.showDoc(plotItem.index())
        self.capitalize(self.plotTree, plotItem)
#        self.plotTree.resizeColumnToContents(0)
        self.isEmpty = False
        self.tabs.setCurrentWidget(self.plotTree)

    def addInspectorPlot(self, plotProps):
        plotProps = copy.deepcopy(plotProps)
        beamTag = plotProps.get('beam')
        if isinstance(beamTag, tuple):
            beamName = _getBeamName(self.beamModel, beamTag[0], beamTag[1])
            if beamName is None:
                return
            plotProps['beam'] = beamName

        plotProps.pop('title', None)
        plotProps.pop('useQtWidget', None)
        self.addPlot(copyFrom=plotProps)

    def addPlotBeam(self, beamName):
        self.addPlot(beamName=beamName)

    def addComboboxToolTip(self, arg, c0, c1):
        delegate = self.tree.itemDelegateForColumn(1)
        if isinstance(delegate, qt.DynamicArgumentDelegate):
            delegate.setComboTooltip(c0, c1)

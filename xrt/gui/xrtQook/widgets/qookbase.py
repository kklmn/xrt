# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 17:59:25 2026

"""

__author__ = "Roman Chernikov, Konstantin Klementiev"
__date__ = "27 Jan 2026"

import os  # analysis:ignore
import sys  # analysis:ignore
import textwrap  # analysis:ignore
import traceback
import numpy as np  # analysis:ignore
import re  # analysis:ignore
from datetime import date  # analysis:ignore
from html import escape
import inspect  # analysis:ignore

from functools import partial  # analysis:ignore
from collections import OrderedDict  # analysis:ignore
import matplotlib as mpl

from .._constants import (redStr, isUnitsEnabled, useSlidersInTree,  # analysis:ignore
                          path_to_xrt, myTab, withSlidersInTree,
                          slidersInTreeScale, _DEBUG_)
from .._constants import DISPLAY_NUMBER_FORMAT
from .._objects_custom import (SphinxWorker, LevelRestrictedModel,  # analysis:ignore
                               BusyIconWorker)
from .custom import (QWebView, TreeViewEx, PlotViewer,  # analysis:ignore
                     QDockWidgetNoClose)

try:
    import pyopencl as cl
    cl_platforms = cl.get_platforms()
    isOpenCL = True
    isOpenStatus = 'present'
except ImportError:
    isOpenCL = False
    isOpenStatus = redStr.format('not found')
except cl.LogicError:
    isOpenCL = False
    isOpenStatus = 'is installed '+redStr.format('but no OpenCL driver found')
import platform as pythonplatform  # analysis:ignore
import webbrowser  # analysis:ignore

from ...commons import ext, config  # analysis:ignore
from ...commons.codegen import path_literal

sys.path.append(os.path.join('..', '..', '..', '..'))
import xrt  #analysis:ignore
from ....backends import raycing  # analysis:ignore
from ....backends.raycing import sources as rsources  # analysis:ignore
from ....backends.raycing import screens as rscreens  # analysis:ignore
from ....backends.raycing import detectors as rdetectors
from ....backends.raycing import materials as rmats  # analysis:ignore
from ....backends.raycing import figure_error as rfe  # analysis:ignore
from ....backends.raycing import stages as rstages
from ....backends.raycing import oes as roes  # analysis:ignore
from ....backends.raycing import apertures as rapts  # analysis:ignore
from ....backends.raycing import oes as roes  # analysis:ignore
from ....backends.raycing import run as rrun  # analysis:ignore
from ....backends.raycing.myopencl import ALL_CL_DEVICES  # analysis:ignore
from ....version import __version__ as xrtversion  # analysis:ignore
from .... import plotter as xrtplot  # analysis:ignore
from .... import runner as xrtrun  # analysis:ignore
from ...commons import qt  # analysis:ignore
from ...commons import gl  # analysis:ignore
from .. import tutorial  # analysis:ignore

from ... import xrtGlow as xrtglow  # analysis:ignore
from ...xrtGlow._constants import DEFAULT_SCENE_SETTINGS as DEFAULT_GLOW_SCENE_SETTINGS
from ...xrtGlow._utils import is_source, is_aperture, is_screen
from ...xrtGlow.widgets.inspector import (
    InstanceInspector, _getBeamName, _getArgumentUnit)  # analysis:ignore
from ...xrtGlow.widgets.scan import (
    SCAN_STAGE_PREFIX, ScanInstructionDialog, find_catalog_property)
from ...xrtGlow.widgets.nodeeditor import (
    HAS_QTPYNODEEDITOR, _FlowGraphPanel, FLOW_NODE_STYLES)

try:
    from ....backends.raycing.materials import elemental as rmatsel
    from ....backends.raycing.materials import compounds as rmatsco
    from ....backends.raycing.materials import crystals as rmatscr
    pdfMats = True
except ImportError:
    pdfMats = False
    print("no predef mats")

if sys.version_info < (3, 1):
    from inspect import getargspec
else:
    from inspect import getfullargspec as getargspec


class XrtQookBase(qt.QMainWindow):
    plotParamUpdate = qt.Signal(tuple)
    statusUpdate = qt.Signal(tuple)
    newElementCreated = qt.Signal(str)
    sig_resized = qt.Signal("QResizeEvent")
    sig_moved = qt.Signal("QMoveEvent")

    TABICONSIZE = 36

    def __init__(self, parent=None, loadLayout=None, projectFile=None,
                 webInspector=False):
        super().__init__(parent)
        self.xrtQookDir = os.path.dirname(os.path.abspath(__file__))
        self.setAcceptDrops(True)
        self.xrt_pypi_version = self.check_pypi_version()  # pypi_ver, cur_ver

        self.prbStart = 0
        self.prbRange = 100
        self.busyIconThread = None
        self.busyIconWorker = None
        self.busyIconActive = False
        self._pendingSphinxRender = None

        self.prepareViewer = False
        self.callWizard = True
        self.isGlowAutoUpdate = True
#        self.isGlowAutoUpdate = False
        self.experimentalMode = False
        self.experimentalModeFilter = ['propagate_wave',
                                       'diffract', 'expose_wave']
        self.statusUpdate.connect(self.updateProgressBar)
        self.iconsDir = os.path.join(self.xrtQookDir, '../_icons')
        self.setWindowIcon(qt.QIcon(os.path.join(self.iconsDir, 'xrQt1.ico')))

        self.xrtModules = ['rsources', 'rscreens', 'rdetectors',
                           'rmats', 'rmatsel', 'rmatsco', 'rmatscr',
                           'roes', 'rapts', 'rfe', 'rstages',
                           'rrun', 'raycing', 'xrtplot', 'xrtrun']

        self.objectFlag = qt.Qt.ItemFlags(qt.Qt.ItemIsEnabled)
        self.paramFlag = qt.Qt.ItemFlags(qt.Qt.ItemIsEnabled |
                                         qt.Qt.ItemIsSelectable)
        self.valueFlag = qt.Qt.ItemFlags(qt.Qt.ItemIsEnabled |
                                         qt.Qt.ItemIsEditable |
                                         qt.Qt.ItemIsSelectable)
        self.checkFlag = qt.Qt.ItemFlags(qt.Qt.ItemIsEnabled |
                                         qt.Qt.ItemIsUserCheckable |
                                         qt.Qt.ItemIsSelectable)

        self.initAllModels()
        self.initToolBar()
        self.initTabs()

        self.blViewer = None

        self._webserver = ext.LocalWebServer()
        self._webserver.start()
        print(f"Serving http://{self._webserver.host}:{self._webserver.port}/")

        # Add worker thread for handling rich text rendering
        self.sphinxThread = qt.QThread(self)
        self.sphinxWorker = SphinxWorker()
        self.sphinxWorker.moveToThread(self.sphinxThread)
        self.sphinxThread.started.connect(self.sphinxWorker.render)
        self.sphinxWorker.html_ready.connect(self._on_sphinx_thread_html_ready)
        self.sphinxWorker.html_ready.connect(self.sphinxThread.quit)
        self.sphinxThread.finished.connect(self._on_sphinx_thread_finished)

        mainBox = qt.QVBoxLayout()
        mainBox.setContentsMargins(0, 0, 0, 0)
        mainBox.addWidget(self.toolBar)
        tabsLayout = qt.QHBoxLayout()
        tabsLayout.addWidget(self.vToolBar)
        tabsLayout.addWidget(self.tabs)
#        mainBox.addWidget(self.tabs)
        mainBox.addItem(tabsLayout)
#        mainBox.addWidget(self.statusBar)
        mainBox.addWidget(self.progressBar)
        mainWidget = qt.QWidget()
        mainWidget.setMinimumWidth(240)
        mainWidget.setLayout(mainBox)

        if ext.isSphinx:
            self.webHelp = QWebView(webInspector)
            self.webHelp.page().setLinkDelegationPolicy(2)
            self.webHelp.history().clear()
            self.webHelp.page().history().clear()
            self.webHelp.setContextMenuPolicy(qt.Qt.CustomContextMenu)
            self.webHelp.customContextMenuRequested.connect(self.docMenu)

            self.lastBrowserLink = ''
            self.webHelp.page().linkClicked.connect(
                partial(self.linkClicked), type=qt.Qt.UniqueConnection)
        else:
            self.webHelp = qt.QTextEdit()
            self.webHelp.setFont(self.defaultFont)
            self.webHelp.setReadOnly(True)
        self.webHelp.setMinimumWidth(240)
        self.webHelp.setMinimumHeight(520)

        self.setCentralWidget(mainWidget)
        self.initAllTrees()
        self.refreshFlowPanel()
        self.blRunGlow()
        self.initDocWidgets()
        style = "QMainWindow::separator {width: 7px;} " \
            "QMainWindow::separator:hover {background-color: #6087cefa;}"
        self.setStyleSheet(style)

        self.newElementCreated.connect(self.runElementViewer)

        self.showWelcomeScreen()

        if loadLayout is not None or projectFile is not None:
            self.importLayout(layoutJSON=loadLayout, filename=projectFile)

    def initDocWidgets(self):
        self.setTabPosition(qt.Qt.AllDockWidgetAreas,
                            qt.QTabWidget.North)
        dockFeatures = (qt.QDockWidget.DockWidgetMovable |
                        qt.QDockWidget.DockWidgetFloatable)

        self.tabNames = "Live Doc", "xrtGlow"
        self.tabNameGlow = self.tabNames[1]
        self.tabWidgets = self.webHelp, self.blViewer
        tabIcons = "icon-help.png", "glow_3t_256.png"
        self.docks = []
        self.dockIDs = {}
        for i, (tabName, w, tabIcon) in enumerate(zip(
                self.tabNames, self.tabWidgets, tabIcons)):
            dock = QDockWidgetNoClose(tabName, self)
            dock.setAllowedAreas(qt.Qt.RightDockWidgetArea)
            dock.setFeatures(dockFeatures)
            dock.topLevelChanged.connect(dock.changeWindowFlags)
            dock.visibilityChanged.connect(
                partial(dock.setProperty, 'tabVisible'))
            self.addDockWidget(qt.Qt.RightDockWidgetArea, dock)
            dock.setWidget(w)
            dock.dockIcon = qt.QIcon(os.path.join(self.iconsDir, tabIcon))
            if i == 0:
                dock0 = dock
            else:
                self.tabifyDockWidget(dock0, dock)
            self.docks.append(dock)
            self.dockIDs[tabName] = dock

        self._resizingDocks = False
        self.tabWidget = None
        for tab in self.findChildren(qt.QTabBar):
            if tab.tabText(0) == self.tabNames[0]:
                self.tabWidget = tab
                break
        style = "QTabWidget>QWidget>QWidget {background: palette(window);}"\
            "QTabBar::tab {padding: 2px 10px 0px 10px;"\
            "margin-left: 1px; margin-right: 1px; IB} "\
            "QTabBar::tab:hover {background: #6087cefa;}"\
            "QTabBar::tab:selected {border-top: 3px solid lightblue; "\
            "font-weight: 700; AB}"
        # if csi.onMac:
        AB = f"background: white; height: {self.TABICONSIZE};"
        IB = f"height: {self.TABICONSIZE};"
        style = style.replace("AB", AB).replace("IB", IB)
        self.tabWidget.setStyleSheet(style)
        iconSize = int(self.TABICONSIZE)
        self.tabWidget.setIconSize(qt.QSize(iconSize, iconSize))

        self.setTabIcons()

    def resizeEvent(self, event):
        activeIndex = self.tabWidget.currentIndex()
        if activeIndex != -1:
            tabText = self.tabWidget.tabText(activeIndex)
            raisedDock = self.dockIDs.get(tabText)
            oldTotal = event.oldSize().width()
            oldRightW = raisedDock.widget().width()
        else:
            raisedDock = None

        super().resizeEvent(event)

        if raisedDock is None:
            return
        if self._resizingDocks:
            return
        factor = self.width() / oldTotal
        newRightW = round(oldRightW * factor)
        self._resizingDocks = True
        try:
            self.resizeDocks([raisedDock], [newRightW], qt.Qt.Horizontal)
        finally:
            self._resizingDocks = False

    def restoreGlowViewport(self, size):
        dock = self.dockIDs[self.tabNameGlow]
        host = dock if dock.isFloating() else self
        if host is self and self.isVisible():
            if self.isMaximized():
                self.showNormal()
            self.layout().activate()
            shownDock = next((d for d in self.docks
                              if not d.isFloating() and d.property('tabVisible')),
                             dock)
            self.blViewer.resize(shownDock.widget().size())
        wasResizing = self._resizingDocks
        self._resizingDocks = True
        try:
            glowSize = self.blViewer.restoreViewportSize(size, host)
            if glowSize is not None and host is self:
                self.resizeDocks([dock], [glowSize.width()], qt.Qt.Horizontal)
                self.layout().activate()
                dock.resize(shownDock.size())
        finally:
            self._resizingDocks = wasResizing

    def setTabIcons(self):
        for dock, tabName in zip(self.docks, self.tabNames):
            # tab order is unknown:
            for itab in range(self.tabWidget.count()):
                if self.tabWidget.tabText(itab) == tabName:
                    break
            else:
                continue
            self.tabWidget.setTabIcon(itab, dock.dockIcon)

    def check_pypi_version(self):
        try:
            import requests
            import distutils.version as dv
            import json
            PyPI = 'https://pypi.python.org/pypi/xrt/json'
            req = requests.get(PyPI, timeout=10)
            if req.status_code != requests.codes.ok:
                return
            rels = json.loads(req.text)['releases']
            v = max([dv.LooseVersion(r) for r in rels if 'b' not in r])
            return v, dv.LooseVersion(xrtversion)
        except Exception:
            pass

    def _addAction(self, module, elname, afunction, menu):
        objName = '{0}.{1}'.format(module.__name__, elname)
        elAction = qt.QAction(menu)
        elAction.setText(elname)
        elAction.hovered.connect(partial(self.showObjHelp, objName))
        elAction.triggered.connect(partial(afunction, elname, objName))
        menu.addAction(elAction)

    def initToolBar(self):
        newBLAction = qt.QAction(
            qt.QIcon(os.path.join(self.iconsDir, 'filenew.png')),
            'New Beamline Layout',
            self)
        newBLAction.setShortcut('Ctrl+N')
        newBLAction.setIconText('New Beamline Layout')
        newBLAction.triggered.connect(self.newBL)

        loadBLAction = qt.QAction(
            qt.QIcon(os.path.join(self.iconsDir, 'fileopen.png')),
            'Load Beamline Layout',
            self)
        loadBLAction.setShortcut('Ctrl+L')
        loadBLAction.triggered.connect(partial(self.importLayout, None, None))

        saveBLAction = qt.QAction(
            qt.QIcon(os.path.join(self.iconsDir, 'filesave.png')),
            'Save Beamline Layout',
            self)
        saveBLAction.setShortcut('Ctrl+S')
        saveBLAction.triggered.connect(self.exportLayout)

        saveBLAsAction = qt.QAction(
            qt.QIcon(os.path.join(self.iconsDir, 'filesaveas.png')),
            'Save Beamline Layout As ...',
            self)
        saveBLAsAction.setShortcut('Ctrl+A')
        saveBLAsAction.triggered.connect(self.exportLayoutAs)

        generateCodeAction = qt.QAction(
            qt.QIcon(os.path.join(self.iconsDir, 'pythonscript.png')),
            'Generate Python Script',
            self)
        generateCodeAction.setShortcut('Ctrl+G')
        generateCodeAction.triggered.connect(self.generateCode)

        saveScriptAction = qt.QAction(
            qt.QIcon(os.path.join(self.iconsDir, 'pythonscriptsave.png')),
            'Save Python Script',
            self)
        saveScriptAction.setShortcut('Alt+S')
        saveScriptAction.triggered.connect(self.saveCode)

        saveScriptAsAction = qt.QAction(
            qt.QIcon(os.path.join(self.iconsDir, 'pythonscriptsaveas.png')),
            'Save Python Script As ...',
            self)
        saveScriptAsAction.setShortcut('Alt+A')
        saveScriptAsAction.triggered.connect(self.saveCodeAs)

        runScriptAction = qt.QAction(
            qt.QIcon(os.path.join(self.iconsDir, 'run.png')),
            'Save Python Script And Run',
            self)
        runScriptAction.setShortcut('Ctrl+F5')
        runScriptAction.triggered.connect(self.execCode)

        glowAction = qt.QAction(
            qt.QIcon(os.path.join(self.iconsDir, 'view-refresh-5.png')),
            # qt.QIcon(os.path.join(self.iconsDir, '3dg_256.png')),
            'Enable xrtGlow Live Update',
            self)
        if gl.isOpenGL:
            glowAction.setShortcut('Ctrl+F1')
            glowAction.setCheckable(True)
            glowAction.setChecked(True)
            glowAction.toggled.connect(self.toggleGlow)

        OCLAction = qt.QAction(
            qt.QIcon(os.path.join(self.iconsDir, 'GPU4.png')),
            'OpenCL Info',
            self)
        if isOpenCL:
            OCLAction.setShortcut('Alt+I')
            OCLAction.triggered.connect(self.showOCLinfo)

        tutorAction = qt.QAction(
            qt.QIcon(os.path.join(self.iconsDir, 'icon-info.png')),
            'Show Welcome Screen',
            self)
        tutorAction.setShortcut('Ctrl+H')
        tutorAction.triggered.connect(self.showWelcomeScreen)

#        aboutAction = qt.QAction(
#            qt.QIcon(os.path.join(self.iconsDir, 'dialog-information.png')),
#            'About xrtQook',
#            self)
#        aboutAction.setShortcut('Ctrl+I')
#        aboutAction.triggered.connect(self.aboutCode)

        self.vToolBar = qt.QToolBar('Add Elements buttons')
        self.vToolBar.setOrientation(qt.Qt.Vertical)
        self.vToolBar.setIconSize(qt.QSize(64, 64))

        menuNames = ['Add Source', 'Add Optic', 'Add Aperture', 'Add Screen',
                     'Add Material', 'Add Figure Error', 'Add Stage',
                     'Add Plot']
        tabNames = ['Beamline']*4 + ['Materials', 'Figure Error', 'Stages',
                                     'Plots']
        modules = [rsources, roes, rapts, rscreens, rmats, rfe, rstages, None]
        methods = [self.addElement]*7 + [self.addPlot]
        pngs = ['add-source.png', 'add-oe.png', 'add-aperture.png',
                'add-screen.png', 'add-material.png', 'add-figure-error.png',
                'add-stage.png', 'add-plot.png']
        for menuName, amodule, afunction, aicon, tabName in zip(
                menuNames, modules, methods, pngs, tabNames):
            amenuButton = qt.QToolButton()
            amenuButton.setIcon(qt.QIcon(os.path.join(self.iconsDir, aicon)))
            amenuButton.setToolTip(menuName + ' to tab ' + tabName)

            tmenu = qt.QMenu(amenuButton)
            if amodule is not None:
                if hasattr(amodule, '__allSectioned__'):
                    for sec, elnames in list(amodule.__allSectioned__.items()):
                        if isinstance(elnames, (tuple, list)):
                            smenu = tmenu.addMenu(sec)
                            for elname in elnames:
                                self._addAction(
                                    amodule, elname, afunction, smenu)
                        else:  # as single entry itself
                            self._addAction(amodule, sec, afunction, tmenu)
                    if menuName.endswith('Material'):
                        pdmmenu = tmenu.addMenu(self.tr("Predefined"))
                        for mlibname, mlib in zip(
                                ['Elemental', 'Compounds', 'Crystals'],
                                [rmatsel, rmatsco, rmatscr]):
                            pdflmenu = pdmmenu.addMenu(self.tr(mlibname))
                            for ssec, snames in list(
                                    mlib.__allSectioned__.items()):
                                if isinstance(snames, (tuple, list)):
                                    pdfsmenu = pdflmenu.addMenu(ssec)
                                    for sname in snames:
                                        self._addAction(
                                                mlib, sname, self.addElement,
                                                pdfsmenu)
                                else:
                                    self._addAction(
                                            mlib, ssec, self.addElement,
                                            pdflmenu)

                else:  # only with __all__
                    for elname in amodule.__all__:
                        self._addAction(amodule, elname, afunction, tmenu)
                if amodule is rscreens:
                    self._addAction(
                        rdetectors, 'DetectorScreen', afunction, tmenu)
            else:
                for beamType in ['Local Beams', 'Global Beams']:
                    subAction = qt.QAction(self)
                    subAction.setText(beamType)
                    subAction.hovered.connect(partial(
                        self.populateBeamsMenu, subAction, beamType))
                    tmenu.addAction(subAction)
            amenuButton.setMenu(tmenu)
            amenuButton.setPopupMode(qt.QToolButton.InstantPopup)
            self.vToolBar.addWidget(amenuButton)
            if menuName in ['Add Screen', 'Add Stage']:
                self.vToolBar.addSeparator()

        self.tabs = qt.QTabWidget()
        # compacting the default (wider) tabs: (doesn't work in macOS)
#        self.tabs.setStyleSheet("QTabBar::tab {padding: 5px 5px 5px 5px;}")
        self.toolBar = qt.QToolBar('Action buttons')

#        self.statusBar = qt.QStatusBar()
#        self.statusBar.setSizeGripEnabled(False)
        self.progressBar = qt.QProgressBar()
        self.progressBar.setTextVisible(True)
        self.progressBar.setRange(0, 100)
        self.progressBar.setAlignment(qt.Qt.AlignCenter)
        self._normalProgressBarStyle = self.progressBar.styleSheet()
        self._sourceProgressBarStyle = (
            "QProgressBar {"
            "border: 1px solid #2563eb;"
            "background: #eff6ff;"
            "color: #1d4ed8;"
            "text-align: center;"
            "}"
            "QProgressBar::chunk { background: #3b82f6; }"
        )
        self.toolBar.addAction(newBLAction)
        self.toolBar.addAction(loadBLAction)
        self.toolBar.addAction(saveBLAction)
        self.toolBar.addAction(saveBLAsAction)
        self.toolBar.addSeparator()
        self.toolBar.addAction(generateCodeAction)
        self.toolBar.addAction(saveScriptAction)
        self.toolBar.addAction(saveScriptAsAction)
        self.toolBar.addAction(runScriptAction)
        self.toolBar.addSeparator()
        if gl.isOpenGL:
            self.toolBar.addAction(glowAction)
        if isOpenCL:
            self.toolBar.addAction(OCLAction)
        self.toolBar.addAction(tutorAction)
#        self.toolBar.addAction(aboutAction)

        amt = qt.QShortcut(self)
        amt.setKey(qt.Qt.CTRL + qt.Qt.Key_E)
        amt.activated.connect(self.toggleExperimentalMode)

    def populateBeamsMenu(self, sender, beamType):
        # sender = self.sender()
        subMenu = qt.QMenu(self)
        for ibeam in range(self.rootBeamItem.rowCount()):
            if beamType[:5] in str(self.rootBeamItem.child(
                    ibeam, 1).text()):
                pAction = qt.QAction(self)
                beamName = self.rootBeamItem.child(ibeam, 0).text()
                pAction.setText(beamName)
                pAction.triggered.connect(
                    partial(self.addPlotBeam, beamName))
                subMenu.addAction(pAction)
        sender.setMenu(subMenu)

    def initTabs(self):
        self.tree = TreeViewEx()
        self.matTree = TreeViewEx()
        self.plotTree = TreeViewEx()
        self.feTree = TreeViewEx()
        self.stageTree = TreeViewEx()
#        self.tree = qt.QTreeView()
#        self.matTree = qt.QTreeView()
#        self.plotTree = qt.QTreeView()
        self.runTree = qt.QTreeView()

        self.defaultFont = qt.QFont("Consolas", 10, weight=400)

        for itree in [self.tree, self.matTree, self.feTree, self.stageTree,
                      self.plotTree, self.runTree]:
            itree.setContextMenuPolicy(qt.Qt.CustomContextMenu)
            itree.clicked.connect(self.showDoc)

        self.plotTree.customContextMenuRequested.connect(self.plotMenu)
        self.plotTree.objDoubleClicked.connect(self.runPlotViewer)
        self.matTree.customContextMenuRequested.connect(self.matMenu)
        self.matTree.objDoubleClicked.connect(self.runMaterialViewer)
        self.feTree.customContextMenuRequested.connect(self.feMenu)
        self.feTree.objDoubleClicked.connect(self.runSurfViewer)
        self.stageTree.customContextMenuRequested.connect(self.stageMenu)
        self.stageTree.objDoubleClicked.connect(self.runStageViewer)
        self.tree.customContextMenuRequested.connect(self.openMenu)
        self.tree.objDoubleClicked.connect(self.runElementViewer)

        self.codeEdit = ext.PythonTextEdit()
        self.codeEdit.setFont(self.defaultFont)
        self.codeEdit.classClicked.connect(self.showObjHelp)

        self.descrEdit = qt.QTextEdit()
        self.descrEdit.setFont(self.defaultFont)
        self.descrEdit.textChanged.connect(self.updateDescription)
        self.typingTimer = qt.QTimer(self)
        self.typingTimer.setSingleShot(True)
        self.typingTimer.timeout.connect(self.updateDescriptionDelayed)

        self.setGeometry(100, 100, 1200, 600)

        self.qprocess = qt.QProcess()
        self.qprocess.setProcessChannelMode(qt.QProcess.MergedChannels)
        self.qprocess.readyReadStandardOutput.connect(self.readStdOutput)
        qt.QShortcut("Ctrl+X", self, self.qprocess.kill)
        self.codeConsole = qt.QTextEdit()
        self.codeConsole.setFont(self.defaultFont)
        self.codeConsole.setReadOnly(True)

        self.hasFlowPanel = HAS_QTPYNODEEDITOR
        if self.hasFlowPanel:
            self.makeFlowPanel()
            self.tabs.addTab(self.flowPanel, "Flow")
        self.tabs.addTab(self.tree, "Beamline")
        self.tabs.addTab(self.matTree, "Materials")
        self.tabs.addTab(self.feTree, "Figure Error")
        self.tabs.addTab(self.stageTree, "Stages")
        self.tabs.addTab(self.plotTree, "Plots")
        self.tabs.addTab(self.runTree, "Job Settings")
        self.tabs.addTab(self.descrEdit, "Description")
        self.tabs.addTab(self.codeEdit, "Code")
        self.tabs.addTab(self.codeConsole, "Console")
        self.tabs.currentChanged.connect(self.onTabsCurrentChanged)

    def makeFlowPanel(self):
        layout = qt.QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        self.flowGraphWidget = _FlowGraphPanel(self)
        if self.flowGraphWidget.scene is not None:
            self.flowGraphWidget.scene.node_double_clicked.connect(
                self.onFlowNodeDoubleClicked)
            self.flowGraphWidget.scene.connection_created.connect(
                self.onFlowConnectionCreated)
        layout.addWidget(self.flowGraphWidget)
        self.flowPanel = qt.QWidget(self)
        self.flowPanel.setLayout(layout)

    def onTabsCurrentChanged(self, tab):
        self.showDescrByTab(tab)
        if (self.hasFlowPanel and hasattr(self, 'flowPanel') and
                self.tabs.widget(tab) is self.flowPanel):
            self.refreshFlowPanel()

    def onFlowNodeDoubleClicked(self, node):
        element_id = getattr(node.model, 'element_id', None)
        if element_id is not None:
            self.runElementViewer(element_id)

    def _findBeamlineItemByUuid(self, element_id):
        if getattr(self, 'rootBLItem', None) is None:
            return None
        for iel in range(self.rootBLItem.rowCount()):
            item = self.rootBLItem.child(iel, 0)
            if str(item.data(qt.Qt.UserRole)) == str(element_id):
                return item
        return None

    def _findMethodBeamValueItem(self, element_item):
        if element_item is None:
            return None
        for ich in range(element_item.rowCount()):
            method_item = element_item.child(ich, 0)
            if method_item is None:
                continue
            method_name = str(method_item.text())
            if method_name in ['_object', 'properties']:
                continue
            for jch in range(method_item.rowCount()):
                branch_item = method_item.child(jch, 0)
                if branch_item is None or str(branch_item.text()) != 'parameters':
                    continue
                for kch in range(branch_item.rowCount()):
                    key_item = branch_item.child(kch, 0)
                    if key_item is None:
                        continue
                    if str(key_item.text()) == 'beam':
                        return branch_item.child(kch, 1)
        return None

    def onFlowConnectionCreated(self, connection):
        input_node, output_node = connection.nodes
        if input_node is None or output_node is None:
            return

        target_id = getattr(input_node.model, 'element_id', None)
        source_id = getattr(output_node.model, 'element_id', None)
        if target_id is None or source_id is None:
            return

        beam_name = _getBeamName(self.beamModel, source_id)
        if beam_name is None:
            return

        target_item = self._findBeamlineItemByUuid(target_id)
        value_item = self._findMethodBeamValueItem(target_item)
        if value_item is None:
            return

        selected = raycing.beam_input_ids(self.getParamItemValue(value_item))
        if (beam_name in selected or
                beam_name not in self.beamInputChoices(value_item.index())):
            return

        self.setParamItemValue(
            value_item, 'beam', list(selected) + [beam_name])

    def beamInputChoices(self, index):
        element = index.parent().parent().parent()
        excluded = {str(element.data(qt.Qt.UserRole))}
        while True:
            downstream = {
                elementId for elementId, operations in self.beamLine.flowU.items()
                for operation in operations.values()
                if excluded.intersection(
                    raycing.beam_input_ids(operation.get('beam')))}
            if downstream <= excluded:
                break
            excluded.update(downstream)
        return [
            self.beamModel.item(row, 0).text()
            for row in range(self.beamModel.rowCount())
            if self.beamModel.item(row, 1).text() == 'beamGlobal'
            and self.beamModel.item(row, 2).text() not in excluded]

    def refreshFlowPanel(self):
        if (not hasattr(self, 'flowGraphWidget') or
                getattr(self, 'beamLine', None) is None):
            return

        nodes = OrderedDict()
        edges = []
        order = []
        seen = set()

        def add_node(oeid, oeLine):
            if oeid in nodes or oeLine is None:
                return
            oeObj = oeLine[0]
            if oeObj.name == "VirtualScreen":
                return
            if is_source(oeObj):
                node_kind = 'source'
            elif is_aperture(oeObj):
                node_kind = 'aperture'
            elif is_screen(oeObj):
                node_kind = 'screen'
            else:
                node_kind = 'oe'
            nodes[oeid] = {
                'title': oeObj.name,
                'subtitle': type(oeObj).__name__,
                'node_kind': node_kind,
                'style': FLOW_NODE_STYLES.get(node_kind),
            }
            order.append(oeid)

        for oeid in self.beamLine.flowU.keys():
            add_node(oeid, self.beamLine.oesDict.get(oeid))

        for oeid, oeLine in self.beamLine.oesDict.items():
            add_node(oeid, oeLine)

        for target_id, target_operations in self.beamLine.flowU.items():
            for kwargset in target_operations.values():
                for source_id in raycing.beam_input_ids(kwargset.get('beam')):
                    edge = (source_id, target_id)
                    if (source_id in nodes and target_id in nodes and
                            edge not in seen):
                        edges.append(edge)
                        seen.add(edge)

        self.flowGraphWidget.set_graph(nodes, edges, order)

    def runElementViewer(self, oeuuid=None):
        oe = self.beamLine.oesDict.get(oeuuid)
        if oe is None:
            return
        oeObj = oe[0]
        oeType = oe[-1]
        blName = self.beamLine.name
        oeProps = raycing.get_init_kwargs(oeObj, compact=False,
                                          blname=blName)
        oeProps.update({'uuid': oeuuid})
        oeInitProps = {}
        for argName, argValue in oeProps.items():
            if hasattr(oeObj, f'_{argName}Init'):
                oeInitProps[argName] = getattr(oeObj, f'_{argName}Init')
            refKind = raycing.ref_kind_for_arg(argName)
            if refKind is not None:
                oeProps[argName] = raycing.normalize_ref(
                    argValue, self.beamLine, refKind, target='display')

        catDict = {'Position': raycing.orientationArgSet}
        if oeType == 0:  # source
            if hasattr(oeObj, 'eE'):
                catDict.update({
                    'Electron Beam': rsources.electronBeamArgSet,
                    'Magnetic Structure': rsources.magneticStructureArgSet})

            catDict.update({
                    'Distributions': rsources.distributionsArgSet,
                    'Source Limits': rsources.sourceLimitsArgSet})
        else:
            catDict.update({'Shape': raycing.shapeArgSet})

        if any([hasattr(oeObj, arg) for arg in raycing.diagnosticArgs]):
            catDict.update({
                'Diagnostic': raycing.diagnosticArgs})
            diagProps = {argName: getattr(oeObj, argName) for
                         argName in raycing.diagnosticArgs if
                         hasattr(oeObj, argName)}
            oeProps.update(diagProps)

        glowObj = getattr(self, 'blViewer', None)
        glWidget = getattr(glowObj, 'customGlWidget', None)
        elViewer = InstanceInspector(self, oeProps,
                                     initDict=oeInitProps,
                                     epicsDict=getattr(
                                             glWidget, 'epicsInterface', None),
                                     viewOnly=False,
                                     beamLine=self.beamLine,
                                     categoriesDict=catDict,
                                     transformDict=getattr(
                                             glWidget, 'meshDict', None))
        addInspectorPlot = getattr(self, 'addInspectorPlot', None)
        if addInspectorPlot is not None:
            elViewer.plotConfigCreated.connect(addInspectorPlot)

        if glWidget is not None:
            glWidget.beamUpdated.connect(elViewer.update_beam)
            plotWidget = elViewer.dynamicPlotWidget
            if hasattr(plotWidget, 'propagationRequested'):
                plotWidget.propagationRequested.connect(partial(
                    glWidget.request_propagation_once, accumulating=True))
                glWidget.propagationComplete.connect(
                    plotWidget.on_propagation_complete)
                glWidget.accumulationStopped.connect(
                    plotWidget.stop_accumulation)
            glWidget.oePropsUpdated.connect(elViewer.update_param)
            # TODO: update/redraw Qook tree immediately after inspector edits
            elViewer.propertiesChanged.connect(
                    partial(glWidget.update_beamline, oeuuid,
                            sender='OEE'))
            elViewer.scanCreated.connect(self.addGlowScanItem)
#            elViewer.propertiesChanged.connect(
#                    partial(self.updateBeamlineModel, oeuuid))
#        if (elViewer.exec_()):
        elViewer.show()

    def runMaterialViewer(self, matuuid=None):
        matobj = self.beamLine.materialsDict.get(matuuid)
        if matobj is None:
            return
        blName = self.beamLine.name
        matProps = raycing.get_init_kwargs(matobj, compact=False,
                                           blname=blName)
        matProps.update({'uuid': matuuid})
        for argName, argValue in matProps.items():
            refKind = raycing.ref_kind_for_arg(argName)
            if refKind is not None:
                matProps[argName] = raycing.normalize_ref(
                    argValue, self.beamLine, refKind, target='display')
        glowObj = getattr(self, 'blViewer', None)
        glWidget = getattr(glowObj, 'customGlWidget', None)
        matViewer = InstanceInspector(self, matProps, beamLine=self.beamLine,
                                      viewOnly=False)
        if glWidget is not None:
            matViewer.propertiesChanged.connect(
                    partial(glWidget.update_beamline, matuuid, sender='OEE'))
            matViewer.propertiesChanged.connect(
                matViewer.dynamicPlotWidget.calculate)
        matViewer.show()

    def runPlotViewer(self, plotName):

        for i in range(self.rootPlotItem.rowCount()):
            plotItem = self.rootPlotItem.child(i, 0)
            if str(plotItem.text()) == plotName:
                break
        else:
            return

        plotsDict = self.treeToDict(plotItem)
        plotId = plotItem.data(qt.Qt.UserRole)

        plotViewer = PlotViewer(plotsDict, self, viewOnly=False,
                                beamLine=self.beamLine, plotId=plotId)
        self.plotParamUpdate.connect(plotViewer.update_plot_param)
        plotViewer.dynamicPlot.plotParamChanged.connect(self.updatePlotTree)
        if hasattr(self, 'blViewer') and self.blViewer is not None:
            self.blViewer.customGlWidget.beamUpdated.connect(
                    plotViewer.update_beam)
            glWidget = self.blViewer.customGlWidget
            plotViewer.dynamicPlot.propagationRequested.connect(partial(
                glWidget.request_propagation_once, accumulating=True))
            glWidget.propagationComplete.connect(
                plotViewer.dynamicPlot.on_propagation_complete)
            glWidget.accumulationStopped.connect(
                plotViewer.dynamicPlot.stop_accumulation)
        if (plotViewer.show()):
            pass

    def updatePlotTree(self, paramTuple):
        plotId, objName, paramName, value = paramTuple
        for row in range(self.rootPlotItem.rowCount()):
            plotItem = self.rootPlotItem.child(row, 0)
            if str(plotItem.data(qt.Qt.UserRole)) == str(plotId):
                break
        else:
            return

        parentItem = plotItem
        if objName in ('xaxis', 'yaxis', 'caxis'):
            for row in range(plotItem.rowCount()):
                axisItem = plotItem.child(row, 0)
                if str(axisItem.text()) == objName:
                    parentItem = axisItem
                    break
            else:
                return

        for row in range(parentItem.rowCount()):
            nameItem = parentItem.child(row, 0)
            if str(nameItem.text()) != paramName:
                continue
            valueItem = parentItem.child(row, 1)
            if paramName == 'beam':
                value = (_getBeamName(self.beamModel, *value)
                         if raycing.is_sequence(value) and len(value) == 2
                         else None)
            signalsBlocked = self.plotModel.blockSignals(True)
            try:
                self.setParamItemValue(valueItem, paramName, value)
            finally:
                self.plotModel.blockSignals(signalsBlocked)
            self.plotTree.viewport().update()
            return

    def runSurfViewer(self, surfuuid=None):
        surfobj = self.beamLine.fesDict.get(surfuuid)
        if surfobj is None:
            return
        blName = self.beamLine.name
        surfProps = raycing.get_init_kwargs(surfobj, compact=False,
                                            blname=blName)
        surfProps.update({'uuid': surfuuid})

        for argName, argValue in surfProps.items():
            refKind = raycing.ref_kind_for_arg(argName)
            if refKind is not None:
                surfProps[argName] = raycing.normalize_ref(
                    argValue, self.beamLine, refKind, target='display')
        glowObj = getattr(self, 'blViewer', None)
        glWidget = getattr(glowObj, 'customGlWidget', None)
        surfViewer = InstanceInspector(self, surfProps, beamLine=self.beamLine,
                                       viewOnly=False)
        if glWidget is not None:

            surfViewer.propertiesChanged.connect(
                    partial(glWidget.update_beamline, surfuuid,
                            sender='OEE'))
            surfViewer.propertiesChanged.connect(
                    surfViewer.dynamicPlotWidget.update_surface)
        surfViewer.show()

    def runStageViewer(self, stageId):
        stage = self.beamLine.stagesDict.get(stageId)
        if stage is None:
            return
        props = raycing.get_init_kwargs(stage, compact=False)
        for key in ('bl', 'pose'):
            props.pop(key, None)
        props['uuid'] = stageId
        for key, value in props.items():
            ref_kind = raycing.ref_kind_for_arg(key)
            if ref_kind is not None:
                props[key] = raycing.normalize_ref(
                    value, self.beamLine, ref_kind, target='display')
        viewer = InstanceInspector(self, props, beamLine=self.beamLine)
        viewer.propertiesChanged.connect(
            partial(self.updateBeamlineStages, stageId))
        viewer.scanCreated.connect(self.addGlowScanItem)
        viewer.show()

    def adjustUndockedPos(self, isFloating):
        if isFloating:
            self.sender().move(100, 100)
            self.sender().updateGeometry()

    def readStdOutput(self):
        output = bytes(self.qprocess.readAllStandardOutput()).decode()
        self.codeConsole.append(output.rstrip())

    def docMenu(self, position):
        menu = qt.QMenu()
        menu.addAction("Zoom In", partial(self.zoomDoc, 1))
        menu.addAction("Zoom Out", partial(self.zoomDoc, -1))
        menu.addAction("Zoom reset", partial(self.zoomDoc, 0))
#        menu.addSeparator()
#        if str(self.webHelp.url().toString()).startswith('http:'):
#            menu.addAction("Back", self.goBack)
#            if self.webHelp.history().canGoForward():
#                menu.addAction("Forward", self.webHelp.forward)
        menu.exec_(self.webHelp.mapToGlobal(position))

#    def goBack(self):
#        if self.webHelp.history().canGoBack():
#            self.webHelp.back()
#        else:
#            self.webHelp.page().showHelp.emit()

    def zoomDoc(self, factor):
        """Zoom in/out/reset"""
        try:
            textSize = self.webHelp.textSizeMultiplier()
            zoomtype = 'textSizeMultiplier'
        except AttributeError:
            try:
                textSize = self.webHelp.zoomFactor()
                zoomtype = 'zoomFactor'
            except AttributeError:
                return

        if factor == 0:
            textSize = 1.
        elif factor == 1:
            if textSize < 2:
                textSize += 0.1
        elif textSize > 0.1:
            textSize -= 0.1

        if zoomtype == 'textSizeMultiplier':
            self.webHelp.setTextSizeMultiplier(textSize)
        elif zoomtype == 'zoomFactor':
            self.webHelp.setZoomFactor(textSize)

    def initAllTrees(self, blProps=None, runProps=None):
        self.blUpdateLatchOpen = False
        comboDelegate = qt.DynamicArgumentDelegate(
            mainWidget=self, formatDisplay=self.formatParamDisplay)

        # plotTree view
        self.plotTree.setModel(self.plotModel)
        self.plotTree.setAlternatingRowColors(True)
        self.plotTree.setSortingEnabled(False)
        self.plotTree.setHeaderHidden(False)
        self.plotTree.setSelectionBehavior(qt.QAbstractItemView.SelectItems)
        self.plotTree.model().setHorizontalHeaderLabels(['Parameter', 'Value'])
        self.plotTree.setItemDelegateForColumn(1, comboDelegate)
        self.plotTree.expanded.connect(
            lambda _index: self.plotTree.resizeColumnToContents(0))

        # materialsTree view
        self.matTree.setModel(self.materialsModel)
        self.matTree.setAlternatingRowColors(True)
        self.matTree.setSortingEnabled(False)
        self.matTree.setHeaderHidden(False)
        self.matTree.setSelectionBehavior(qt.QAbstractItemView.SelectItems)
        self.matTree.model().setHorizontalHeaderLabels(['Parameter', 'Value'])
        self.matTree.setItemDelegateForColumn(1, comboDelegate)
        self.matTree.expanded.connect(
            lambda _index: self.matTree.resizeColumnToContents(0))

        for tree, model in ((self.feTree, self.fesModel),
                            (self.stageTree, self.stagesModel)):
            tree.setModel(model)
            tree.setAlternatingRowColors(True)
            tree.setSortingEnabled(False)
            tree.setHeaderHidden(False)
            tree.setSelectionBehavior(qt.QAbstractItemView.SelectItems)
            model.setHorizontalHeaderLabels(['Parameter', 'Value'])
            tree.setItemDelegateForColumn(1, comboDelegate)
            tree.expanded.connect(
                lambda _index, view=tree: view.resizeColumnToContents(0))
        self.stageTree.selectionModel().selectionChanged.connect(
            self.highlightOE)

        # BLTree view
        self.tree.setModel(self.beamLineModel)
        self.tree.setAlternatingRowColors(True)
        self.tree.setSortingEnabled(False)
        self.tree.setHeaderHidden(False)

        self.tree.setDragEnabled(True)
        self.tree.setAcceptDrops(True)
        self.tree.setDropIndicatorShown(True)
        self.tree.setDragDropMode(qt.QTreeView.InternalMove)
        self.tree.setDefaultDropAction(qt.Qt.MoveAction)

        self.tree.setSelectionBehavior(qt.QAbstractItemView.SelectItems)
        headers = ['Parameter', 'Value']
        if isUnitsEnabled:
            headers.append('Unit')
        if useSlidersInTree:
            headers.append('Slider')
        self.tree.model().setHorizontalHeaderLabels(headers)

        self.curObj = None

        self.addElement(copyFrom=blProps,
                        isRoot=True)

        self.tree.setItemDelegateForColumn(1, comboDelegate)
        self.tree.expanded.connect(
            lambda _index: self.tree.resizeColumnToContents(0))
        self.tree.selectionModel().selectionChanged.connect(self.highlightOE)

        # runTree view
        self.runTree.setModel(self.runModel)
        self.runTree.setAlternatingRowColors(True)
        self.runTree.setSortingEnabled(False)
        self.runTree.setHeaderHidden(False)
        self.runTree.setAnimated(True)
        self.runTree.setSelectionBehavior(qt.QAbstractItemView.SelectItems)
        self.runTree.model().setHorizontalHeaderLabels(headers)
        self.runTree.setItemDelegateForColumn(1, comboDelegate)

        if runProps is None:
            runProps = dict(raycing.get_params('xrt.runner.run_ray_tracing'))
            runProps['plots'] = self.rootPlotItem.text()
            runProps['beamLine'] = self.rootBLItem.text()
            runProps['_object'] = 'xrt.runner.run_ray_tracing'
        else:
            runProps['beamLine'] = self.rootBLItem.text()

        for arg, argVal in runProps.items():
            if arg == '_object':
                self.addObject(self.runTree, self.rootRunItem, argVal)
            else:
                self.addParam(self.rootRunItem, arg, argVal)

        index = self.runModel.indexFromItem(self.rootRunItem)
        self.runTree.setExpanded(index, True)
        self.runTree.expanded.connect(
            lambda _index: self.runTree.resizeColumnToContents(0))

        for itab in range(self.tabs.count()):
            self.tabs.tabBar().setTabTextColor(itab, qt.Qt.black)
        self.progressBar.setValue(0)
        self.progressBar.setFormat("New beamline")

        self.blColorCounter = 0
        self.pltColorCounter = 0
        self.fileDescription = ""
#        self.descrEdit.setText("")
        self.writeCodeBox("")
        self.setWindowTitle("xrtQook")
        self.prefixtab = "\t"
        self.ntab = 1
        self.cpChLevel = 0
        self.saveFileName = ""
        self.layoutFileName = ""
        self.glowOnly = False
        self.isEmpty = True
        if getattr(self, 'beamLine', None) is None:
            self.beamLine = raycing.BeamLine()
            self.beamLine.flowSource = 'Qook'
        for stageId in reversed(self.beamLine.sort_stages()):
            if self.blViewer is None:
                self.beamLine.delete_stage_by_id(stageId)
            else:
                self.blViewer.customGlWidget.delete_object(stageId)
#        self.updateBeamlineBeams(item=None)
        self.updateBeamlineMaterials(item=None)
        self.updateBeamline(item=None)
        self.rayPath = None
        if self.blViewer is not None:
            self.blViewer.customGlWidget.clearVScreen()
            self.blViewer.customGlWidget.vScreenManualSize = False
            self.blViewer.customGlWidget.rebuild_selectable_oes()
            sceneSettings = dict(DEFAULT_GLOW_SCENE_SETTINGS)
            for field in ['aspect', 'viewPortGL']:
                sceneSettings.pop(field, None)
            self.blViewer.applySceneProperties(sceneSettings)
        self.blUpdateLatchOpen = True

    def initAllModels(self):
        self.blUpdateLatchOpen = False

        self.beamLineModel = LevelRestrictedModel()
        self.beamLineModel.itemChanged.connect(self.beamLineItemChanged)

        self.boolModel = qt.QStandardItemModel()
        self.boolModel.appendRow(qt.QStandardItem('False'))
        self.boolModel.appendRow(qt.QStandardItem('True'))

        self.materialsModel = qt.QStandardItemModel()
        self.rootMatItem = self.materialsModel.invisibleRootItem()
        self.rootMatItem.setText("Materials")
        self.materialsModel.itemChanged.connect(self.beamLineItemChanged)
        self.addProp(self.materialsModel.invisibleRootItem(), "None")

        self.fesModel = qt.QStandardItemModel()
        self.rootFEItem = self.fesModel.invisibleRootItem()
        self.rootFEItem.setText("FigureErrors")
        self.fesModel.itemChanged.connect(self.beamLineItemChanged)
        self.addProp(self.fesModel.invisibleRootItem(), "None")

        self.stagesModel = qt.QStandardItemModel()
        self.rootStageItem = self.stagesModel.invisibleRootItem()
        self.rootStageItem.setText("Stages")
        self.stagesModel.itemChanged.connect(self.beamLineItemChanged)
        self.addProp(self.rootStageItem, "None")

        self.beamModel = qt.QStandardItemModel()
        self.beamModel.appendRow([qt.QStandardItem("None"),  # name
                                  qt.QStandardItem("GlobalLocal"),  # type
                                  qt.QStandardItem("None"),  # OE uuid
                                  qt.QStandardItem('000')])  # Ordinal number
        self.rootBeamItem = self.beamModel.invisibleRootItem()
        self.rootBeamItem.setText("Beams")

        self.matGeomModel = qt.QStandardItemModel()
        for mtGeom in ['Bragg reflected', 'Bragg transmitted',
                       'Laue reflected', 'Laue transmitted',
                       'Fresnel']:
            mtGItem = qt.QStandardItem(mtGeom)
            self.matGeomModel.appendRow(mtGItem)

        self.distEModelG = qt.QStandardItemModel()
        for distEMod in ['None', 'normal', 'flat', 'lines']:
            dEItem = qt.QStandardItem(distEMod)
            self.distEModelG.appendRow(dEItem)

        self.distEModelS = qt.QStandardItemModel()
        for distEMod in ['eV', 'BW']:
            dEItem = qt.QStandardItem(distEMod)
            self.distEModelS.appendRow(dEItem)

        self.rayModel = qt.QStandardItemModel()
        for iray, ray in enumerate(['Good', 'Out', 'Over', 'Alive']):
            rayItem, rItemStr = self.addParam(self.rayModel, ray, iray+1)
            rayItem.setCheckable(True)
            rayItem.setCheckState(qt.Qt.Checked)

        self.plotModel = qt.QStandardItemModel()
        self.addValue(self.plotModel.invisibleRootItem(), "plots")
        # self.plotModel.appendRow(qt.QStandardItem("plots"))
        self.rootPlotItem = self.plotModel.item(0, 0)
#        self.plotModel.itemChanged.connect(self.colorizeChangedParam)
        self.plotModel.itemChanged.connect(self.plotItemChanged)
        self.plotModel.invisibleRootItem().setText("plots")
        self.runModel = qt.QStandardItemModel()
        self.addProp(self.runModel.invisibleRootItem(), "run_ray_tracing()")
        self.runModel.itemChanged.connect(self.colorizeChangedParam)
        self.rootRunItem = self.runModel.item(0, 0)

        self.comboModelDict = {'filamentBeam': self.boolModel,
                               'uniformRayDensity': self.boolModel,
                               'beam': self.beamModel,
                               'geom': self.matGeomModel}

        self.fluxLabelList = list(raycing.allBeamFields)
        self.fluxDataList = ['auto'] + list(self.fluxLabelList)
        self.lengthUnitList = list(raycing.allUnitsLenStr.values())
        self.angleUnitList = list(raycing.allUnitsAngStr.values())
        self.energyUnitList = list(raycing.allUnitsEnergyStr.values())

        self.openClDevList = list(ALL_CL_DEVICES.keys())

        self.blUpdateLatchOpen = True

    def newBL(self):
        if not self.isEmpty:
            msgBox = qt.QMessageBox()
            if msgBox.warning(self,
                              'Warning',
                              'Current layout will be purged. Continue?',
                              buttons=qt.QMessageBox.Yes |
                              qt.QMessageBox.No,
                              defaultButton=qt.QMessageBox.No)\
                    == qt.QMessageBox.Yes:
                for row in reversed(range(self.rootBLItem.rowCount())):
                    oeItem = self.rootBLItem.child(row, 0)
                    self.deleteElement(self.tree, oeItem)
                self.initAllModels()
                self.initAllTrees()
                self.tabs.setCurrentWidget(self.tree)

    def writeCodeBox(self, text):
        # self.codeEdit.setText(text)
        self.codeEdit.setPlainText(text)

    def setIBold(self, item):
        eFont = item.font()
        eFont.setBold(True)
        item.setFont(eFont)

    def setIFontColor(self, item, color):
        eBrush = item.foreground()
        eBrush.setColor(color)
        item.setForeground(eBrush)

    def setIItalic(self, item):
        eFont = item.font()
        eFont.setItalic(True)
        item.setFont(eFont)

    def capitalize(self, view, item):
        self.setIBold(item)
        view.setCurrentIndex(item.index())
        # view.expand(item.index())
        view.setColumnWidth(0, int(view.width()/3))

    def getObjStr(self, selItem, level):
        objRoot = None
        obj = None
        model = selItem.model()
        if selItem.column() > 0:
            ind = selItem.index().siblingAtColumn(0)
            testItem = model.itemFromIndex(ind)
            if testItem is not None:
                selItem = testItem
        if model == self.beamLineModel:
            if selItem.hasChildren():
                if level < 3 and selItem.text() != 'properties':
                    objRoot = selItem
                else:
                    objRoot = selItem.parent()
            else:
                try:
                    objRoot = selItem.parent().parent()
                except AttributeError:
                    pass
        elif model in [self.materialsModel, self.fesModel, self.stagesModel]:
            if level > 0:
                objRoot = selItem.parent() if selItem.hasChildren() else\
                    selItem.parent().parent()
            elif selItem.text() != "None":
                objRoot = selItem
        elif model == self.plotModel:
            if level > 0:
                objRoot = selItem if selItem.hasChildren() else\
                    selItem.parent()
        elif model == self.runModel:
            objRoot = selItem if selItem.hasChildren() else selItem.parent()

        if objRoot is not None:
            for i in range(objRoot.rowCount()):
                if objRoot.child(i, 0).text() == '_object':
                    obj = str(objRoot.child(i, 1).text())
                    break
        return obj

    def showDoc(self, selIndex):
        level = 0
        index = selIndex
        while index.parent().isValid():
            index = index.parent()
            level += 1
        selItem = selIndex.model().itemFromIndex(selIndex)
        obj = self.getObjStr(selItem, level)
        if obj not in [self.curObj, None]:
            self.showObjHelp(obj)

    def showObjHelp(self, obj):
        self.curObj = obj
        argSpecStr = '('
        try:
            objParams = list(self.getParams(obj))
        except (OSError, IOError, TypeError, UnicodeError,
                AttributeError, NameError) as e:
            if _DEBUG_:
                print("Cannot inspect parameters for {0}: {1}".format(
                    obj, e))
            objParams = []
        for arg, argVal in objParams:
            showVal = self.quotize(argVal, arg)
            try:
                showVal = showVal.strip('r') if showVal.startswith('r"') else\
                    showVal
                showVal = showVal.strip('"') if\
                    (arg == 'bl' and showVal is not None) else showVal
            except:  # analysis:ignore
                if _DEBUG_:
                    raise
                else:
                    pass
            argSpecStr += '{0}={1}, '.format(arg, showVal)
        argSpecStr = argSpecStr.rstrip(', ') + ')'
        objP = self.getVal(obj)
        try:
            nameStr = objP.__name__
        except AttributeError:
            return
        noteStr = obj
        headerDoc = objP.__doc__

        if not inspect.isclass(obj) and headerDoc is not None:
            headerDocRip = re.findall(r'.+?(?= {4}\*)',
                                      headerDoc,
                                      re.S | re.U)
            if len(headerDocRip) > 0:
                headerDoc = headerDocRip[0].strip()

        argDocStr = u'{0}\n\n'.format(inspect.cleandoc(headerDoc)) if\
            objP.__doc__ is not None else "\n\n"
        try:
            dNames, dVals = self.getArgDescr(obj)
        except (OSError, IOError, TypeError, UnicodeError) as e:
            if _DEBUG_:
                print("Cannot inspect documentation for {0}: {1}".format(
                    obj, e))
            dNames, dVals = [], []
        if len(dNames) > 0:
            argDocStr += u'.. raw:: html\n\n   <div class="title"> '\
                u'<h3> Properties: </h3> </div>\n\n'
        for dName, dVal in zip(dNames, dVals):
            argDocStr += u'*{0}*: {1}\n\n'.format(dName, dVal)
        retValStr = '' if objP.__doc__ is None else \
            re.findall(r"Returned values:.*", objP.__doc__)
        if len(retValStr) > 0:
            argDocStr += u'.. raw:: html\n\n   <div class="title"> '\
                u'<h3> Returns: </h3> </div>\n'
            retVals = retValStr[-1].replace("Returned values: ", '').split(',')
            argDocStr += ', '.join("*{0}*".format(v.strip()) for v in retVals)

        argDocStr = argDocStr.replace('imagezoom::', 'image::')

        if ext.isSphinx:
            self.webHelp.history().clear()
            self.webHelp.page().history().clear()
            self.renderLiveDoc(argDocStr, nameStr, argSpecStr, noteStr,
                               img_path='../_images')
        else:
            argDocStr = u'{0}\nDefiniiton: {1}\n\nType: {2}\n\n\n'.format(
                nameStr.upper(), argSpecStr, noteStr) + argDocStr
            self.webHelp.setText(textwrap.dedent(argDocStr))
            self.webHelp.setReadOnly(True)

    def renderLiveDoc(self, doc, docName, docArgspec, docNote, img_path=""):
        # Ordinary images do not support imagezoom popup positioning.
        doc = re.sub(r'(?m)^[ \t]*:loc:[^\r\n]*(?:\r?\n|$)', '', doc)
        renderArgs = (doc, docName, docArgspec, docNote, img_path)
        if self.sphinxThread.isRunning():
            self._pendingSphinxRender = renderArgs
            return
        self._pendingSphinxRender = None
        self.sphinxWorker.prepare(*renderArgs)
        self.sphinxThread.start()

    def _on_sphinx_thread_html_ready(self):
        """Set our sphinx documentation based on thread result"""
        if self.sphinxWorker.renderError is not None:
            self.webHelp.setHtml(
                "<h3>Documentation could not be rendered</h3>"
                "<p>{0}</p><pre style='white-space: pre-wrap;'>{1}</pre>".format(
                    escape(self.sphinxWorker.renderError),
                    escape(self.sphinxWorker.doc or "")))
            return
        url = "http://{0}:{1}/{2}.html".format(
            self._webserver.host, self._webserver.port, ext.xrtQookPageName)
        self.webHelp.load(qt.QUrl(url))

    def _on_sphinx_thread_finished(self):
        if self._pendingSphinxRender is None:
            return
        renderArgs = self._pendingSphinxRender
        self._pendingSphinxRender = None
        self.sphinxWorker.prepare(*renderArgs)
        self.sphinxThread.start()

    def updateDescription(self):
        self.typingTimer.start(500)

    def updateDescriptionDelayed(self):
        self.fileDescription = self.descrEdit.toPlainText()
        img_path = "" if self.layoutFileName == "" else\
            os.path.join(
                os.path.dirname(os.path.abspath(str(self.layoutFileName))),
                "_images")
        self.showTutorial(self.fileDescription, "Description", img_path)
        self.descrEdit.setFocus()

    def showWelcomeScreen(self):
        # https://stackoverflow.com/a/69325836/2696065
        def isWin11():
            return True if sys.getwindowsversion().build > 22000 else False

        Qt_version = qt.QT_VERSION_STR
        PyQt_version = qt.PYQT_VERSION_STR
        locos = pythonplatform.platform(terse=True)
        if 'Linux' in locos:
            try:
                locos = " ".join(pythonplatform.linux_distribution())
            except AttributeError:  # no platform.linux_distribution in py3.8
                try:
                    import distro
                    locos = " ".join(distro.linux_distribution())
                except ImportError:
                    print("do 'pip install distro' for a better view of Linux"
                          " distro string")
        elif 'Windows' in locos:
            if isWin11():
                locos = 'Windows 11'
        if gl.isOpenGL:
            strOpenGL = '{0} {1}'.format(gl.__name__, gl.__version__)
#            if not bool(gl.glutBitmapCharacter):
#                strOpenGL += ' ' + redStr.format('but GLUT is not found')
        else:
            strOpenGL = 'OpenGL '+redStr.format('not found')
        if isOpenCL:
            vercl = cl.VERSION
            if isinstance(vercl, (list, tuple)):
                vercl = '.'.join(map(str, vercl))
        else:
            vercl = isOpenStatus
        strOpenCL = r'pyopencl {}'.format(vercl)
        strMpl = 'matplotlib {0}'.format(mpl.__version__)
        if ext.isSphinx:
            strSphinx = 'Sphinx {0}'.format(ext.sphinx.__version__)
        else:
            strSphinx = 'Sphinx '+redStr.format('not found')
        strXrt = 'xrt {0} in {1}'.format(
            xrtversion, path_to_xrt).replace('\\', '\\\\')
        if type(self.xrt_pypi_version) is tuple:
            pypi_ver, cur_ver = self.xrt_pypi_version
            if cur_ver < pypi_ver:
                strXrt += ', **version {0} is available from** PyPI_'\
                    .format(pypi_ver)
            elif cur_ver == pypi_ver:
                strXrt += ', this is the latest version on PyPI_'
            elif cur_ver > pypi_ver:
                strXrt += ', this version is ahead of version {0} on PyPI_'\
                    .format(pypi_ver)

        txt = u"""
.. image:: _images/qookSplash3.gif
   :scale: 75 %
   :target: http://xrt.rtfd.io

.. _PyPI: https://pypi.org/project/xrt

| xrtQook is a qt-based GUI for beamline layout manipulation and automated code generation.
| See a brief `startup tutorial <{0}>`_, `the documentation <http://xrt.rtfd.io>`_ and check the latest updates on `GitHub <https://github.com/kklmn/xrt>`_.

:Created by:
    Roman Chernikov (`NSLS-II <https://www.bnl.gov/nsls2/>`_)\n
    Konstantin Klementiev (`MAX IV Laboratory <https://www.maxiv.lu.se/>`_)
:License:
    MIT License, March 2016
:Your system:
    {1}, Python {2}\n
    Qt {3}, {4} {5}\n
    {6}\n
    {7}\n
    {8}\n
    {9}\n
    {10} """.format(
            'tutorial',
            locos, pythonplatform.python_version(), Qt_version, qt.QtName,
            PyQt_version, strOpenGL, strOpenCL, strMpl, strSphinx, strXrt)
        self.showTutorial(txt, "xrtQook", img_path='../_images')
        self.docks[0].raise_()

    def showDescrByTab(self, tab):
        if self.tabs.widget(tab) is self.descrEdit:
            self.updateDescriptionDelayed()

    def showTutorial(self, argDocStr, name, img_path=''):
        if argDocStr is None:
            return
        if not ext.isSphinx:
            return
        argDocStr = argDocStr.replace('imagezoom::', 'image::')
        self.webHelp.history().clear()
        self.webHelp.page().history().clear()
        self.renderLiveDoc(argDocStr, name, "", "", img_path)
        self.curObj = None

    def linkClicked(self, url):
        strURL = str(url.toString())
        if strURL.endswith('png'):
            return
        if strURL.endswith('tutorial.html') or strURL.endswith('tutorial'):
            self.showTutorial(tutorial.__doc__[60:],
                              "Using xrtQook for script generation",
                              img_path='../_images')
        elif (strURL.startswith('http') or strURL.startswith('ftp')) and \
                ext.xrtQookPageName not in strURL:
            if self.lastBrowserLink == strURL:
                return
            webbrowser.open(strURL)
            self.lastBrowserLink = strURL

    def showOCLinfo(self):
        argDocStr = u""
        for iplatform, platform in enumerate(cl_platforms):
            argDocStr += 'Platform {0}: {1}\n'.format(iplatform, platform.name)
            argDocStr += '-' * 25 + '\n\n'
            argDocStr += ':Vendor:  {0}\n'.format(platform.vendor)
            argDocStr += ':Version:  {0}\n'.format(platform.version)
#            argDocStr += ':Extensions:  {0}\n'.format(platform.extensions)
            for idevice, device in enumerate(platform.get_devices()):
                maxFNLen = 0
                maxFVLen = 0
                argDocStr += '{0}**Device {1}**: {2}\n\n'.format(
                    '', idevice, device.name)
                fNames = ['*Type*',
                          '*Max Clock Speed*',
                          '*Compute Units*',
                          '*Local Memory*',
                          '*Constant Memory*',
                          '*Global Memory*',
                          '*FP64 Support*']
                isFP64 = bool(int(device.double_fp_config/63))
                strFP64 = str(isFP64)
                if not isFP64:
                    strFP64 = redStr.format(strFP64)
                fVals = [cl.device_type.to_string(device.type, "%d"),
                         str(device.max_clock_frequency) + ' MHz',
                         str(device.max_compute_units),
                         str(int(device.local_mem_size/1024)) + ' kB',
                         str(int(
                             device.max_constant_buffer_size/1024)) + ' kB',
                         '{0:.2f}'.format(
                             device.global_mem_size/1073741824.) + ' GB',
                         strFP64]
                for fieldName, fieldVal in zip(fNames, fVals):
                    if len(fieldName) > maxFNLen:
                        maxFNLen = len(fieldName)
                    if len(fieldVal) > maxFVLen:
                        maxFVLen = len(fieldVal)
                spacerH = '{0}+{1}+{2}+\n'.format(
                    myTab, (maxFNLen + 2) * '-', (maxFVLen + 4) * '-')
                argDocStr += spacerH
                for fName, fVal in zip(fNames, fVals):
                    argDocStr += '{0}| {1} |  {2}  |\n'.format(
                        myTab,
                        fName + (maxFNLen - len(fName)) * ' ',
                        fVal + (maxFVLen - len(fVal)) * ' ')
                    argDocStr += spacerH
        argDocStr += '\n'
        argDocStr = argDocStr.replace('imagezoom::', 'image::')
        if ext.isSphinx:
            self.webHelp.history().clear()
            self.webHelp.page().history().clear()
            self.renderLiveDoc(
                argDocStr, "OpenCL Platforms and Devices", "", "")
        else:
            argDocStr = "OpenCL Platforms and Devices\n\n" + argDocStr
            self.webHelp.setText(textwrap.dedent(argDocStr))
            self.webHelp.setReadOnly(True)
        self.docks[0].raise_()

    def addObject(self, view, parent, obj):
        child0 = qt.QStandardItem('_object')
        child1 = qt.QStandardItem(str(obj))
        child0.setFlags(self.objectFlag)
        child1.setFlags(self.objectFlag)
        child0.setDropEnabled(False)
        child0.setDragEnabled(False)
        child1.setDropEnabled(False)
        child1.setDragEnabled(False)
        parent.appendRow([child0, child1])
        view.setRowHidden(child0.index().row(), parent.index(), True)
        return child0, child1

    def addParam(self, parent, paramName, value, source=None, unit=None,
                 editorHint=None, obj=None):
        """Add a pair of Parameter-Value Items"""
        child0 = qt.QStandardItem(str(paramName))
        child0.setFlags(self.paramFlag)
        if obj is None and isinstance(parent, qt.QStandardItem):
            if str(parent.text()) in ('properties', 'parameters') and\
                    parent.parent() is not None:
                obj = self.getVal(self.getClassName(parent.parent()))
            elif parent.model() is self.runModel:
                obj = xrtrun.run_ray_tracing
        child1 = qt.QStandardItem()
        qt.set_param_tooltip(
            child0, child1, paramName, _getArgumentUnit(paramName, obj),
            obj=obj)
        if editorHint is not None:
            child0.setData(editorHint, qt.EDITOR_HINT_ROLE)
            child1.setData(editorHint, qt.EDITOR_HINT_ROLE)
        if str(paramName) == 'name':
            ch1flag = self.paramFlag
        elif isinstance(parent, qt.QStandardItem) and\
                str(parent.text()) == 'output':
            ch1flag = self.paramFlag
        else:
            ch1flag = self.valueFlag

        child1.setFlags(ch1flag)

        if unit is not None:
            child1u = qt.QStandardItem(str(unit))
            child1u.setFlags(self.valueFlag)
        child0.setDropEnabled(False)
        child0.setDragEnabled(False)
        self.setParamItemValue(child1, paramName, value)
        row = [child0, child1]
        if unit is not None:
            row.append(child1u)
        if useSlidersInTree:
            child2 = qt.QStandardItem()
            row.append(child2)

        if not isinstance(source, qt.QStandardItem):
            parent.appendRow(row)
        else:
            parent.insertRow(source.row() + 1, row)

        if useSlidersInTree:  # to be replaced with delegates
            if paramName in withSlidersInTree:
                ind = child0.index().sibling(child0.index().row(), 2)
                slider = qt.QSlider(qt.Qt.Horizontal)
                slider.setRange(-10, 10)
                slider.setValue(0)
                slider.valueChanged.connect(
                    partial(self.updateSlider, child1, paramName))
                self.tree.setIndexWidget(ind, slider)

        return child0, child1

    def formatParamDisplay(self, paramName, value):
        if value is None:
            return 'None'
        if isinstance(value, str):
            parsed = raycing.parametrize(value)
            if isinstance(parsed, (float, np.floating)):
                return DISPLAY_NUMBER_FORMAT.format(float(parsed))
            if isinstance(parsed, (list, tuple)):
                return self.formatParamDisplay(paramName, parsed)
            return value
        if isinstance(value, (float, np.floating)):
            return DISPLAY_NUMBER_FORMAT.format(float(value))
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            left, right = ('[', ']') if isinstance(value, list) else ('(', ')')
            items = ', '.join(
                self.formatParamDisplay(paramName, item) for item in value)
            if isinstance(value, tuple) and len(value) == 1:
                items += ','
            return left + items + right
        return str(value)

    def setParamItemValue(self, item, paramName, value):
        if paramName == 'beam' and isinstance(value, list):
            names = raycing.beam_input_ids(value)
            value = repr(list(names)) if len(names) > 1 else (
                names[0] if names else 'None')
        editorHint = item.data(qt.EDITOR_HINT_ROLE)
        rawValue = raycing.serialize_editor_value(
            value, editorHint, getattr(self, 'beamLine', None))
        item.setData(rawValue, qt.RAW_VALUE_ROLE)
        if paramName in ('saveName', 'persistentName') or (
                isinstance(editorHint, dict) and
                editorHint.get('editor') == 'dict'):
            displayValue = rawValue
        else:
            displayValue = self.formatParamDisplay(paramName, value)
        item.setText(displayValue)

    def setCalculatedParamItemValue(self, item, paramName, obj):
        calculated = getattr(obj, f'_{paramName}Val', None)
        if calculated is None:
            calculated = getattr(obj, paramName)
        rawValue = getattr(obj, f'_{paramName}', None)
        if hasattr(obj, f'_{paramName}Init'):
            sourceValue = getattr(obj, f'_{paramName}Init')
        elif paramName in raycing.calculatedArgSet and\
                isinstance(rawValue, (list, tuple)):
            sourceValue = rawValue
        else:
            sourceValue = getattr(obj, paramName)
        self.setParamItemValue(item, paramName, sourceValue)
        if isinstance(sourceValue, (list, tuple)):
            item.setText(str(sourceValue))

        nameItem = item.parent().child(item.row(), 0)
        qt.set_param_tooltip(
            nameItem, item, paramName, _getArgumentUnit(paramName, obj),
            calculated=calculated)

    def getParamItemValue(self, item):
        rawValue = item.data(qt.RAW_VALUE_ROLE)
        textValue = str(item.text())
        if rawValue is not None:
            parent = item.parent()
            nameItem = parent.child(item.row(), 0) if parent is not None\
                else item.model().item(item.row(), 0)
            paramName = str(nameItem.text())
            if str(rawValue) == textValue or\
                    self.formatParamDisplay(paramName, rawValue) == textValue:
                return str(rawValue)
        return textValue

    def addProp(self, parent, propName):
        """Add non-editable Item"""
        child0 = qt.QStandardItem(str(propName))
        child0.setFlags(self.paramFlag)
        child1 = qt.QStandardItem()
        child1.setFlags(self.paramFlag)
        child0.setDropEnabled(False)
        child0.setDragEnabled(False)
        parent.appendRow([child0, child1])
        return child0

    def addValue(self, parent, value, source=None):
        """Add editable Item"""
        child0 = qt.QStandardItem(str(value))
        child0.setFlags(self.valueFlag)
        child1 = qt.QStandardItem()
        child1.setFlags(self.paramFlag)
        child0.setDropEnabled(False)
        child0.setDragEnabled(False)
        if source is None:
            parent.appendRow([child0, child1])
        else:
            parent.insertRow(source.row() + 1, [child0, child1])
        return child0

# useSlidersInTree
    def updateSlider(self, editItem, paramName, position):
        s = editItem.model().data(editItem.index(), qt.Qt.DisplayRole)
        withBrackets = False
        if paramName.lower() == 'bragg' and s[0] == '[' and s[-1] == ']':
            withBrackets = True
            s = s[1:-1]
        for pos in [s.rfind(" *"), s.rfind(" /")]:
            if pos > 0:
                s = s[:pos]
        if position:
            factor = 1. + abs(position)/10.*slidersInTreeScale[paramName]
            s += ' {0} {1:.8g}'.format("*" if position > 0 else "/", factor)
        if withBrackets:
            s = '[' + s + ']'
        editItem.model().setData(editItem.index(), s, qt.Qt.EditRole)
        editItem.model().dataChanged.emit(editItem.index(), editItem.index())

    def objToInstance(self, obj):  # Should we rather use class name?
        instanceStr = ''
        if obj is not None:
            instanceStr = 'Instance of {0}'.format(obj.split('.')[-1])
        return instanceStr

    def classNameToStr(self, name):
        className = str(name)
        if len(className) > 2:
            return '{0}{1}'.format(className[:2].lower(), className[2:])
        else:
            return className.lower()

    def getParams(self, obj):
        uArgs = OrderedDict()
        args = []
        argVals = []

        objRef = eval(str(obj))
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
                        if namef == "__init__" and argSpec[3] is not None:
                            for arg, argVal in zip(argSpec[0][1:],
                                                   argSpec[3]):
                                if arg == 'bl':
                                    argVal = self.rootBLItem.text()
                                editorHint = raycing.get_argument_editor_hint(
                                    objRef, arg)
                                if argVal is None and isinstance(
                                        editorHint, dict) and\
                                        'default' in editorHint:
                                    argVal = editorHint['default']
                                if arg not in uArgs and arg not in hpList:
                                    uArgs[arg] = argVal
#                                    args.append(arg)
#                                    argVals.append(argVal)
                        if namef == "__init__" or namef.endswith("pop_kwargs"):
                            try:
                                objSource = inspect.getsource(objf)
                            except (OSError, IOError, TypeError,
                                    UnicodeError) as e:
                                if _DEBUG_:
                                    print(
                                        "Cannot read source for {0}: {1}".
                                        format(objf, e))
                                objSource = ''
                            kwa = re.findall(r"(?<=kwargs\.pop).*?\)",
                                             objSource, re.S)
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
                                    if arg not in uArgs and arg not in hpList:
                                        uArgs[arg] = argVal
#                                        args.append(arg)
#                                        argVals.append(argVal)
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
            argList = getargspec(inspect.unwrap(objRef))
            if argList[3] is not None:
                if objRef.__name__ == 'run_ray_tracing':
                    uArgs = OrderedDict(zip(argList[0], argList[3]))
                else:
                    isMethod = True
                    uArgs = OrderedDict(zip(argList[0][1:], argList[3]))
                uArgs = OrderedDict(
                    (name, value) for name, value in uArgs.items()
                    if name not in hpList)
        try:
            moduleObj = eval(objRef.__module__)
        except NameError:
            import importlib
            moduleObj = importlib.import_module(objRef.__module__)
        if hasattr(moduleObj, 'allArguments') and not isMethod:
            for argName in moduleObj.allArguments:
                if str(argName) in uArgs.keys():
                    args.append(argName)
                    argVals.append(uArgs[argName])
        else:
            args = list(uArgs.keys())
            argVals = list(uArgs.values())
        return zip(args, argVals)

    def beamLineItemChanged(self, item):
        if item.model() is self.stagesModel:
            if not self.blUpdateLatchOpen or not item.isEditable():
                return
            parent = item.parent()
            if parent is None and item.column() == 0:
                arg = 'name'
                value = self.validObjectName(
                    item.text(), 'global', current=item, default='stage')
                stageItem = item
            elif (parent is not None and parent.text() == 'properties' and
                  item.column() == 1):
                arg = parent.child(item.row(), 0).text()
                value = self.getParamItemValue(item)
                stageItem = parent.parent()
            else:
                return
            self.updateBeamlineStages(
                stageItem.data(qt.Qt.UserRole), {arg: value})
            return
        self.colorizeChangedParam(item)
        if self.blUpdateLatchOpen:
            if item.model() is self.beamLineModel:
                self.updateBeamline(item)
            elif item.model() is self.materialsModel:
                self.updateBeamlineMaterials(item)
            elif item.model() is self.fesModel:
                self.updateBeamlineFEs(item)

    def validObjectName(self, proposed, scope, current=None,
                        default='element'):
        used = set(self.xrtModules) | {
            'np', 'sys', 'xrt', 'bl', 'properties', '_object'}
        if scope == 'global':
            beamLineRoot = self.beamLineModel.item(0, 0)
            roots = (self.materialsModel.invisibleRootItem(),
                     self.fesModel.invisibleRootItem(),
                     self.rootStageItem)
            if beamLineRoot is not None and beamLineRoot is not current:
                used.add(str(beamLineRoot.text()))
        elif scope == 'oe':
            roots = (self.beamLineModel.item(0, 0),)
        elif scope == 'plot':
            plotRoot = self.plotModel.item(0, 0)
            roots = (plotRoot,)
            if plotRoot is not None and plotRoot is not current:
                used.add(str(plotRoot.text()))
        else:
            raise ValueError('Unknown object name scope: {}'.format(scope))

        for root in roots:
            if root is None:
                continue
            for row in range(root.rowCount()):
                child = root.child(row, 0)
                if (child is not None and child is not current and
                        str(child.text()) not in ('properties', '_object')):
                    used.add(str(child.text()))
        return raycing.to_valid_var_name(
            str(proposed or default), default=default, used_names=used)

    def setPlotItemName(self, plotItem, name):
        signalsBlocked = self.plotModel.blockSignals(True)
        try:
            plotItem.setText(name)
            for row in range(plotItem.rowCount()):
                if str(plotItem.child(row, 0).text()) == 'name':
                    self.setParamItemValue(
                        plotItem.child(row, 1), 'name', name)
                    nameRow = row
                    break
            else:
                nameItem, _ = self.addParam(plotItem, 'name', name)
                nameRow = nameItem.row()
        finally:
            self.plotModel.blockSignals(signalsBlocked)
        self.plotTree.setRowHidden(nameRow, plotItem.index(), True)

    def plotItemChanged(self, item):
        parent = item.parent()
        if item is self.rootPlotItem:
            self.colorizeChangedParam(item)
        elif parent is self.rootPlotItem and item.column() == 0:
            if item.rowCount() == 0:
                return
            name = self.validObjectName(
                item.text(), 'plot', current=item, default='plot')
            self.setPlotItemName(item, name)
            self.plotParamUpdate.emit(
                (str(item.data(qt.Qt.UserRole)), 'XYCPlot', 'name', name))
            return
        elif item.column() == 0:
            return
        elif str(parent.text()) == 'plots' and\
                str(item.text()).startswith('Preview'):
            return
        elif item.column() == 1 and item.isEnabled():
            paramValue = raycing.parametrize(item.text())
            objChng = str(parent.text())
            if objChng.endswith('axis'):
                plotParent = parent.parent()
                plotId = str(plotParent.data(qt.Qt.UserRole))
            else:
                plotId = str(parent.data(qt.Qt.UserRole))
            row = item.row()
            paramName = str(parent.child(row, 0).text())
            plotParamTuple = plotId, objChng, paramName, paramValue
            self.plotParamUpdate.emit(plotParamTuple)

    def colorizeChangedParam(self, item):
        parent = item.parent()
        if parent is not None and\
                item.column() == 1 and\
                item.isEnabled():
            item.model().blockSignals(True)
            itemRow = item.row()
            obj = None
            for i in range(parent.rowCount()):
                if str(parent.child(i, 0).text()) == '_object':
                    obj = str(parent.child(i, 1).text())
                    break
            if obj is None:
                grandparent = parent.parent()
                if grandparent is not None:
                    for i in range(grandparent.rowCount()):
                        if str(grandparent.child(i, 0).text()) == '_object':
                            obj = str(grandparent.child(i, 1).text())
                            break
            if obj is not None and str(parent.text()) != 'output':
                if str(parent.child(itemRow, 0).text()) == 'beam':
                    color = None
                    if str(item.text()) == 'None':
                        color = qt.Qt.red
#                        counter = 1
                    elif parent.child(itemRow, 0).foreground().color() ==\
                            qt.Qt.red:
                        color = qt.Qt.black
#                        counter = -1
#                    else:
#                        counter = 0
#                    if item.model() == self.beamLineModel:
#                        self.blColorCounter += counter
#                    else:
#                        self.pltColorCounter += counter
#                    self.colorizeTabText(item)
                    if color is not None:
                        self.setIFontColor(parent.child(itemRow, 0), color)
                        if parent.parent() != self.rootPlotItem:
                            self.setIFontColor(parent.parent(), color)
                if parent.child(itemRow, 0).foreground().color() != qt.Qt.red:
                    for defArg, defArgVal in self.getParams(obj):
                        if str(defArg) == str(parent.child(itemRow, 0).text()):
                            if str(defArgVal) != str(item.text()):
                                color = qt.Qt.blue
                            else:
                                color = qt.Qt.black
                            self.setIFontColor(parent.child(itemRow, 0), color)
                            break
            item.model().blockSignals(False)
        elif item.column() == 0 and item.isEnabled():  # TODO: extract rename/back-reference update
            if item is self.rootPlotItem:
                pyname = self.validObjectName(
                    item.text(), 'plot', current=item, default='plots')
                item.model().blockSignals(True)
                item.setText(pyname)
                item.model().blockSignals(False)
                for j in range(self.rootRunItem.rowCount()):
                    if str(self.rootRunItem.child(j, 0).text()) == 'plots':
                        self.rootRunItem.child(j, 1).setText(pyname)
                        break
                return
            for i in range(item.rowCount()):
                child0 = item.child(i, 0)
                if str(child0.text()) == 'properties':
                    scope = ('global' if item is self.rootBLItem or
                             item.model() in (self.materialsModel,
                                              self.fesModel) else 'oe')
                    pyname = self.validObjectName(
                        item.text(), scope, current=item)
                    oldname = None
                    for j in range(child0.rowCount()):
                        if str(child0.child(j, 0).text()) == 'name':
                            oldname = str(child0.child(j, 1).text())
                            break
                    item.model().blockSignals(True)
                    item.setText(pyname)
                    buuid = str(item.data(qt.Qt.UserRole))
                    item.model().blockSignals(False)

                    if item is self.rootBLItem:
                        oldname = oldname or self.beamLine.name
                        self.beamLine.name = pyname
                        glWidget = getattr(getattr(self, 'blViewer', None),
                                           'customGlWidget', None)
                        if glWidget is not None and\
                                getattr(glWidget, 'beamline', None) is not None:
                            glWidget.beamline.name = pyname
                        self.iterateRename(self.rootBLItem, oldname, pyname,
                                           ['bl'])
                        self.iterateRename(self.rootRunItem, oldname, pyname,
                                           ['beamLine'])
                    elif item.model() is self.materialsModel:
                        mat = self.beamLine.materialsDict.get(buuid)
                        oldname = mat.name
#                        print(pyname, oldname)
                        self.iterateRename(
                                self.rootMatItem, oldname, pyname,
                                ['tlay', 'blay', 'coat', 'substrate',
                                 'materialsIndex'])
                        self.iterateRename(self.rootBLItem, oldname, pyname,
                                           ['material'])
                        self.iterateRename(self.rootStageItem, oldname, pyname,
                                           ['crystal'])
                    elif item.model() is self.fesModel:
                        fe = self.beamLine.fesDict.get(buuid)
                        oldname = fe.name
#                        print(pyname, oldname)
                        self.iterateRename(
                                self.rootFEItem, oldname, pyname,
                                ['baseFE'])
                        self.iterateRename(self.rootBLItem, oldname, pyname,
                                           ['figureError'])
                    else:
                        for j in range(self.beamModel.rowCount()):
                            beams = self.beamModel.findItems(buuid, column=2)
                            for bItem in beams:
                                row = bItem.row()
                                btype = self.beamModel.item(row, 1).text()
                                bname = "{}_{}".format(
                                        pyname, btype[4:].lower())
                                oldname = self.beamModel.item(row, 0).text()
                                self.beamModel.item(row, 0).setText(bname)
                                self.iterateRename(self.rootBLItem, oldname,
                                                   bname, ['beam'])
                                self.iterateRename(self.rootPlotItem, oldname,
                                                   bname, ['beam'])

                    nameValueItem = None
                    for j in range(child0.rowCount()):
                        if str(child0.child(j, 0).text()) == 'name':
                            nameValueItem = child0.child(j, 1)
                            signalsBlocked = item.model().signalsBlocked()
                            item.model().blockSignals(True)
                            try:
                                self.setParamItemValue(
                                    nameValueItem, 'name', pyname)
                            finally:
                                item.model().blockSignals(signalsBlocked)
                            break

                    if (nameValueItem is not None and
                            item is not self.rootBLItem and
                            self.blUpdateLatchOpen):
                        if item.model() is self.beamLineModel:
                            self.updateBeamline(nameValueItem)
                        elif item.model() is self.materialsModel:
                            self.updateBeamlineMaterials(nameValueItem)
                        elif item.model() is self.fesModel:
                            self.updateBeamlineFEs(nameValueItem)

                    break

#    def colorizeTabText(self, item):
#        if item.model() == self.beamLineModel:
#            color = qt.Qt.red if self.blColorCounter > 0 else\
#                qt.Qt.black
#            self.tabs.tabBar().setTabTextColor(0, color)
#        elif item.model() == self.plotModel:
#            color = qt.Qt.red if self.pltColorCounter > 0 else\
#                qt.Qt.black
#            self.tabs.tabBar().setTabTextColor(2, color)

    def iterateRename(self, rootItem, old_name, new_name, mask):
        model = rootItem.model()
        signalsBlocked = model.signalsBlocked()
        model.blockSignals(True)

        def replace_value(value):
            if isinstance(value, dict):
                newDict = OrderedDict()
                changed = False
                for key, itemValue in value.items():
                    newValue, itemChanged = replace_value(itemValue)
                    newDict[key] = newValue
                    changed = changed or itemChanged
                return dict(newDict), changed
            if isinstance(value, list):
                newList = []
                changed = False
                for itemValue in value:
                    newValue, itemChanged = replace_value(itemValue)
                    newList.append(newValue)
                    changed = changed or itemChanged
                return newList, changed
            if isinstance(value, tuple):
                newList, changed = replace_value(list(value))
                return tuple(newList), changed
            if str(value) == old_name:
                return new_name, True
            return value, False

        def recurse(item):
            for row in range(item.rowCount()):
                argName = item.child(row, 0)
                argValue = item.child(row, 1)
                argNameText = str(argName.text())
                if argValue is not None and\
                        any([str(m).lower() in argNameText.lower()
                             for m in mask]):
                    rawValue = self.getParamItemValue(argValue)
                    if rawValue == old_name:
                        self.setParamItemValue(argValue, argNameText,
                                               new_name)
                    else:
                        try:
                            parsedValue = raycing.parametrize(rawValue)
                        except Exception:
                            parsedValue = rawValue
                        newValue, changed = replace_value(parsedValue)
                        if changed:
                            self.setParamItemValue(argValue, argNameText,
                                                   newValue)
                recurse(item.child(row, 0))
        try:
            recurse(rootItem)
        finally:
            model.blockSignals(signalsBlocked)

    def getArgDescr(self, obj):
        argDesc = ext.get_argument_descriptions(eval(obj))

        def sortDescr():
            retArgDescs = []
            retArgDescVals = []
            argKeys = argDesc.keys()
            for arg in argZip:
                for argKey in argKeys:
                    if argKey not in retArgDescs and str(arg) == str(argKey):
                        retArgDescs.append(argKey)
                        retArgDescVals.append(argDesc[argKey])
                        break
                else:
                    for argKey in argKeys:
                        if argKey not in retArgDescs and\
                                len(re.findall(r"{0}(?=[\,\s\*])".format(arg),
                                               argKey)) > 0:
                            retArgDescs.append(argKey)
                            retArgDescVals.append(argDesc[argKey])
                            break
            return retArgDescs, retArgDescVals

        argZip = OrderedDict(self.getParams(obj)).keys()

        return sortDescr()

    def copyChildren(self, itemTo, itemFrom):
        if itemFrom.hasChildren():
            self.cpChLevel += 1
            for ii in range(itemFrom.rowCount()):
                child0 = itemFrom.child(ii, 0)
                if itemFrom.model() == self.beamLineModel and\
                        str(child0.text()) != 'properties' and\
                        str(child0.text()) != '_object' and\
                        self.cpChLevel == 1:
                    pass
                else:
                    child1 = itemFrom.child(ii, 1)
                    child0n = qt.QStandardItem(child0.text())
                    child0n.setFlags(child0.flags())
                    child0n.setForeground(child0.foreground())
                    if child1 is not None:
                        child1n = qt.QStandardItem(child1.text())
                        child1n.setFlags(child1.flags())
                        itemTo.appendRow([child0n, child1n])
                    else:
                        itemTo.appendRow(child0n)
                    self.copyChildren(child0n, child0)
            self.cpChLevel -= 1
        else:
            pass

    def _has_layout_scan_description(self, scanDescription):
        if not isinstance(scanDescription, dict):
            return False
        if (scanDescription.get('items') or
                scanDescription.get('tracks') or
                scanDescription.get('scanTargets')):
            return True
        frames = scanDescription.get('frames')
        if isinstance(frames, dict) and frames:
            return True
        for value in [scanDescription.get('frameCount', 0), frames]:
            try:
                if int(value or 0) > 0:
                    return True
            except (TypeError, ValueError):
                pass
        return any(str(key).startswith('frame_') for key in scanDescription)

    def _layout_scan_description(self):
        glowObj = getattr(self, 'blViewer', None)
        if glowObj is not None and hasattr(glowObj, 'scanDescription'):
            if hasattr(glowObj, '_scan_sync_output_template'):
                glowObj._scan_sync_output_template()
            scanDescription = glowObj.scanDescription
            if hasattr(glowObj, '_scan_portable_description'):
                scanDescription = glowObj._scan_portable_description(
                    scanDescription)
        else:
            scanDescription = getattr(self.beamLine, 'scanDescription', None)
            if scanDescription is None and getattr(
                    self.beamLine, 'layoutStr', None) is not None:
                scanDescription = raycing.get_layout_scan_description(
                    self.beamLine.layoutStr)
        if self._has_layout_scan_description(scanDescription):
            return scanDescription
        return None

    def _appendScanLayoutXml(self, scanDescription=None):
        if scanDescription is None:
            scanDescription = self._layout_scan_description()
        if scanDescription is None:
            return
        scanJson = raycing.json.dumps(scanDescription, indent=2)
        scanJson = scanJson.replace(']]>', ']]]]><![CDATA[>')
        self.confText += '\t<xrtGlow type="prop">\n'
        self.confText += '\t\t<scanDescription type="param"><![CDATA[\n'
        self.confText += scanJson + '\n'
        self.confText += '\t\t]]></scanDescription>\n'
        self.confText += '\t</xrtGlow>\n'

    def refreshInputValues(self):
        """Refresh retained inputs before serializing cached tree values."""
        for objId in list(self.beamLine.oesDict) +\
                list(self.beamLine.materialsDict) + list(self.beamLine.fesDict) +\
                list(self.beamLine.stagesDict):
            self.updateBeamlineModel((objId, {}))

    def exportLayout(self):
        saveStatus = False
        self.beamModel.sort(3)
        layoutScanDescription = self._layout_scan_description()
        self.beamLine.scanDescription = layoutScanDescription
        if self.layoutFileName == "":
            saveDialog = qt.QFileDialog()
            saveDialog.setFileMode(qt.QFileDialog.AnyFile)
            saveDialog.setAcceptMode(qt.QFileDialog.AcceptSave)
            saveDialog.setNameFilter("XML files (*.xml);;JSON files (*.json)")
            section, what = 'Qook', 'layout'
            if config.configPaths.has_option(section, what):
                saveDialog.setDirectory(config.path(section, what))
            if (saveDialog.exec_()):
                layoutFileName = saveDialog.selectedFiles()[0]
                if layoutFileName and not os.path.splitext(layoutFileName)[1]:
                    selectedFilter = str(saveDialog.selectedNameFilter())
                    suffix = '.json' if '*.json' in selectedFilter else '.xml'
                    layoutFileName += suffix
                self.layoutFileName = layoutFileName
                config.put(config.configPaths, section, what, layoutFileName)
                config.write_configs()
        if self.layoutFileName != "":
            self.refreshInputValues()
            if self.layoutFileName.lower().endswith("json"):
                _ = self.beamLine.export_to_json()
                plotsDict = self.treeToDict(self.rootPlotItem)
                runDict = self.treeToDict(self.rootRunItem)
#                elementsDict = self.treeToDict(self.rootBLItem)
#                print(elementsDict)
                if 'Project' in self.beamLine.layoutStr:
                    self.beamLine.layoutStr['Project']['plots'] = plotsDict
                    self.beamLine.layoutStr['Project']['run_ray_tracing'] = \
                        runDict
                    self.beamLine.layoutStr['Project']['description'] = \
                        self.fileDescription
                    raycing.set_layout_scan_description(
                        self.beamLine.layoutStr,
                        layoutScanDescription)

                try:
                    with open(self.layoutFileName, 'w',
                              encoding="utf-8") as json_file:
                        raycing.json.dump(
                            self.beamLine.layoutStr, json_file, indent=4)
                except Exception as e:
                    if _DEBUG_:
                        raise
                    print("Layout save failed:", self.layoutFileName, e)
                    return False
                saveStatus = True
            elif self.layoutFileName.lower().endswith("xml"):
                self.confText = "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n"
                self.confText += "<Project>\n"
                for item, view in zip([self.rootBeamItem,
                                       self.rootMatItem,
                                       self.rootBLItem,
                                       self.rootFEItem,
                                       self.rootStageItem,
                                       self.rootPlotItem,
                                       self.rootRunItem],
                                      [None,
                                       self.matTree,
                                       self.tree,
                                       self.feTree,
                                       self.stageTree,
                                       self.plotTree,
                                       self.runTree]):
                    item.model().blockSignals(True)
                    item.model().blockSignals(False)
                    if item == self.rootBeamItem:
                        self.updateBeamModel()
                    if item == self.rootPlotItem and\
                            self.rootPlotItem.rowCount() == 0:
                        item = self.plotModel.invisibleRootItem()
                        item.setEditable(True)
                    if item == self.rootBLItem:
                        self.exportModel(
                            item,
                            ordered_children=self.getOrderedBeamlineItems(
                                includeMeta=True))
                    else:
                        self.exportModel(item)
                self.confText += '<description>{0}</description>\n'.format(
                    self.fileDescription)
                self._appendScanLayoutXml(layoutScanDescription)
                self.confText += "</Project>\n"
                if not str(self.layoutFileName).endswith('.xml'):
                    self.layoutFileName += '.xml'
                try:
                    fileObject = open(self.layoutFileName, 'w',
                                      encoding="utf-8")
                    fileObject.write(self.confText)
                    fileObject.close()
                    saveStatus = True
                    self.setWindowTitle(self.layoutFileName + " - xrtQook")
                    messageStr = 'Layout saved to {}'.format(
                        os.path.basename(str(self.layoutFileName)))
                except (IOError, OSError) as errs:
                    messageStr = 'Failed to save layout to {0}, {1}'.format(
                        os.path.basename(str(self.layoutFileName)), str(errs))
                    self.progressBar.setValue(0)
                    self.progressBar.setFormat(messageStr)
#            self.statusBar.showMessage(messageStr, 3000)
        if saveStatus and self.blViewer is not None:
            self.blViewer.saveTemplateScene(self.layoutFileName)
        self.updateGlowScanOutputDirectory()
        return saveStatus

    def exportLayoutAs(self):
        tmpName = self.layoutFileName
        self.layoutFileName = ""
        if not self.exportLayout():
            self.progressBar.setFormat(
                'Failed saving to {}'.format(
                    os.path.basename(str(self.layoutFileName))))
            self.layoutFileName = tmpName

    def treeToDict(self, rootItem):
        outDict = OrderedDict()
        for pn in range(rootItem.rowCount()):
            pnItem = rootItem.child(pn, 0)
            itemDict = OrderedDict()
            if not pnItem.hasChildren():
                outDict[str(pnItem.text())] = self.getParamItemValue(
                    rootItem.child(pn, 1))
                continue
            for pnp in range(pnItem.rowCount()):
                pltPropItem = pnItem.child(pnp, 0)
                if pltPropItem.hasChildren():
                    axDict = OrderedDict()
                    for axn in range(pltPropItem.rowCount()):
                        axPropName = pltPropItem.child(axn, 0).text()
                        axPropValue = self.getParamItemValue(
                            pltPropItem.child(axn, 1))
                        axDict[axPropName] = axPropValue
                    itemDict[str(pltPropItem.text())] = axDict
                else:
                    itemDict[str(pltPropItem.text())] = \
                        self.getParamItemValue(pnItem.child(pnp, 1))
            key = (str(pnItem.data(qt.Qt.UserRole))
                   if rootItem is self.rootPlotItem
                   else str(pnItem.text()))
            outDict[key] = itemDict
        return outDict

    def getOrderedBeamlineItems(self, includeMeta=False):
        orderedItems = []
        seen = set()
        itemById = {}

        for ii in range(self.rootBLItem.rowCount()):
            child0 = self.rootBLItem.child(ii, 0)
            if child0 is None:
                continue
            if str(child0.text()) in ['properties', '_object']:
                if includeMeta:
                    orderedItems.append(child0)
                continue
            itemById[str(child0.data(qt.Qt.UserRole))] = child0

        for oeid in self.beamLine.flowU.keys():
            oeid = str(oeid)
            child0 = itemById.get(oeid)
            if child0 is not None and oeid not in seen:
                orderedItems.append(child0)
                seen.add(oeid)

        for oeid, child0 in itemById.items():
            if oeid not in seen:
                orderedItems.append(child0)

        return orderedItems

    def exportModel(self, item, ordered_children=None):
        def despace(pStr):
            return re.sub(' ', '_', pStr)

        flatModel = False
        if item.model() in [self.beamModel]:
            flatModel = True

        stageProps = {}
        if item.model() is self.stagesModel and item.text() == 'properties':
            stageId = item.parent().data(qt.Qt.UserRole)
            stageProps = raycing.get_init_kwargs(
                self.beamLine.stagesDict[stageId], compact=False,
                resolveAuto=False)

        if item.hasChildren():
            self.prefixtab = self.ntab * '\t'
            if item.isEditable():
                itemType = "value"
            else:
                itemType = "prop"
            self.confText += '{0}<{1} type=\"{2}\">\n'.format(
                self.prefixtab, despace(str(item.text()).strip('()')),
                itemType)
            self.ntab += 1
            self.prefixtab = self.ntab * '\t'
            if ordered_children is None:
                children = [item.child(ii, 0) for ii in range(item.rowCount())]
            else:
                children = ordered_children
            for child0 in children:
                if child0 is None:
                    continue
                row = child0.row()
                self.exportModel(child0)
                child1 = item.child(row, 1)
                if child1 is not None and item.model() not in [self.beamModel]:
                    if child1.flags() != self.paramFlag or\
                            child0.text() in stageProps or\
                            str(child0.text()) == "name" or\
                            str(child0.text()).startswith('beam'):
                        if child1.isEnabled():
                            itemType = "param"
                        else:
                            itemType = "object"
                        if int(child1.isEnabled()) == int(child0.isEnabled()):
                            if stageProps and child0.text() in (
                                    'center', 'pitch', 'roll', 'yaw'):
                                child1Value = stageProps[child0.text()]
                            else:
                                child1Value = self.getParamItemValue(child1)
                            if not str(child1Value).endswith('plot') and not\
                                    str(child1Value).startswith('Instance'):
                                self.confText +=\
                                    '{0}<{1} type=\"{3}\">{2}</{1}>\n'.format(
                                        self.prefixtab,
                                        despace(str(child0.text())),
                                        child1Value,
                                        itemType)
                elif flatModel:
                    self.confText +=\
                        '{0}<{1} type=\"flat\"></{1}>\n'.format(
                            self.prefixtab, despace(str(child0.text())))

            self.ntab -= 1
            self.prefixtab = self.ntab * '\t'
            self.confText += '{0}</{1}>\n'.format(
                self.prefixtab, despace(str(item.text()).strip('()')))
        else:
            pass

    def importLayout(self, layoutJSON=None, filename=None):
        project = None
        canImport = self.isEmpty
        if not self.isEmpty:
            msgBox = qt.QMessageBox()
            if msgBox.warning(self,
                              'Warning',
                              'Current layout will be overwritten. Continue?',
                              buttons=qt.QMessageBox.Yes |
                              qt.QMessageBox.No,
                              defaultButton=qt.QMessageBox.No)\
                    == qt.QMessageBox.Yes:
                canImport = True

        if canImport:
            openFileName = ""

            if layoutJSON is not None:
                project = layoutJSON
            else:
                if filename is not None:
                    openFileName = filename
                else:
                    openDialog = qt.QFileDialog()
                    openDialog.setFileMode(qt.QFileDialog.ExistingFile)
                    openDialog.setAcceptMode(qt.QFileDialog.AcceptOpen)
                    openDialog.setNameFilter(
                            "XML and JSON files (*.xml *.json)")
                    section, what = 'Qook', 'layout'
                    if config.configPaths.has_option(section, what):
                        openDialog.setDirectory(config.path(section, what))
                    if (openDialog.exec_()):
                        openFileName = openDialog.selectedFiles()[0]
                        config.put(
                            config.configPaths, section, what, openFileName)
                        config.write_configs()

                if not openFileName:
                    self.progressBar.setFormat(
                            "Error opening layout from file")
                    return
                ldMsg = 'Loading layout from {}'.format(
                        os.path.basename(str(openFileName)))

                self.progressBar.setFormat(ldMsg)

                try:
                    tmpBL = raycing.BeamLine(fileName=openFileName)
                    project = tmpBL.export_to_json()
                except Exception as error:
                    traceback.print_exc()
                    self.progressBar.setFormat("Error importing layout")
                    qt.QMessageBox.critical(
                        self, "Error importing layout",
                        "Could not load layout from {0}\n\n{1}: {2}".format(
                            openFileName, type(error).__name__, error))
                    return

            if project is None:
                self.progressBar.setFormat(
                            "No layout")
                return
            scanDescription = raycing.get_layout_scan_description(project)

            tmpAutoUpdate = self.isGlowAutoUpdate
            if tmpAutoUpdate:
                self.toggleGlow(False)
                self.docks[1].raise_()

            # Deleting existing elements

            for row in reversed(range(self.rootBLItem.rowCount())):
                oeItem = self.rootBLItem.child(row, 0)
                self.deleteElement(self.tree, oeItem)

            beamlineName = raycing.get_layout_beamline_name(project)
            self.beamLine.name = beamlineName
            self.beamLine.scanDescription = scanDescription

            beamlineInitKWargs = project[beamlineName]['properties']
            beamlineInitKWargs['name'] = beamlineName
            self.blUpdateLatchOpen = False

            # INIT THE BEAMLINE HERE
            self.initAllModels()
            self.initAllTrees(
                   blProps={'properties': beamlineInitKWargs,
                            '_object': 'xrt.backends.raycing.BeamLine'},
                   runProps=project.get('run_ray_tracing'))
            for branch in ['Materials', 'FigureErrors']:
                for element, elementDict in project.get(branch).items():
                    if str(element) in ['properties', '_object']:
                        continue
                    elementDict['properties']['uuid'] = element
                    self.addElement(copyFrom=elementDict)

            self.beamLine.populate_stages_dict_from_json(project.get('Stages'))
            for stageId in self.beamLine.sort_stages():
                stage = self.beamLine.stagesDict[stageId]
                props = raycing.get_init_kwargs(
                    stage, compact=False, resolveAuto=False)
                props['uuid'] = stageId
                self.addElement(copyFrom={
                    '_object': raycing.get_obj_str(stage), 'properties': props})

            beamlineDict = project.get(beamlineName)
            flowDict = project.get('flow')
            if beamlineDict is not None:
                if not isinstance(flowDict, dict):
                    flowDict = {}

                orderedBeamline = OrderedDict()
                for oeid in flowDict.keys():
                    elementDict = beamlineDict.get(oeid)
                    if elementDict is not None:
                        orderedBeamline[oeid] = elementDict

                for oeid, elementDict in beamlineDict.items():
                    if str(oeid) in ['properties', '_object']:
                        continue
                    orderedBeamline.setdefault(oeid, elementDict)

                for element, elementDict in orderedBeamline.items():
                    elementProps = OrderedDict(elementDict)
                    if 'properties' in elementProps:
                        elementProps['properties'] = OrderedDict(
                            elementProps['properties'])
                    methDict = flowDict.get(element)
                    if methDict is not None:
                        elementProps.update(methDict)
                    elementProps['properties']['uuid'] = element
                    self.addElement(copyFrom=elementProps)

            for iplot, (plotKey, plotDict) in enumerate(
                    project.get('plots', {}).items()):
                plotId = (plotKey if raycing.is_valid_uuid(plotKey)
                          else None)
                plotName = plotDict.get('name') or (
                    'plot{:02d}'.format(iplot+1) if plotId else plotKey)
                bName = plotDict.get('beam')
                if isinstance(bName, tuple):  # Replace name in plots
                    beams = self.beamModel.findItems(bName[0],
                                                     column=2)
                    for bItem in beams:
                        row = bItem.row()
                        btype = str(self.beamModel.item(row, 1).text())
                        if btype == bName[-1]:
                            plotDict['beam'] = self.beamModel.item(
                                    row, 0).text()
                            break
                elif isinstance(bName, str):
                    beams = self.beamModel.findItems(bName, column=0)
                    if len(beams) < 1:
                        plotDict['beam'] = 'None'

                self.addPlot(copyFrom=plotDict, plotName=plotName,
                             plotId=plotId)

            self.layoutFileName = openFileName
            self.updateGlowScanOutputDirectory()
            if self.blViewer is not None and hasattr(
                    self.blViewer, 'setScanDescription'):
                self.blViewer.setScanDescription(scanDescription)
            self.fileDescription = project.get('description')
            if self.fileDescription is not None:
                self.descrEdit.setText(self.fileDescription)
                self.showTutorial(
                    self.fileDescription,
                    "Descriprion",
                    os.path.join(os.path.dirname(os.path.abspath(str(
                        self.layoutFileName))), "_images"))
            self.setWindowTitle(self.layoutFileName + " - xrtQook")
            self.writeCodeBox("")

            self.blUpdateLatchOpen = True
            self.progressBar.setValue(100)
            self.progressBar.setFormat('Loaded layout from {}'.format(
                    os.path.basename(str(self.layoutFileName))))

#            self.plotTree.setColumnWidth(
#                0, int(self.plotTree.width()/3))
            self.tabs.setCurrentWidget(self.tree)
            self.prbStart = 0
            self.prbRange = 100
            self.statusUpdate.emit((0., 'Running propagation'))

            if tmpAutoUpdate:
                self.toggleGlow(True)
                self.docks[1].raise_()

            if self.blViewer is not None:
                loadedSceneKeys = self.blViewer.loadTemplateScene(
                    self.layoutFileName)
                glWidget = self.blViewer.customGlWidget
                firstElId = next(iter(glWidget.beamline.flowU), None)
                firstElLine = glWidget.beamline.oesDict.get(firstElId)
                if (firstElLine is not None and
                        'coordOffset' not in loadedSceneKeys):
                    try:
                        center = np.asarray(firstElLine[0].center, dtype=float)
                    except (TypeError, ValueError):
                        pass
                    else:
                        if center.shape == (3,) and np.all(
                                np.isfinite(center)):
                            glWidget.coordOffset = center
                            glWidget.update_coord_grid()
                            glWidget.glDraw()

    def intToRegexp(self, intStr):
        a = list(str(int(intStr)))
        oeClassStr = str(self.getClassName(
            self.rootBLItem.child(int(intStr), 0)))
        if 'source' in oeClassStr:
            return r'^(\d+)$'
        elif int(intStr) < 11:
            return '^([0][0][0-{}])$'.format(int(intStr)-1)
        else:
            return '^([0][0][0-9]|[0][0-{0}][0-9]{1}$'.format(
                int(a[0])-1, '|[0]{0}[0-{1}])'.format(
                    int(a[0]), int(a[1])-1) if int(a[1]) > 0 else ")")

    def autoAssignMethod(self, elItem, methProps=None):
        elstr = self.getClassName(elItem)
        elcls = eval(elstr)
        if hasattr(elcls, 'hiddenMethods'):
            hmList = elcls.hiddenMethods
        else:
            hmList = []
        for namef, objf in inspect.getmembers(elcls):
            if (inspect.ismethod(objf) or inspect.isfunction(objf)) and\
                    not str(namef).startswith("_") and\
                    not str(namef) in hmList:
                fdoc = objf.__doc__
                if fdoc is not None:
                    objfNm = '{0}.{1}'.format(elstr,
                                              objf.__name__)
                    fdoc = re.findall(r"Returned values:.*", fdoc)
                    if len(fdoc) > 0 and (
                            str(objf.__name__) not in
                            self.experimentalModeFilter or
                            self.experimentalMode):

                        outBeams = fdoc[0].replace(
                                "Returned values: ", '').split(',')

                        self.addMethod(objfNm, elItem, outBeams, methProps)
                        break

    def scanContextFromBeamlineProperty(self, selectedItem):
        if selectedItem is None:
            return None
        parentItem = selectedItem.parent()
        if parentItem is None or str(parentItem.text()) != 'properties':
            return None
        propItem = parentItem.child(selectedItem.row(), 0)
        valueItem = parentItem.child(selectedItem.row(), 1)
        elementItem = parentItem.parent()
        if propItem is None or valueItem is None or elementItem is None:
            return None
        if elementItem is getattr(self, 'rootBLItem', None):
            return None
        propName = str(propItem.text())
        if not propName or propName.startswith('_') or propName == 'name':
            return None
        targetName = str(elementItem.text())
        if elementItem.model() is self.stagesModel:
            stage = self.beamLine.stagesDict.get(
                elementItem.data(qt.Qt.UserRole))
            if stage is None:
                return None
            targetName = SCAN_STAGE_PREFIX + stage.name
        scanProperty = self.scanCatalogProperty(targetName, propName)
        if scanProperty is None:
            return None
        currentValue = scanProperty.get(
            'value', self.getParamItemValue(valueItem))
        return targetName, propName, currentValue

    def scanCatalogProperty(self, targetName, propName):
        if self.blViewer is None:
            return None
        if not hasattr(self.blViewer, 'scanInstructionCatalog'):
            return None
        try:
            catalog = self.blViewer.scanInstructionCatalog()
        except Exception:
            return None
        return find_catalog_property(
            catalog, targetName, propName)

    def addGlowScanItem(self, item):
        if self.blViewer is None or not hasattr(self.blViewer, 'addScanItem'):
            return
        self.updateGlowScanOutputDirectory()
        self.blViewer.addScanItem(item)
        if hasattr(self.blViewer, 'openScanPanel'):
            self.blViewer.openScanPanel()
        if hasattr(self, 'docks') and len(self.docks) > 1:
            self.docks[1].raise_()

    def createScanFromBeamlineProperty(self, selectedItem):
        scanContext = self.scanContextFromBeamlineProperty(selectedItem)
        if scanContext is None:
            return
        if self.blViewer is None or not hasattr(self.blViewer, 'addScanItem'):
            qt.QMessageBox.warning(
                self, 'Create scan',
                'xrtGlow must be available before creating a scan.')
            return
        targetName, propName, _ = scanContext
        self.updateGlowScanOutputDirectory()
        dialog = ScanInstructionDialog(
            self.blViewer.scanInstructionCatalog(), parent=self,
            beam_names=self.blViewer.customGlWidget.beamline.beamNamesDict,
            scan_targets=self.blViewer.scanDescription.get('scanTargets', []),
            plots_by_beam=self.blViewer._scan_plot_names_by_beam(),
            initial_property=(targetName, propName))
        dialog.targetsChanged.connect(self.blViewer.setScanTargets)
        dialog.scanCreated.connect(self.addGlowScanItem)
        dialog.exec_()

    def openMenu(self, position):
        indexes = self.tree.selectedIndexes()

        level = 100
        selectedItem = None
        selText = ''
        if len(indexes) > 0:
            level = 0
            selIndex = indexes[0]
            index = indexes[0]
            selectedItem = self.beamLineModel.itemFromIndex(selIndex)
            selText = selectedItem.text()

            while index.parent().isValid():
                index = index.parent()
                level += 1

        menu = qt.QMenu()
        if level == 0 or level == 100:
            menu.addAction("Load Layout", self.importLayout)
            menu.addAction("Save Layout", self.exportLayout)
            menu.addSeparator()
            menusrc = menu.addMenu(self.tr("Add Source"))
            menuoe = menu.addMenu(self.tr("Add OE"))
            menuapt = menu.addMenu(self.tr("Add Aperture"))
            menuscr = menu.addMenu(self.tr("Add Screen"))
            for tsubmenu, tmodule in zip([menusrc, menuoe, menuapt, menuscr],
                                         [rsources, roes, rapts, rscreens]):
                if hasattr(tmodule, '__allSectioned__'):
                    for sec, elnames in list(tmodule.__allSectioned__.items()):
                        if isinstance(elnames, (tuple, list)):
                            smenu = tsubmenu.addMenu(sec)
                            for elname in elnames:
                                self._addAction(
                                    tmodule, elname, self.addElement, smenu)
                        else:  # as single entry itself
                            self._addAction(
                                tmodule, sec, self.addElement, tsubmenu)
                else:  # only with __all__
                    for elname in tmodule.__all__:
                        self._addAction(
                            tmodule, elname, self.addElement, tsubmenu)
            self._addAction(
                rdetectors, 'DetectorScreen', self.addElement, menuscr)
        elif level == 1 and selText != "properties":
            # tsubmenu = menu.addMenu(self.tr("Add method"))
            if self.blViewer is not None:
                elid = str(selectedItem.data(qt.Qt.UserRole))
                menu.addAction('Center xrtGlow at ' + str(selectedItem.text()),
                               partial(self.blViewer.centerEl, elid))
                for field in ['footprint', 'surface', 'label']:
                    fpItem = self.blViewer.getItem(elid, field)
                    mAction = qt.QAction(self)
                    mAction.setText(f"Show {field} in xrtGlow")
                    mAction.setCheckable(True)
                    mAction.setChecked(bool(fpItem.checkState()))
                    mAction.triggered.connect(partial(
                            self.blViewer.toggleCheckItem, elid, field))
                    menu.addAction(mAction)

                menu.addSeparator()

            menu.addAction("Clone " + str(selectedItem.text()),
                           partial(self.addElement, copyFrom=selectedItem))
            menu.addSeparator()
#            if selIndex.row() > 2:
#                menu.addAction("Move Up", partial(self.moveItem, -1,
#                                                  self.tree,
#                                                  selectedItem))
#            if selIndex.row() < selectedItem.parent().rowCount()-1:
#                menu.addAction("Move Down", partial(self.moveItem, 1,
#                                                    self.tree,
#                                                    selectedItem))
#            menu.addSeparator()
            deleteActionName = "Remove " + str(selectedItem.text())
            menu.addAction(deleteActionName, partial(self.deleteElement,
                                                     self.tree,
                                                     selectedItem))

#            for ic in range(selectedItem.rowCount()):
#                if selectedItem.child(ic, 0).text() == "_object":
#                    elstr = str(selectedItem.child(ic, 1).text())
#                    break
#            else:
#                return
#            elcls = eval(elstr)
#            if hasattr(elcls, 'hiddenMethods'):
#                hmList = elcls.hiddenMethods
#            else:
#                hmList = []
#            for namef, objf in inspect.getmembers(elcls):
#                if (inspect.ismethod(objf) or inspect.isfunction(objf)) and\
#                        not str(namef).startswith("_") and\
#                        not str(namef) in hmList:
#                    fdoc = objf.__doc__
#                    if fdoc is not None:
#                        objfNm = '{0}.{1}'.format(elstr,
#                                                  objf.__name__)
#                        fdoc = re.findall(r"Returned values:.*", fdoc)
#                        if len(fdoc) > 0 and (
#                                str(objf.__name__) not in
#                                self.experimentalModeFilter or
#                                self.experimentalMode):
#                            methAction = qt.QAction(self)
#                            methAction.setText(namef + '()')
#                            methAction.hovered.connect(
#                                partial(self.showObjHelp, objfNm))
#                            outBeams = fdoc[0].replace(
#                                    "Returned values: ", '').split(',')
#                            methAction.triggered.connect(
#                                partial(self.addMethod, objfNm,
#                                        selectedItem, outBeams))
#                            tsubmenu.addAction(methAction)
#        elif level == 2 and selText != "properties":
#            deleteActionName = "Remove " + str(selText)
#            menu.addAction(deleteActionName, partial(self.deleteElement,
#                                                     self.tree,
#                                                     selectedItem))
        elif level == 4:
            selParent = selectedItem.parent()
            selRow = selectedItem.row()
            child0 = selParent.child(selRow, 0)
            child1 = selParent.child(selRow, 1)
            if str(child0.text()).lower().startswith('beam') and\
                    str(selParent.text()).lower().startswith('output') and\
                    not str(child1.text()).lower().startswith('none') and\
                    self.tree.indexWidget(child1.index()) is not None:
                menu.addAction(self.tr("Plot " + child1.text()),
                               partial(self.addPlotBeam, child1.text()))

        scanContext = self.scanContextFromBeamlineProperty(selectedItem)
        if scanContext is not None and self.blViewer is not None:
            if menu.actions():
                menu.addSeparator()
            menu.addAction("Create Scan", partial(
                self.createScanFromBeamlineProperty, selectedItem))

        menu.exec_(self.tree.viewport().mapToGlobal(position))

    def plotMenu(self, position):
        indexes = self.plotTree.selectedIndexes()
        level = 100
        if len(indexes) > 0:
            level = 0
            index = indexes[0]
            selectedItem = self.plotModel.itemFromIndex(index)
            while index.parent().isValid():
                index = index.parent()
                level += 1

        menu = qt.QMenu()

        if level == 0 or level == 100:
            menu.addAction(self.tr("Add Plot"), self.addPlot)
        elif level == 1:
            copyActionName = "Clone " + str(selectedItem.text())
            menu.addAction(copyActionName, partial(self.addPlot,
                                                   selectedItem))
            deleteActionName = "Remove " + str(selectedItem.text())
            menu.addAction(deleteActionName, partial(self.deleteElement,
                                                     self.plotTree,
                                                     selectedItem))
        else:
            pass

        menu.exec_(self.plotTree.viewport().mapToGlobal(position))

    def matMenu(self, position):
        indexes = self.matTree.selectedIndexes()
        level = 100
        if len(indexes) > 0:
            level = 0
            index = indexes[0]
            selectedItem = self.materialsModel.itemFromIndex(index)
            while index.parent().isValid():
                index = index.parent()
                level += 1

        menu = qt.QMenu()

        matMenu = menu.addMenu(self.tr("Add Material"))
        if hasattr(rmats, '__allSectioned__'):
            for sec, mNames in list(rmats.__allSectioned__.items()):
                if isinstance(mNames, (tuple, list)):
                    smenu = matMenu.addMenu(sec)
                    for mName in mNames:
                        self._addAction(rmats, mName, self.addElement, smenu)
                else:  # as single entry itself
                    self._addAction(rmats, sec, self.addElement, matMenu)
            pdmmenu = matMenu.addMenu(self.tr("Predefined"))
            for mlibname, mlib in zip(['Elemental', 'Compounds', 'Crystals'],
                                      [rmatsel, rmatsco, rmatscr]):
                pdflmenu = pdmmenu.addMenu(self.tr(mlibname))
                for ssec, snames in list(mlib.__allSectioned__.items()):
                    if isinstance(snames, (tuple, list)):
                        pdfsmenu = pdflmenu.addMenu(ssec)
                        for sname in snames:
                            self._addAction(mlib, sname, self.addElement,
                                            pdfsmenu)
                    else:
                        self._addAction(mlib, ssec, self.addElement, pdflmenu)
        else:  # only with __all__
            for mName in rmats.__all__:
                self._addAction(rmats, mName, self.addElement, matMenu)

        if level == 0 and selectedItem.text() != "None":
            menu.addSeparator()
            deleteActionName = "Remove " + str(selectedItem.text())
            menu.addAction(deleteActionName, partial(self.deleteElement,
                                                     self.matTree,
                                                     selectedItem))
        else:
            pass

        menu.exec_(self.matTree.viewport().mapToGlobal(position))

    def feMenu(self, position):
        indexes = self.feTree.selectedIndexes()
        level = 100
        if len(indexes) > 0:
            level = 0
            index = indexes[0]
            selectedItem = self.fesModel.itemFromIndex(index)
            while index.parent().isValid():
                index = index.parent()
                level += 1

        menu = qt.QMenu()

        feMenu = menu.addMenu(self.tr("Add Figure Error"))
        if True:  # __all__
            for mName in rfe.__all__:
                self._addAction(rfe, mName, self.addElement, feMenu)

        if level == 0 and selectedItem.text() != "None":
            menu.addSeparator()
            deleteActionName = "Remove " + str(selectedItem.text())
            menu.addAction(deleteActionName, partial(self.deleteElement,
                                                     self.feTree,
                                                     selectedItem))
        else:
            pass

        menu.exec_(self.feTree.viewport().mapToGlobal(position))

    def stageMenu(self, position):
        menu = qt.QMenu()
        addMenu = menu.addMenu(self.tr("Add Stage"))
        for name in rstages.__allSectioned__:
            self._addAction(rstages, name, self.addElement, addMenu)

        index = self.stageTree.indexAt(position)
        if index.isValid():
            selectedItem = self.stagesModel.itemFromIndex(index)
            while index.parent().isValid():
                index = index.parent()
            stageIndex = index.siblingAtColumn(0)
            stageItem = self.stagesModel.itemFromIndex(stageIndex)
            stageId = stageItem.data(qt.Qt.UserRole)
            stage = self.beamLine.stagesDict.get(stageId)
            if stage is not None:
                menu.addSeparator()
                if self.blViewer is not None:
                    menu.addAction('Center xrtGlow at ' + stage.name,
                                   partial(self.blViewer.centerEl, stageId))
                menu.addAction("Inspect", partial(self.runStageViewer, stageId))
                if selectedItem.parent() is None:
                    menu.addAction("Remove " + stage.name, partial(
                        self.deleteElement, self.stageTree, stageItem))
                scanContext = self.scanContextFromBeamlineProperty(selectedItem)
                if scanContext is not None:
                    menu.addSeparator()
                    menu.addAction("Create Scan", partial(
                        self.createScanFromBeamlineProperty, selectedItem))

        menu.exec_(self.stageTree.viewport().mapToGlobal(position))

    def getVal(self, value):
        if str(value) in ('round', 'all'):
            return str(value)

        try:
            return eval(str(value))
        except:  # analysis:ignore
            return str(value)

    def quotize(self, value, argName=None):
        try:
            dummy = unicode  # test for Python3 compatibility analysis:ignore
        except NameError:
            unicode = str
        inputValue = value
        value = self.getVal(value)
        if isinstance(value, (str, unicode)):
            inputTypes = qt._argument_input_types(argName)
            if any(inputType == 'sequence' or
                   inputType.startswith('sequence:')
                   for inputType in inputTypes):
                parsed = raycing.parametrize(inputValue)
                if isinstance(parsed, (list, tuple)):
                    value = parsed
        if argName in raycing.filenameArgSet and isinstance(
                value, (str, unicode, list, tuple)):
            return path_literal(value)
        if isinstance(value, (str, unicode)):
            if 'np.' not in value and\
                    (str(self.rootBLItem.text())+'.') not in value:
                value = repr(value)
#        if str(value) == 'round':
#            value = 'r\"{}\"'.format(value)
        if isinstance(value, tuple):
            value = list(value)
        return str(value)

    def quotizeAll(self, value):
        return repr(str(value))

    def parametrize(self, value):
        try:
            dummy = unicode  # test for Python3 compatibility analysis:ignore
        except NameError:
            unicode = str  # analysis:ignore

        if str(value) == 'round':
            return str(value)
        if str(value) == 'None':
            return None
        value = self.getVal(value)
        if isinstance(value, tuple):
            value = list(value)
#        elif value in self.beamLine.materialsDict.keys():
#            value = self.beamLine.materialsDict[value]
        return value

    def getClassName(self, itemObject):
        for iel in range(itemObject.rowCount()):
            if itemObject.child(iel, 0).text() == '_object':
                return str(itemObject.child(iel, 1).text())
        return None

    def nameToFlowPos(self, elementNameStr):
        retVal = 0
        try:
            for isegment, segment in enumerate(self.beamLine.flow):
                if segment[0] == elementNameStr:
                    retVal = isegment
                    break
        except:  # analysis:ignore
            if _DEBUG_:
                raise
            else:
                pass
        return retVal

    def nameToBLPos(self, eluuid):
        for iel in range(self.rootBLItem.rowCount()):
            if str(self.rootBLItem.child(iel, 0).data(
                    qt.Qt.UserRole)) == str(eluuid):
                return '{:03d}'.format(iel)
        else:
            return '000'

    def paintStatus(self, item, status):
        updateStatus = item.model().signalsBlocked()
        if not updateStatus:
            item.model().blockSignals(True)
        if status:
            color = qt.QColor(255, 200, 200)  # pale red
        else:
            color = qt.QColor(200, 255, 192)  # pale green
        item.setBackground(qt.QBrush(color))
        item.setIcon(qt.QIcon(os.path.join(self.iconsDir, 'double-click.png')))
        item.model().blockSignals(updateStatus)

    def toggleGlow(self, status):
        self.isGlowAutoUpdate = status
        self.blRunGlow()
        if self.blViewer is not None:
            glWidget = self.blViewer.customGlWidget
            if hasattr(glWidget, 'set_auto_update'):
                glWidget.set_auto_update(status, clear_beams=bool(status))
            elif hasattr(glWidget, 'input_queue'):
                kwargs = {"value": int(status)}
                if status:
                    kwargs["clear_beams"] = 1
                glWidget.input_queue.put({
                            "command": "auto_update",
                            "object_type": "beamline",
                            "kwargs": kwargs
                            })

    def blRunGlow(self, kwargs={}):
        if self.blViewer is None:
            try:
                _ = self.beamLine.export_to_json()  # Init Gl.bl and move there
                self.blViewer = xrtglow.xrtGlow(
                        layout=self.beamLine.layoutStr,
                        progressSignal=self.statusUpdate,
                        **kwargs)
                self.blViewer.setWindowTitle("xrtGlow")
                # self.blViewer.show()
                self.blViewer.parentRef = self
#                self.blViewer.parentSignal = self.statusUpdate
                self.beamLine = self.blViewer.customGlWidget.beamline
                self.updateGlowScanOutputDirectory()
                if self.layoutFileName:
                    self.blViewer.loadTemplateScene(self.layoutFileName)
                self.blViewer.customGlWidget.updateQookTree.connect(
                    self.updateBeamlineModel)
                self.blViewer.customGlWidget.oePropsUpdated.connect(
                    self.updateCalculatedTreeValue)
            except AttributeError:
                pass
            except Exception as e:
                print('Cannot create xrtGlow', e)
#                raise e

    def updateGlowScanOutputDirectory(self):
        if self.blViewer is None:
            return
        if not hasattr(self.blViewer, 'setScanOutputDirectory'):
            return
        if not self.layoutFileName:
            self.blViewer.setScanOutputDirectory(None)
            return
        directory = os.path.dirname(os.path.abspath(str(self.layoutFileName)))
        self.blViewer.setScanOutputDirectory(directory)

    def updateProgressBar(self, dataTuple):
        progress = dataTuple[0]
        elementCode = dataTuple[2] if len(dataTuple) > 2 else 1
        try:
            elementCode = int(elementCode)
        except (TypeError, ValueError, OverflowError):
            elementCode = 1
        style = (self._normalProgressBarStyle if elementCode > 0
                 else self._sourceProgressBarStyle)
        if self.progressBar.styleSheet() != style:
            self.progressBar.setStyleSheet(style)
        self.progressBar.setValue(self.prbStart +
                                  int(progress * self.prbRange))
        self.progressBar.setFormat(dataTuple[1])

        if 0 <= progress < 1 and self.busyIconThread is None:
            self.busyIconActive = True
            self.busyIconThread = qt.QThread(self)
            self.busyIconWorker = BusyIconWorker()
            self.busyIconWorker.moveToThread(self.busyIconThread)
            self.busyIconWorker.prepare(self)
            self.busyIconWorker.icon_ready.connect(self.setBusyGlowIcon)
            self.busyIconThread.started.connect(self.busyIconWorker.start)
            self.busyIconThread.finished.connect(self.busyIconWorker.halt)
            self.busyIconThread.start()
        elif progress >= 1:
            if self.busyIconThread is not None:
                self._shutdown_busy_icon_worker()

    def setBusyGlowIcon(self, icon):
        if not self.busyIconActive:
            return
        if self.tabWidget is None:
            return
        for itab in range(self.tabWidget.count()):
            if self.tabWidget.tabText(itab) == self.tabNameGlow:
                self.tabWidget.setTabIcon(itab, icon)
                break

    def highlightOE(self, selected, unselected):
        if self.blViewer is None or len(selected.indexes()) == 0:
            return
        index = selected.indexes()[0]
        if not index.isValid():
            return
        objItem = index.model().itemFromIndex(index)
        objid = str(objItem.data(qt.Qt.UserRole))
        if not raycing.is_valid_uuid(objid):
            self.blViewer.highlightOE()
            return
        self.blViewer.highlightOE(objid)

    def _shutdown_busy_icon_worker(self):
        if self.busyIconThread is None:
            return
        self.busyIconActive = False
        if self.busyIconWorker is not None:
            self.busyIconWorker.shouldRedraw = False
        self.busyIconThread.quit()
        self.busyIconThread.wait(1000)
        if self.busyIconThread.isRunning():
            self.busyIconThread.terminate()
            self.busyIconThread.wait(1000)
        self.busyIconThread.deleteLater()
        self.busyIconThread = None
        self.busyIconWorker = None
        self.setTabIcons()

    def _shutdown_sphinx_worker(self):
        if self.sphinxThread is None:
            return
        self._pendingSphinxRender = None
        if self.sphinxThread.isRunning():
            self.sphinxThread.quit()
            self.sphinxThread.wait(2000)
            if self.sphinxThread.isRunning():
                self.sphinxThread.terminate()
                self.sphinxThread.wait(1000)

    def _shutdown_qprocess(self):
        qprocess = getattr(self, 'qprocess', None)
        if qprocess is None:
            return
        if qprocess.state() != qt.QProcess.NotRunning:
            qprocess.terminate()
            if not qprocess.waitForFinished(2000):
                qprocess.kill()
                qprocess.waitForFinished(1000)

    def saveCode(self):
        saveStatus = False
        if self.saveFileName == "":
            saveDialog = qt.QFileDialog()
            saveDialog.setFileMode(qt.QFileDialog.AnyFile)
            saveDialog.setAcceptMode(qt.QFileDialog.AcceptSave)
            saveDialog.setNameFilter("Python files (*.py)")
            section, what = 'Qook', 'code'
            if config.configPaths.has_option(section, what):
                saveDialog.setDirectory(config.path(section, what))
            if saveDialog.exec_():
                self.saveFileName = saveDialog.selectedFiles()[0]
                config.put(config.configPaths, section, what, self.saveFileName)
                config.write_configs()
        if self.saveFileName != "":
            if not str(self.saveFileName).endswith('.py'):
                self.saveFileName += '.py'
            try:
                fileObject = open(self.saveFileName, 'w',
                                  encoding="utf-8")
                fileObject.write(self.codeEdit.toPlainText())
                fileObject.close
                saveStatus = True
                saveMsg = 'Script saved to {}'.format(
                    os.path.basename(str(self.saveFileName)))
                codeTabIndex = self.tabs.indexOf(self.codeEdit)
                if codeTabIndex >= 0:
                    self.tabs.setTabText(
                        codeTabIndex, os.path.basename(str(self.saveFileName)))
                self.qprocess.setWorkingDirectory(
                    os.path.dirname(str(self.saveFileName)))
            except (OSError, IOError) as errStr:
                saveMsg = str(errStr)
                self.progressBar.setFormat(saveMsg)
        return saveStatus

    def saveCodeAs(self):
        tmpName = self.saveFileName
        self.saveFileName = ""
        if not self.saveCode():
            self.progressBar.setValue(0)
            self.progressBar.setFormat('Failed saving code to {}'.format(
                    os.path.basename(str(self.saveFileName))))
            self.saveFileName = tmpName

    def execCode(self):
        self.saveCode()
        self.tabs.setCurrentWidget(self.codeConsole)

        self.codeConsole.clear()
        self.codeConsole.append('Starting {}\n\n'.format(
                os.path.basename(str(self.saveFileName))))
        self.codeConsole.append('Press Ctrl+X to terminate process\n\n')
        self.qprocess.start(sys.executable, ['-u', str(self.saveFileName)])

    def toggleExperimentalMode(self):
        self.experimentalMode = not self.experimentalMode
        self.progressBar.setFormat("Experimental Mode {}abled".format(
            "en" if self.experimentalMode else "dis"))

    def closeEvent(self, event):
        if self.blViewer is not None:
            self.blViewer.close()

        for dock in self.docks:
            dock.close()

        self._shutdown_busy_icon_worker()
        self._shutdown_sphinx_worker()
        self._shutdown_qprocess()
        self._webserver.stop()
        super().closeEvent(event)

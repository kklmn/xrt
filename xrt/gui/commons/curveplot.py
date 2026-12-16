# -*- coding: utf-8 -*-
"""Plot, parameter tree and curve export shared by the xrt calculators."""

import os
import re
from functools import partial

import matplotlib as mpl
import matplotlib.colors as mcolors
from matplotlib.figure import Figure
import numpy as np

from . import config, qt


class CurvePlotWidget(qt.QWidget):
    statusUpdate = qt.Signal(tuple)
    allColors = [name.split(':')[-1] for name in mcolors.TABLEAU_COLORS]
    legend_options = {}

    def __init__(self):
        super().__init__()
        self.setWindowIcon(qt.QIcon(os.path.join(
            os.path.dirname(__file__), '..', 'xrtQook', '_icons', 'xbcc.png')))
        self.statusUpdate.connect(self.update_progress_bar)
        self.layout = qt.QHBoxLayout()
        self.mainSplitter = qt.QSplitter(qt.Qt.Horizontal, self)

        # Create a QVBoxLayout for the plot and the toolbar
        plot_widget = qt.QWidget(self)
        self.plot_layout = qt.QVBoxLayout()

        self.allIcons = {}
        for colorName, colorCode in zip(
                self.allColors, mcolors.TABLEAU_COLORS.values()):
            self.allIcons[colorName] = self.create_colored_icon(colorCode)

        self.figure = Figure()
        self.canvas = qt.FigCanvas(self.figure)
        self.axes = self.figure.add_subplot(111)
        self.ax2 = self.axes.twinx()
        self.axes.set_ylabel('|Amplitude|²', color='k')
        self.axes.tick_params(axis='y', labelcolor='k')
        self.ax2.set_ylabel('Phase', color='b')
        self.ax2.tick_params(axis='y', labelcolor='b')
        self.figure.tight_layout()

        self.plot_lines = {}

        # Add the Matplotlib toolbar to the QVBoxLayout
        self.toolbar = qt.NavigationToolbar(self.canvas, self)
        self.plot_layout.addWidget(self.toolbar)
        self.aboutButton = qt.QToolButton(self)
        icon = qt.QIcon()
        icon.addPixmap(qt.QPixmap(os.path.join(os.path.dirname(mpl.__file__),
                                  'mpl-data', 'images', 'help_large.png')),
                       qt.QIcon.Normal, qt.QIcon.Off)
        # adding icon to the toolbutton
        self.aboutButton.setIcon(icon)
        self.aboutButton.clicked.connect(self.about)
        self.toolbar.addWidget(self.aboutButton)

        # Add the canvas to the QVBoxLayout
        self.plot_layout.addWidget(self.canvas)

        plot_widget.setLayout(self.plot_layout)
        self.mainSplitter.addWidget(plot_widget)

        tree_widget = qt.QWidget(self)
        self.tree_layout = qt.QVBoxLayout()
        self.model = qt.QStandardItemModel()
        self.model.itemChanged.connect(self.on_tree_item_changed)

        self.tree_view = qt.QTreeView(self)
        self.tree_view.setModel(self.model)

        self.tree_view.setHeaderHidden(True)

        self.tree_view.setAlternatingRowColors(True)
        self.tree_view.setContextMenuPolicy(qt.Qt.CustomContextMenu)
        self.tree_view.customContextMenuRequested.connect(
                self.show_context_menu)

        self.add_plot_button = qt.QPushButton("Add curve")
        self.add_plot_button.clicked.connect(self.add_plot)

        self.export_button = qt.QPushButton("Export curve")
        self.export_button.clicked.connect(self.export_curve)

        self.buttons_layout = qt.QHBoxLayout()
        self.buttons_layout.addWidget(self.add_plot_button)
        self.buttons_layout.addWidget(self.export_button)
        self.tree_layout.addLayout(self.buttons_layout)
        self.tree_layout.addWidget(self.tree_view)
        self.progressBar = qt.QProgressBar()
        self.progressBar.setTextVisible(True)
        self.progressBar.setRange(0, 100)
        self.progressBar.setAlignment(qt.Qt.AlignCenter)
        self.tree_layout.addWidget(self.progressBar)

        tree_widget.setLayout(self.tree_layout)
        self.mainSplitter.addWidget(tree_widget)
        self.layout.addWidget(self.mainSplitter)
        self.setLayout(self.layout)

    def create_colored_icon(self, color):
        pixmap = qt.QPixmap(16, 16)
        pixmap.fill(qt.QColor(color))
        return qt.QIcon(pixmap)

    def add_legend(self):
        if self.axes.get_legend() is not None:
            self.axes.get_legend().remove()
        lgs = []
        lns = []
        showPhase = False
        for plots in self.plot_lines.values():
            for line in plots:
                if line.get_visible():
                    lns.append(line)
                    if line.axes is self.ax2:
                        showPhase = True
                    lgs.append(line.get_label())
        self.ax2.set_visible(showPhase)
        if not lns:
            return
        leg = self.axes.legend(lns, lgs, **self.legend_options)
        for text in leg.get_texts():
            if 'Δφ' in text.get_text():
                text.set_color('b')

    def add_parameter(self, plot_item, iname, ival, idata=None, editable=False):
        """Append a section, text field, choice or set of curve buttons."""
        if iname.startswith("Separator"):
            cells = [qt.QStandardItem(ival), qt.QStandardItem()]
            for cell in cells:
                cell.setFlags(qt.Qt.NoItemFlags)
                cell.setBackground(qt.QBrush(qt.QColor(idata)))
                cell.setForeground(qt.QBrush(qt.QColor('#383838')))
            font = cells[0].font()
            font.setBold(True)
            cells[0].setFont(font)
            plot_item.appendRow(cells)
            self.tree_view.setIndexWidget(cells[1].index(), qt.QLabel())
            return

        name = qt.QStandardItem(iname)
        name.setEditable(False)
        value = qt.QStandardItem("" if iname == "Curves" else str(ival))
        value.setEditable(idata is None)
        plot_item.appendRow([name, value])
        if iname == "Curves":
            widget = qt.StateButtons(self.tree_view, list(idata), ival)
            widget.statesActive.connect(partial(
                self.on_tree_item_changed, value))
            self.tree_view.setIndexWidget(value.index(), widget)
        else:
            value.prevValue = str(ival)
            if isinstance(idata, list):
                combo = qt.QComboBox()
                combo.setMaxVisibleItems(25)
                if iname == "Curve Color":
                    for color in idata:
                        combo.addItem(self.allIcons[color], color)
                    plot_item.setIcon(self.allIcons[ival])
                else:
                    combo.addItems(idata)
                combo.setEditable(editable)
                combo.setCurrentText(ival)
                self.tree_view.setIndexWidget(value.index(), combo)
                if editable:
                    # Commit typed entries only once, when editing finishes.
                    combo.lineEdit().editingFinished.connect(
                        lambda: value.setText(combo.currentText()))
                    combo.activated.connect(
                        lambda: value.setText(combo.currentText()))
                else:
                    combo.currentTextChanged.connect(partial(
                        self.setItemData, iname, value))
        return value

    def setItemData(self, iname, item, txt):
        item.setText(txt)

    def rescale_axes(self):
        self.axes.set_autoscalex_on(True)
        self.axes.set_autoscaley_on(True)
        self.ax2.set_autoscalex_on(True)
        self.ax2.set_autoscaley_on(True)
        self.axes.relim()
        self.axes.autoscale_view()
        self.ax2.relim()
        self.ax2.autoscale_view()

    def selected_plot(self):
        index = self.tree_view.currentIndex()
        if not index.isValid():
            return
        while index.parent().isValid():
            index = index.parent()
        return self.model.item(index.row())

    def save_curve(self, section, title, columns, header, fmt='%#.7g'):
        fileName = re.sub(r'[^a-zA-Z0-9_\-.]+', '_', title)
        opt = 'export'
        if config.configPaths.has_option(section, opt):
            fileName = os.path.join(config.path(section, opt), fileName)
        file_name, _ = qt.QFileDialog.getSaveFileName(
            self, "Save File", fileName, "Text Files (*.txt);;All Files (*)")
        if file_name:
            try:
                np.savetxt(file_name, np.column_stack(columns), fmt=fmt,
                           delimiter='\t', header=header, encoding='utf-8')
                config.put(config.configPaths, section, opt, file_name)
                config.write_configs()
            except OSError as error:
                qt.QMessageBox.warning(self, "Export error", str(error))

    def update_progress_bar(self, dataTuple):
        if int(dataTuple[1]) < 100:
            updStr = r"{0}, {1}% done".format(dataTuple[0], int(dataTuple[1]))
        else:
            updStr = r"{}".format(dataTuple[0])
        self.progressBar.setValue(int(dataTuple[1]))
        self.progressBar.setFormat(updStr)

from __future__ import annotations

import logging
import os
from dataclasses import asdict, replace
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
import pyqtgraph as pg
import yaml
from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QIcon, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)
from pyqtgraph import GraphicsLayoutWidget, LinearRegionItem, mkPen
from scipy.optimize import curve_fit

from bl03u_masstool.core.calibration import Calibration
from bl03u_masstool.core.config import PeakDetectionConfig
from bl03u_masstool.core.output_paths import ensure_output_dir
from bl03u_masstool.core.peak_detection import add_manual_peak as core_add_manual_peak
from bl03u_masstool.core.peak_range_assessment import (
    PeakRangeAssessment,
    PeakRangeFitStatus,
    assess_peak_ranges,
)
from bl03u_masstool.core.peak_ranges import PeakRange, load_peak_ranges
from bl03u_masstool.core.peak_sets import (
    create_peak_set,
    peak_coordinates,
    resolve_active_peak_file,
    verify_peak_set,
)
from bl03u_masstool.core.project_lifecycle import ensure_project_structure, project_root
from bl03u_masstool.core.project_peak_generation import spectrum_folder_fingerprint
from bl03u_masstool.core.project_settings import load_factory_project_settings
from bl03u_masstool.core.runtime_paths import resource_path
from bl03u_masstool.core.spectrum_io import (
    Spectrum,
    common_tof_axis,
    list_spectrum_files,
    read_bl03u_txt,
    sum_spectra,
)
from bl03u_masstool.frontends.pyqt_app.common.widgets import AnalysisEmptyState
from bl03u_masstool.frontends.pyqt_app.spectrum.axis import SpectrumBottomAxis
from bl03u_masstool.frontends.pyqt_app.spectrum.peak_dialog import PeakDialog
from bl03u_masstool.frontends.pyqt_app.spectrum.peak_search import PeakSearchRequest
from bl03u_masstool.frontends.pyqt_app.spectrum.workspace_pages import WorkspacePagesMixin
from bl03u_masstool.frontends.pyqt_app.theme import get_plot_theme
from bl03u_masstool.frontends.pyqt_app.ui_massspec import Ui_MainWindow
from bl03u_masstool.frontends.pyqt_app.worker_manager import WorkerManager
from bl03u_masstool.frontends.pyqt_app.workers import WorkerThread

logger = logging.getLogger(__name__)

SPECTRUM_SIDE_MIN_WIDTH = 420
SPECTRUM_SIDE_PREFERRED_WIDTH = 480
SPECTRUM_SIDE_MAX_WIDTH = 680


class CalibrationLinearRegionItem(LinearRegionItem):
    """Spectrum selection region that exposes a calibration double-click."""

    calibrationDoubleClicked = QtCore.pyqtSignal()

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.calibrationDoubleClicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class PeakRangeOverlayItem(LinearRegionItem):
    """Non-editable imported range that can select its matching table row."""

    rowClicked = QtCore.pyqtSignal(int)

    def __init__(self, row: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._table_row = int(row)

    def mouseClickEvent(self, event) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.rowClicked.emit(self._table_row)
            event.accept()
            return
        super().mouseClickEvent(event)


class MainWindow(WorkspacePagesMixin, Ui_MainWindow, QMainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self._peak_search_generation = 0
        self._peak_search_worker: WorkerThread | None = None
        self._cancel_peak_search_button = QPushButton("取消寻峰", self.statusbar)
        self.statusbar.addPermanentWidget(self._cancel_peak_search_button)
        self._cancel_peak_search_button.hide()
        self._cancel_peak_search_button.clicked.connect(self.cancel_auto_find_peaks)
        self._spectrum_data_ready = False
        self._plotted_source: tuple[str, str] | None = None
        self._plotted_trim_start = 0
        self._spectrum_side_width = SPECTRUM_SIDE_PREFERRED_WIDTH
        self._install_spectrum_empty_state()
        self.x_axis_mode = "mz"
        self.current_plot_x = np.array([], dtype=float)
        self.current_plot_axis_x = np.array([], dtype=float)
        self.current_plot_y = np.array([], dtype=float)
        self.current_plot_title = "质谱图"
        self.current_plot_calibration: Calibration | None = None
        self.plot_x_min: float | None = None
        self.plot_x_max: float | None = None
        self.p1 = None
        self.p2 = None
        self.p1_axis: SpectrumBottomAxis | None = None
        self.p2_axis: SpectrumBottomAxis | None = None
        self.selection_region = None
        self.spectrum_plot = None
        self._clamping_region = False
        self._updating_spectrum_y_range = False
        self._updating_peak_table = False
        self._peak_table_dirty = False
        self._peak_table_dirty_requires_confirm = False
        self._peak_table_state_text = "当前卡峰范围尚未保存到项目"
        self._peak_candidate_origin = "workbench_manual"
        self._published_project_peak_file = ""
        self._peak_table_coordinates = "file_tof"
        self._preview_peak_ranges = []
        self._peak_range_preview_path = ""
        self._peak_range_assessments: list[PeakRangeAssessment] = []
        self._peak_range_overlay_items: list[PeakRangeOverlayItem] = []
        self._peak_range_marker_item: pg.ScatterPlotItem | None = None
        self._temporary_spectrum_settings = None
        self._temporary_spectrum_context_key: str | None = None
        self._calibration_candidate: dict | None = None
        self._updating_calibration_table = False
        self.spectrum_source_scope = self._default_spectrum_source_scope()
        self._custom_single_spectrum_file = self.lineEdit.text().strip()
        self._custom_sum_spectrum_folder = self.folder_path.text().strip()
        self.apply_config_defaults()
        self.configure_runtime_ui()
        self._close_waiting_for_workers = False
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._finish_workers_before_application_exit)
        self.current_time_offset = 0.0
        self.add_core_tools_launcher()
        self.pushButton.clicked.connect(self.plot_graph)
        self.pushButton_plot_graph_sum.clicked.connect(self.plot_graph_sum)
        self.setWindowIcon(QIcon(str(resource_path("icons/icon.png"))))
        self.setWindowTitle('BL03U_MassSpectrumTool')
        self.pushButton_3.clicked.connect(self.calculate)
        self.toolButton.clicked.connect(self.transfer)
        self.savePeakdata.clicked.connect(self.save)
        self.addPeak.clicked.connect(self.add_peak)
        self.pushButton_4.clicked.connect(self.auto_find_peaks)  # 自动寻峰按钮

        # 将直接编辑的定标参数同步到当前会话；项目持久化必须使用显式操作
        self.lineEdit_4.editingFinished.connect(self._sync_calibration_to_project_settings)
        self.lineEdit_5.editingFinished.connect(self._sync_calibration_to_project_settings)
        self.lineEdit_6.editingFinished.connect(self._sync_calibration_to_project_settings)

        # 初始化图表相关的成员变量
        self.p1 = None
        self.p2 = None
        self.selection_region = None
        self.spectrum_plot = None

        # 添加一个定时器用于延迟更新
        self.update_timer = QTimer(self)
        self.update_timer.setInterval(180)  # 设置延迟时间，单位为毫秒
        self.update_timer.timeout.connect(self.on_update_timeout)
        self.pending_update = False

        # 初始化文本框的可见性
        self.label_4.setVisible(False)  # 假设 label_4 是用于显示ABC结果的文本框
        self.pushButton_3.setVisible(False)

        # 连接选项卡切换事件
        self.peakResult.currentChanged.connect(self.on_tab_changed)
        self.on_tab_changed()

        # 初始化复选框状态
        self.checkBox_show_gaussian.setChecked(False)  # 默认关闭高斯拟合图
        self.checkBox_show_gaussian.toggled.connect(self.on_gaussian_visibility_toggled)

        # 设置表格的上下文菜单
        self.peakData.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.peakData.customContextMenuRequested.connect(self.show_peak_context_menu)
        self.peakData.itemSelectionChanged.connect(self.on_peak_selection_changed)
        self.peakData.itemChanged.connect(self.on_peak_table_item_changed)
        self._peak_table_shortcuts = []
        for key in (QKeySequence.StandardKey.Delete, QKeySequence.StandardKey.Backspace):
            shortcut = QShortcut(QKeySequence(key), self.peakData)
            shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(self.delete_selected_peaks)
            self._peak_table_shortcuts.append(shortcut)

        # 添加清除按钮
        self.clearPeaksButton = QPushButton("清除峰值数据")
        self.clearPeaksButton.setText("清空峰值")
        self.clearPeaksButton.setMinimumWidth(0)
        self.clearPeaksButton.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.clearPeaksButton.setFixedHeight(28)
        self.clearPeaksButton.clicked.connect(self.clear_peak_data)
        self.saveProjectPeaksButton = QPushButton("保存卡峰范围")
        self.saveProjectPeaksButton.setObjectName("PrimaryButton")
        self.saveProjectPeaksButton.setToolTip(
            "将当前表格保存为项目正在使用的卡峰范围；历史快照由软件自动保留"
        )
        self.saveProjectPeaksButton.setMinimumWidth(132)
        self.saveProjectPeaksButton.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.saveProjectPeaksButton.setFixedHeight(28)
        self.saveProjectPeaksButton.clicked.connect(self.save_peak_ranges_to_project)
        self.peakProjectStateLabel = QLabel("")
        self.peakProjectStateLabel.setObjectName("ProjectHint")
        self.peakProjectStateLabel.setWordWrap(True)
        self.peakProjectStateLabel.setMinimumHeight(22)
        self.peakRangeAssessmentPanel = QtWidgets.QWidget(self.widget_3)
        self.peakRangeAssessmentPanel.setObjectName("PeakRangeAssessmentPanel")
        assessment_layout = QVBoxLayout(self.peakRangeAssessmentPanel)
        assessment_layout.setContentsMargins(8, 6, 8, 6)
        assessment_layout.setSpacing(4)
        self.peakRangeAssessmentLabel = QLabel("")
        self.peakRangeAssessmentLabel.setObjectName("ProjectHint")
        self.peakRangeAssessmentLabel.setWordWrap(True)
        assessment_layout.addWidget(self.peakRangeAssessmentLabel)

        self.peakRangeAssessmentControls = QtWidgets.QWidget(
            self.peakRangeAssessmentPanel
        )
        assessment_controls_layout = QHBoxLayout(
            self.peakRangeAssessmentControls
        )
        assessment_controls_layout.setContentsMargins(0, 0, 0, 0)
        assessment_controls_layout.setSpacing(6)
        self.peakRangeDisplayLabel = QLabel(
            "谱图标记",
            self.peakRangeAssessmentControls,
        )
        self.peakRangeDisplayLabel.setObjectName("ModeTitle")
        self.peakRangeDisplayModeCombo = QtWidgets.QComboBox()
        self.peakRangeDisplayModeCombo.addItem("隐藏", "hidden")
        self.peakRangeDisplayModeCombo.addItem("仅当前范围", "selected")
        self.peakRangeDisplayModeCombo.addItem("全部状态点", "all")
        self.peakRangeDisplayModeCombo.setToolTip(
            "控制谱图上的卡峰适配显示；适配计算和表格状态不受影响"
        )
        self.peakRangeDisplayModeCombo.setMinimumWidth(120)
        self.peakRangeDisplayModeCombo.setMaximumWidth(160)
        saved_display_mode = str(
            self._qsettings.value(
                "spectrum/peak_range_display_mode",
                "selected",
            )
        )
        saved_display_index = self.peakRangeDisplayModeCombo.findData(
            saved_display_mode
        )
        self.peakRangeDisplayModeCombo.setCurrentIndex(
            saved_display_index if saved_display_index >= 0 else 1
        )
        self.peakRangeDisplayModeCombo.currentIndexChanged.connect(
            self._on_peak_range_display_mode_changed
        )
        self.peakRangeReviewOnlyCheck = QtWidgets.QCheckBox("仅看需复核")
        self.peakRangeReviewOnlyCheck.setToolTip("隐藏判断为适用的卡峰范围")
        self.peakRangeReviewOnlyCheck.toggled.connect(
            self._apply_peak_range_review_filter
        )
        assessment_controls_layout.addWidget(self.peakRangeDisplayLabel)
        assessment_controls_layout.addWidget(self.peakRangeDisplayModeCombo)
        assessment_controls_layout.addStretch(1)
        assessment_controls_layout.addWidget(self.peakRangeReviewOnlyCheck)
        assessment_layout.addWidget(self.peakRangeAssessmentControls)
        self.peakRangeAssessmentPanel.hide()
        self._add_peak_data_menu_controls()
        self._add_peak_project_controls()
        self._add_peak_navigation_controls()
        self.verticalLayout.insertWidget(1, self.peakRangeAssessmentPanel)
        self._refresh_peak_table_project_state()

    def apply_config_defaults(self):
        try:
            previous_plot_calibration = self.current_plot_calibration
            calibration_points = None
            temporary_settings = getattr(self, "_temporary_spectrum_settings", None)
            if (
                getattr(self, "spectrum_source_scope", "custom") == "custom"
                and temporary_settings is not None
            ):
                calibration = temporary_settings.to_calibration()
                calibration_points = temporary_settings.calibration_points
            else:
                try:
                    from bl03u_masstool.core.project_settings import ProjectSettingsManager

                    manager = ProjectSettingsManager()
                    if manager.has_project_path():
                        project_settings = manager.snapshot()
                        calibration = project_settings.to_calibration()
                        calibration_points = project_settings.calibration_points
                    else:
                        factory = load_factory_project_settings()
                        calibration = factory.to_calibration()
                        calibration_points = factory.calibration_points
                except Exception:
                    factory = load_factory_project_settings()
                    calibration = factory.to_calibration()
                    calibration_points = factory.calibration_points
            self.lineEdit_4.setText(format(calibration.a, ".17g"))
            self.lineEdit_5.setText(format(calibration.b, ".17g"))
            self.lineEdit_6.setText(format(calibration.c, ".17g"))

            if calibration_points is None:
                points = []
            else:
                points = [
                    (float(item["tof"]), float(item["mz"]))
                    for item in calibration_points
                    if "tof" in item and "mz" in item
                ]
            self._set_calibration_points_table(points)
            if self.current_plot_x.size:
                self.refresh_current_plot_calibration(previous_plot_calibration)
            elif hasattr(self, "p2"):
                self.refresh_plot_axis_mode()
        except Exception:
            logger.warning("Failed to load YAML configuration; using UI defaults", exc_info=True)

    def _set_calibration_points_table(self, points) -> None:
        """Replace calibration points and keep one editable trailing blank row."""
        normalized = [(float(tof), float(mz)) for tof, mz in points]
        self._updating_calibration_table = True
        self.region.setUpdatesEnabled(False)
        try:
            self.region.setRowCount(len(normalized) + 1)
            for row, (tof, mz) in enumerate(normalized):
                self.region.setItem(row, 0, QTableWidgetItem(f"{tof:g}"))
                self.region.setItem(row, 1, QTableWidgetItem(f"{mz:g}"))
            blank_row = len(normalized)
            self.region.setItem(blank_row, 0, QTableWidgetItem(""))
            self.region.setItem(blank_row, 1, QTableWidgetItem(""))
        finally:
            self.region.setUpdatesEnabled(True)
            self._updating_calibration_table = False

    def closeEvent(self, event) -> None:
        """Persist window geometry and splitter state before closing."""
        # A finished thread may already have queued a result for this window.
        self.cancel_auto_find_peaks()
        running_threads = self._running_background_threads()
        if running_threads:
            event.ignore()
            if not self._close_waiting_for_workers:
                self._close_waiting_for_workers = True
                self._request_background_shutdown()
                if self.statusBar() is not None:
                    self.statusBar().showMessage(
                        f"正在等待 {len(running_threads)} 个后台任务安全结束…"
                    )
            QtCore.QTimer.singleShot(250, self.close)
            return
        self._close_waiting_for_workers = False
        self._qsettings.setValue("window/geometry", self.saveGeometry())
        if hasattr(self, "main_splitter"):
            self._qsettings.setValue("window/splitter_state", self.main_splitter.saveState())
        super().closeEvent(event)

    def _running_background_threads(self) -> list[QtCore.QThread]:
        threads: list[QtCore.QThread] = list(self.findChildren(WorkerThread))
        for manager in self.findChildren(WorkerManager):
            thread = manager.current_thread
            if thread is not None:
                threads.append(thread)
        unique: list[QtCore.QThread] = []
        seen: set[int] = set()
        for thread in threads:
            identity = id(thread)
            if identity in seen or not thread.isRunning():
                continue
            seen.add(identity)
            unique.append(thread)
        return unique

    def _request_background_shutdown(self) -> None:
        for worker in self.findChildren(WorkerThread):
            if worker.isRunning():
                worker.cancel()
        for manager in self.findChildren(WorkerManager):
            manager.request_shutdown()

    def _finish_workers_before_application_exit(self) -> None:
        """Last-resort cleanup for OS/session exits that bypass closeEvent."""
        self.cancel_auto_find_peaks()
        self._request_background_shutdown()
        deadline = QtCore.QDeadlineTimer(30_000)
        for thread in self._running_background_threads():
            remaining = max(0, deadline.remainingTime())
            if remaining > 0:
                thread.wait(remaining)
        for thread in self._running_background_threads():
            logger.error("Force-stopping background thread during application exit")
            thread.terminate()
            thread.wait(1_000)

    def configure_runtime_ui(self):
        self.setAccessibleName("BL03U Mass Spectrum Tool")
        self._qsettings = QtCore.QSettings("BL03U", "MassSpecTool")
        self.resize(1280, 720)
        self.setMinimumSize(1024, 640)
        geometry = self._qsettings.value("window/geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        else:
            self.resize(1280, 720)
        self.verticalLayout_9.setContentsMargins(10, 8, 10, 8)
        self.verticalLayout_9.setSpacing(8)
        self.verticalLayout_7.setContentsMargins(0, 0, 0, 0)
        self.verticalLayout_7.setSpacing(6)
        self.verticalLayout_7.setStretch(0, 0)
        self.verticalLayout_7.setStretch(1, 1)
        self.verticalLayout_8.setContentsMargins(6, 6, 6, 6)
        self.graph_layout.setContentsMargins(0, 0, 0, 0)
        self.graph_layout.setSpacing(0)
        self.lineEdit.setClearButtonEnabled(True)
        self.folder_path.setClearButtonEnabled(True)
        self.tabWidget.setObjectName("SourceModeStateTabs")
        self.tabWidget.setDocumentMode(True)
        self.peakResult.setObjectName("PeakResultTabs")
        self.peakResult.setDocumentMode(True)
        self.peakResult.tabBar().setExpanding(False)
        self.statusbar.showMessage("就绪")

        self._rebuild_top_controls()
        self._rebuild_main_splitter()
        self._rebuild_side_panel()

        self.widget_3.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        self.widget_3.setMinimumWidth(SPECTRUM_SIDE_MIN_WIDTH)
        self.widget_3.setMaximumWidth(SPECTRUM_SIDE_MAX_WIDTH)

        for table in (self.peakData, self.region):
            table.setAlternatingRowColors(True)
            table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
            table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
            table.verticalHeader().setVisible(False)
            table.verticalHeader().setDefaultSectionSize(24)
            table.setWordWrap(False)
        self.peakData.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.peakData.setHorizontalHeaderLabels(
            ["物种", "TOF", "m/z", "强度", "左边界", "右边界"]
        )
        peak_header = self.peakData.horizontalHeader()
        peak_header.setSectionResizeMode(
            0,
            QtWidgets.QHeaderView.ResizeMode.Stretch,
        )
        for column in range(1, self.peakData.columnCount()):
            peak_header.setSectionResizeMode(
                column,
                QtWidgets.QHeaderView.ResizeMode.ResizeToContents,
            )
        self.peakData.setHorizontalScrollMode(
            QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel
        )

        self.peakData.setAccessibleName("卡峰范围表")
        self.region.setAccessibleName("质谱定标点表")
        self._configure_calibration_controls()

    def add_core_tools_launcher(self):
        """Build top-level workspace pages instead of launching tool dialogs."""
        self._build_workspace_pages()

    def _take_all_items(self, layout):
        while layout.count():
            layout.takeAt(0)

    def _command_menu_button(self, text: str, parent: QtWidgets.QWidget):
        button = QtWidgets.QToolButton(parent)
        button.setObjectName("CommandMenuButton")
        button.setText(text)
        button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)
        button.setFixedHeight(30)
        return button

    def _configure_calibration_controls(self) -> None:
        """Configure spreadsheet-like calibration editing and apply targets."""
        self.region.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.region.setHorizontalHeaderLabels(["Peak / TOF", "M/Z"])
        self.region.itemChanged.connect(self._on_calibration_table_changed)
        self.region.setContextMenuPolicy(
            QtCore.Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.region.customContextMenuRequested.connect(
            self.show_calibration_context_menu
        )

        self.calibrationTableHint = QLabel(
            "双击末行新增 · 双击谱图选区添加 · Delete 删除 · 支持粘贴两列数据",
            self.tab,
        )
        self.calibrationTableHint.setObjectName("ProjectHint")
        self.calibrationTableHint.setWordWrap(True)
        self.verticalLayout_4.addWidget(self.calibrationTableHint)

        self._calibration_table_shortcuts = []
        for key in (QKeySequence.StandardKey.Delete, QKeySequence.StandardKey.Backspace):
            shortcut = QShortcut(QKeySequence(key), self.region)
            shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(self.delete_selected_calibration_points)
            self._calibration_table_shortcuts.append(shortcut)
        paste_shortcut = QShortcut(QKeySequence.StandardKey.Paste, self.region)
        paste_shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetShortcut)
        paste_shortcut.activated.connect(self.paste_calibration_points)
        self._calibration_table_shortcuts.append(paste_shortcut)

        self._calibration_region_shortcuts = []
        for sequence in ("Ctrl+Return", "Ctrl+Enter", "Meta+Return", "Meta+Enter"):
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.setContext(QtCore.Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(
                self.add_calibration_point_from_region_if_active
            )
            self._calibration_region_shortcuts.append(shortcut)

        self._take_all_items(self.horizontalLayout_7)
        self.pushButton_3.setText("计算定标")
        self.calibrationApplyMenuButton = self._command_menu_button(
            "应用结果", self.widget_3
        )
        apply_menu = QMenu(self.calibrationApplyMenuButton)
        self.applyCalibrationToTemporaryAction = apply_menu.addAction(
            "应用到当前临时分析"
        )
        self.applyCalibrationToProjectAction = apply_menu.addAction(
            "更新当前项目参数"
        )
        self.applyCalibrationToTemporaryAction.triggered.connect(
            self.apply_calibration_candidate_to_temporary
        )
        self.applyCalibrationToProjectAction.triggered.connect(
            self.apply_calibration_candidate_to_project
        )
        self.calibrationApplyMenuButton.setMenu(apply_menu)
        self.horizontalLayout_7.addStretch(1)
        self.horizontalLayout_7.addWidget(self.pushButton_3)
        self.horizontalLayout_7.addWidget(self.calibrationApplyMenuButton)
        self.horizontalLayout_7.addStretch(1)
        self._refresh_calibration_candidate_actions()

    def _add_peak_data_menu_controls(self):
        """Keep infrequent file/data commands out of the primary search row."""
        for button in (self.savePeakdata, self.clearPeaksButton):
            self.horizontalLayout_4.removeWidget(button)
            button.hide()

        self.peakDataMenuButton = self._command_menu_button("数据操作", self.widget_3)
        self.peakDataMenuButton.setToolTip("预览、导出或清空当前卡峰数据")
        data_menu = QMenu(self.peakDataMenuButton)
        self.previewPeakRangesAction = data_menu.addAction("预览外部卡峰范围…")
        self.exportPeakDataAction = data_menu.addAction("导出卡峰范围…")
        self.clearPeakDataAction = data_menu.addAction("清空峰值数据")
        self.previewPeakRangesAction.triggered.connect(
            self.preview_peak_ranges_from_file
        )
        self.exportPeakDataAction.triggered.connect(self.savePeakdata.click)
        self.clearPeakDataAction.triggered.connect(self.clearPeaksButton.click)
        self.peakDataMenuButton.setMenu(data_menu)
        self.peakDataMenuButton.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.horizontalLayout_4.addWidget(self.peakDataMenuButton)

    def _add_peak_navigation_controls(self):
        self.peakNavigationSection = QtWidgets.QWidget(self.widget_3)
        self.peakNavigationSection.setObjectName("PeakNavigationSection")
        navigation_section_layout = QVBoxLayout(self.peakNavigationSection)
        navigation_section_layout.setContentsMargins(8, 6, 8, 6)
        navigation_section_layout.setSpacing(4)
        self.peakNavigationTitle = QLabel(
            "峰操作",
            self.peakNavigationSection,
        )
        self.peakNavigationTitle.setObjectName("ToolbarSectionTitle")
        navigation_section_layout.addWidget(self.peakNavigationTitle)

        self.peakNavigationPanel = QtWidgets.QWidget(self.peakNavigationSection)
        self.peakNavigationPanel.setObjectName("PeakNavigationPanel")
        navigation_layout = QHBoxLayout(self.peakNavigationPanel)
        navigation_layout.setContentsMargins(0, 0, 0, 0)
        navigation_layout.setSpacing(4)

        self.previousPeakButton = QPushButton("上一峰", self.peakNavigationPanel)
        self.nextPeakButton = QPushButton("下一峰", self.peakNavigationPanel)
        self.deleteSelectedPeakButton = QPushButton("删选中", self.peakNavigationPanel)
        self.updatePeakRangeButton = QPushButton("更新范围", self.peakNavigationPanel)
        self.previousPeakButton.setToolTip("切换到表格中的上一个有效峰")
        self.nextPeakButton.setToolTip("切换到表格中的下一个有效峰")
        self.deleteSelectedPeakButton.setToolTip("删除卡峰范围表中选中的一个或多个峰")
        self.addPeak.setToolTip("根据当前框选区域添加一个峰，并按 m/z 插入表格")
        self.updatePeakRangeButton.setToolTip("根据当前框选区域重算当前峰，并写回卡峰范围")

        self.peakEditMenuButton = self._command_menu_button("编辑峰", self.peakNavigationPanel)
        self.peakEditMenuButton.setToolTip("修改或删除当前卡峰范围")
        edit_menu = QMenu(self.peakEditMenuButton)
        self.updatePeakRangeAction = edit_menu.addAction("用框选区域更新当前峰")
        self.deleteSelectedPeakAction = edit_menu.addAction("删除选中的峰")
        self.updatePeakRangeAction.triggered.connect(self.updatePeakRangeButton.click)
        self.deleteSelectedPeakAction.triggered.connect(self.deleteSelectedPeakButton.click)
        self.peakEditMenuButton.setMenu(edit_menu)

        self.horizontalLayout_4.removeWidget(self.addPeak)
        for button in (
            self.previousPeakButton,
            self.nextPeakButton,
            self.addPeak,
        ):
            button.setMinimumWidth(0)
            button.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Expanding,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )
            button.setFixedHeight(28)
        for button in (self.previousPeakButton, self.nextPeakButton):
            button.setObjectName("BrowseButton")
        for button in (self.deleteSelectedPeakButton, self.updatePeakRangeButton):
            button.setParent(self.peakNavigationPanel)
            button.hide()

        self.peakEditMenuButton.setMinimumWidth(72)
        self.peakEditMenuButton.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )

        navigation_layout.addWidget(self.previousPeakButton, 1)
        navigation_layout.addWidget(self.nextPeakButton, 1)
        navigation_layout.addWidget(self.addPeak, 1)
        navigation_layout.addWidget(self.peakEditMenuButton, 1)
        navigation_section_layout.addWidget(self.peakNavigationPanel)
        self.verticalLayout.insertWidget(1, self.peakNavigationSection)

        self.previousPeakButton.clicked.connect(self.select_previous_peak)
        self.nextPeakButton.clicked.connect(self.select_next_peak)
        self.deleteSelectedPeakButton.clicked.connect(self.delete_selected_peaks)
        self.updatePeakRangeButton.clicked.connect(self.update_current_peak_range_from_region)
        self.update_peak_navigation_state()

    def _add_peak_project_controls(self):
        if not hasattr(self, "saveProjectPeaksButton"):
            return
        self.peakProjectActionPanel = QtWidgets.QWidget(self.widget_3)
        self.peakProjectActionPanel.setObjectName("PeakProjectActionPanel")
        project_action_layout = QHBoxLayout(self.peakProjectActionPanel)
        project_action_layout.setContentsMargins(8, 6, 8, 6)
        project_action_layout.setSpacing(4)
        self.saveProjectPeaksButton.setParent(self.peakProjectActionPanel)

        if hasattr(self, "peakProjectStateLabel"):
            project_action_layout.addWidget(self.peakProjectStateLabel, 1)
        project_action_layout.addWidget(self.saveProjectPeaksButton, 0)
        self.verticalLayout.insertWidget(1, self.peakProjectActionPanel)

    def _rebuild_top_controls(self):
        self.widget.setObjectName("ControlBar")
        self.widget.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.widget.setMinimumHeight(88)
        self.widget.setMaximumHeight(104)
        self._take_all_items(self.horizontalLayout_17)
        self.horizontalLayout_17.setContentsMargins(8, 7, 8, 7)
        self.horizontalLayout_17.setSpacing(0)
        self.verticalLayout_9.removeWidget(self.checkBox_show_gaussian)

        toolbar_body = QtWidgets.QWidget(self.widget)
        toolbar_body.setObjectName("SpectrumToolbarBody")
        toolbar_body_layout = QVBoxLayout(toolbar_body)
        toolbar_body_layout.setContentsMargins(0, 0, 0, 0)
        toolbar_body_layout.setSpacing(6)

        self.tabWidget.hide()
        source_panel = QtWidgets.QWidget(toolbar_body)
        source_panel.setObjectName("SourcePanel")
        source_panel.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        source_layout = QHBoxLayout(source_panel)
        source_layout.setContentsMargins(0, 0, 0, 0)
        source_layout.setSpacing(8)
        source_layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignVCenter)

        source_title = QtWidgets.QLabel("数据源", source_panel)
        source_title.setObjectName("ToolbarSectionTitle")
        source_layout.addWidget(source_title)

        scope_panel = QtWidgets.QWidget(source_panel)
        scope_panel.setObjectName("ModePanel")
        scope_panel.setFixedSize(218, 30)
        scope_layout = QHBoxLayout(scope_panel)
        scope_layout.setContentsMargins(0, 0, 0, 0)
        scope_layout.setSpacing(6)
        scope_label = QtWidgets.QLabel("来源", scope_panel)
        scope_label.setObjectName("ModeTitle")
        scope_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
        scope_layout.addWidget(scope_label)
        scope_segment = QtWidgets.QWidget(scope_panel)
        scope_segment.setObjectName("ModeSegment")
        scope_segment_layout = QHBoxLayout(scope_segment)
        scope_segment_layout.setContentsMargins(0, 0, 0, 0)
        scope_segment_layout.setSpacing(3)
        self.projectSourceButton = QtWidgets.QToolButton(source_panel)
        self.projectSourceButton.setText("项目数据")
        self.projectSourceButton.setObjectName("ModeToggle")
        self.projectSourceButton.setCheckable(True)
        self.projectSourceButton.setFixedSize(72, 28)
        self.projectSourceButton.setToolTip("使用项目管理中登记的质谱工作台路径")
        self.customSourceButton = QtWidgets.QToolButton(source_panel)
        self.customSourceButton.setText("临时数据")
        self.customSourceButton.setObjectName("ModeToggle")
        self.customSourceButton.setCheckable(True)
        self.customSourceButton.setFixedSize(72, 28)
        self.customSourceButton.setToolTip("只在当前质谱工作台使用此路径，不写回项目配置")
        self.sourceScopeGroup = QtWidgets.QButtonGroup(source_panel)
        self.sourceScopeGroup.setExclusive(True)
        self.sourceScopeGroup.addButton(self.projectSourceButton, 0)
        self.sourceScopeGroup.addButton(self.customSourceButton, 1)
        scope_segment_layout.addWidget(self.projectSourceButton)
        scope_segment_layout.addWidget(self.customSourceButton)
        scope_layout.addWidget(scope_segment)
        source_layout.addWidget(scope_panel)

        mode_panel = QtWidgets.QWidget(source_panel)
        mode_panel.setObjectName("ModePanel")
        mode_panel.setFixedSize(174, 30)
        mode_layout = QHBoxLayout(mode_panel)
        mode_layout.setContentsMargins(0, 0, 0, 0)
        mode_layout.setSpacing(6)
        mode_label = QtWidgets.QLabel("类型", mode_panel)
        mode_label.setObjectName("ModeTitle")
        mode_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
        mode_layout.addWidget(mode_label)
        mode_segment = QtWidgets.QWidget(mode_panel)
        mode_segment.setObjectName("ModeSegment")
        mode_segment_layout = QHBoxLayout(mode_segment)
        mode_segment_layout.setContentsMargins(0, 0, 0, 0)
        mode_segment_layout.setSpacing(3)
        self.singleModeButton = QtWidgets.QToolButton(source_panel)
        self.singleModeButton.setText("单谱")
        self.singleModeButton.setObjectName("ModeToggle")
        self.singleModeButton.setCheckable(True)
        self.singleModeButton.setFixedSize(48, 28)
        self.singleModeButton.setChecked(self.tabWidget.currentIndex() == 0)
        self.sumModeButton = QtWidgets.QToolButton(source_panel)
        self.sumModeButton.setText("累计谱")
        self.sumModeButton.setObjectName("ModeToggle")
        self.sumModeButton.setCheckable(True)
        self.sumModeButton.setFixedSize(58, 28)
        self.sumModeButton.setChecked(self.tabWidget.currentIndex() != 0)
        self.sourceModeGroup = QtWidgets.QButtonGroup(source_panel)
        self.sourceModeGroup.setExclusive(True)
        self.sourceModeGroup.addButton(self.singleModeButton, 0)
        self.sourceModeGroup.addButton(self.sumModeButton, 1)
        mode_segment_layout.addWidget(self.singleModeButton)
        mode_segment_layout.addWidget(self.sumModeButton)
        mode_layout.addWidget(mode_segment)
        source_layout.addWidget(mode_panel)

        source_stack = QtWidgets.QStackedWidget(source_panel)
        source_stack.setObjectName("SourceStack")
        source_stack.setMinimumHeight(34)
        source_stack.setMaximumHeight(36)
        self.sourceStack = source_stack

        single_page = QtWidgets.QWidget(source_stack)
        single_layout = QHBoxLayout(single_page)
        single_layout.setContentsMargins(0, 1, 0, 2)
        single_layout.setSpacing(6)
        self.label.setText("文件")
        single_layout.addWidget(self.label)
        single_layout.addWidget(self.lineEdit, stretch=1)
        self.singleBrowseButton = QPushButton("选择", single_page)
        self.singleBrowseButton.setObjectName("BrowseButton")
        self.singleBrowseButton.setToolTip("选择单个质谱文件")
        self.singleBrowseButton.clicked.connect(self.choose_single_source)
        single_layout.addWidget(self.singleBrowseButton)
        single_layout.addWidget(self.pushButton)
        source_stack.addWidget(single_page)

        sum_page = QtWidgets.QWidget(source_stack)
        sum_layout = QHBoxLayout(sum_page)
        sum_layout.setContentsMargins(0, 1, 0, 2)
        sum_layout.setSpacing(6)
        self.label_18.setText("文件夹")
        sum_layout.addWidget(self.label_18)
        sum_layout.addWidget(self.folder_path, stretch=1)
        self.sumBrowseButton = QPushButton("选择", sum_page)
        self.sumBrowseButton.setObjectName("BrowseButton")
        self.sumBrowseButton.setToolTip("选择累计谱文件夹")
        self.sumBrowseButton.clicked.connect(self.choose_sum_source)
        sum_layout.addWidget(self.sumBrowseButton)
        sum_layout.addWidget(self.pushButton_plot_graph_sum)
        source_stack.addWidget(sum_page)

        source_stack.setCurrentIndex(0 if self.singleModeButton.isChecked() else 1)
        self.sourceModeGroup.idClicked.connect(source_stack.setCurrentIndex)
        self.sourceModeGroup.idClicked.connect(self.tabWidget.setCurrentIndex)
        self.sourceScopeGroup.idClicked.connect(
            lambda button_id: self.set_spectrum_source_scope("project" if button_id == 0 else "custom")
        )
        self.lineEdit.textEdited.connect(self._remember_custom_spectrum_paths)
        self.folder_path.textEdited.connect(self._remember_custom_spectrum_paths)
        source_layout.addWidget(source_stack, stretch=1)

        for path_edit in (self.lineEdit, self.folder_path):
            path_edit.setMinimumWidth(280)
            path_edit.setMaximumWidth(16777215)
            path_edit.setMinimumHeight(28)
            path_edit.setMaximumHeight(30)
            path_edit.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Expanding,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )
        for button in (self.singleBrowseButton, self.sumBrowseButton):
            button.setMinimumWidth(60)
            button.setFixedHeight(30)
        for button in (self.pushButton, self.pushButton_plot_graph_sum):
            button.setText("加载")
            button.setObjectName("PrimaryToolbarButton")
            button.setMinimumWidth(72)
            button.setFixedHeight(30)
        self._refresh_spectrum_source_controls()
        toolbar_body_layout.addWidget(source_panel)

        tool_panel = QtWidgets.QWidget(toolbar_body)
        tool_panel.setObjectName("CalibrationPanel")
        tool_panel.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        tool_layout = QHBoxLayout(tool_panel)
        tool_layout.setContentsMargins(0, 0, 0, 0)
        tool_layout.setSpacing(8)
        tool_layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignVCenter)

        for widget in (self.label_17, self.label_5, self.lineEdit_4, self.label_6, self.lineEdit_5, self.label_7, self.lineEdit_6):
            widget.hide()

        self.label_2.setText("TOF")
        self.label_3.setText("m/z")
        secondary_title = QtWidgets.QLabel("显示与换算", tool_panel)
        secondary_title.setObjectName("ToolbarSectionTitle")
        tool_layout.addWidget(secondary_title)

        display_group = QtWidgets.QWidget(tool_panel)
        display_group.setObjectName("ToolbarGroup")
        display_layout = QHBoxLayout(display_group)
        display_layout.setContentsMargins(8, 3, 8, 3)
        display_layout.setSpacing(6)
        self.commonParamsButton = QPushButton("通用参数", display_group)
        self.commonParamsButton.setObjectName("BrowseButton")
        self.commonParamsButton.setToolTip("打开全局定标、归一化和自动寻峰参数")
        self.commonParamsButton.clicked.connect(self.open_common_parameters)
        self.commonParamsButton.setFixedHeight(30)
        display_layout.addWidget(self.commonParamsButton)
        self.checkBox_show_gaussian.setObjectName("InlineCheck")
        display_layout.addWidget(self.checkBox_show_gaussian)
        axis_label = QtWidgets.QLabel("横轴", display_group)
        self.xAxisModeCombo = QtWidgets.QComboBox(display_group)
        self.xAxisModeCombo.addItem("TOF", "tof")
        self.xAxisModeCombo.addItem("m/z", "mz")
        self.xAxisModeCombo.setFixedWidth(76)
        self.xAxisModeCombo.setCurrentIndex(1 if self.x_axis_mode == "mz" else 0)
        self.xAxisModeCombo.currentIndexChanged.connect(self.set_x_axis_mode)
        display_layout.addWidget(axis_label)
        display_layout.addWidget(self.xAxisModeCombo)
        tool_layout.addWidget(display_group)

        conversion_group = QtWidgets.QWidget(tool_panel)
        conversion_group.setObjectName("ToolbarGroup")
        conversion_layout = QHBoxLayout(conversion_group)
        conversion_layout.setContentsMargins(8, 3, 8, 3)
        conversion_layout.setSpacing(6)
        conversion_layout.addWidget(self.label_2)
        conversion_layout.addWidget(self.lineEdit_2)
        arrow_group = QtWidgets.QWidget(conversion_group)
        arrow_group.setObjectName("ArrowGroup")
        arrow_layout = QHBoxLayout(arrow_group)
        arrow_layout.setContentsMargins(0, 0, 0, 0)
        arrow_layout.setSpacing(4)
        self.toolButton_2.setToolTip("TOF 转 m/z")
        self.toolButton.setToolTip("m/z 转 TOF")
        arrow_layout.addWidget(self.toolButton_2)
        arrow_layout.addWidget(self.toolButton)
        conversion_layout.addWidget(arrow_group)
        conversion_layout.addWidget(self.label_3)
        conversion_layout.addWidget(self.lineEdit_3)
        tool_layout.addWidget(conversion_group)
        tool_layout.addStretch(1)
        toolbar_body_layout.addWidget(tool_panel)

        for edit in (self.lineEdit_4, self.lineEdit_5, self.lineEdit_6, self.lineEdit_2, self.lineEdit_3):
            edit.setFixedHeight(30)
        self.lineEdit_4.setMinimumWidth(180)
        self.lineEdit_5.setMinimumWidth(120)
        self.lineEdit_6.setMinimumWidth(120)
        self.lineEdit_2.setMinimumWidth(112)
        self.lineEdit_2.setMaximumWidth(150)
        self.lineEdit_3.setMinimumWidth(112)
        self.lineEdit_3.setMaximumWidth(150)
        for button in (self.toolButton, self.toolButton_2):
            button.setObjectName("ArrowButton")
            button.setFixedSize(32, 30)
        self.horizontalLayout_17.addWidget(toolbar_body, stretch=1)
        self._refresh_spectrum_source_controls()

    def _temporary_spectrum_settings_key(self) -> str:
        try:
            from bl03u_masstool.core.project_settings import ProjectSettingsManager

            manager = ProjectSettingsManager()
            if manager.has_project_path():
                return str(manager.get_project_config_path())
        except Exception:
            pass
        return "__factory__"

    def _ensure_temporary_spectrum_settings(
        self,
        project_settings=None,
        *,
        reset_if_context_changed: bool = False,
    ):
        """Return the session-only settings snapshot used by temporary spectra."""
        from bl03u_masstool.core.project_settings import ProjectSettingsManager
        from bl03u_masstool.frontends.pyqt_app.temporary_analysis_settings import (
            build_temporary_settings,
        )

        manager = ProjectSettingsManager()
        context_key = self._temporary_spectrum_settings_key()
        context_changed = self._temporary_spectrum_context_key != context_key
        should_reset = self._temporary_spectrum_settings is None or (
            reset_if_context_changed and context_changed
        )
        if should_reset:
            if manager.has_project_path():
                source_settings = project_settings or manager.snapshot()
                settings = build_temporary_settings("project", source_settings)
            else:
                settings = build_temporary_settings("factory")
                calibration = self.current_calibration()
                settings.cal_a = calibration.a
                settings.cal_b = calibration.b
                settings.cal_c = calibration.c
                try:
                    settings.calibration_points = [
                        {"tof": tof, "mz": mz}
                        for tof, mz in self._calibration_points_from_table()
                    ]
                except ValueError:
                    pass
            self._temporary_spectrum_settings = settings
            self._temporary_spectrum_context_key = context_key
        return self._temporary_spectrum_settings, should_reset

    @staticmethod
    def _settings_calibration_points(settings) -> list[tuple[float, float]]:
        return [
            (float(item["tof"]), float(item["mz"]))
            for item in settings.calibration_points
            if "tof" in item and "mz" in item
        ]

    def _capture_temporary_spectrum_state(self) -> None:
        if getattr(self, "spectrum_source_scope", "custom") != "custom":
            return
        settings, _ = self._ensure_temporary_spectrum_settings()
        calibration = self.current_calibration()
        settings.cal_a = calibration.a
        settings.cal_b = calibration.b
        settings.cal_c = calibration.c
        try:
            points = self._calibration_points_from_table()
        except ValueError:
            return
        settings.calibration_points = [
            {"tof": float(tof), "mz": float(mz)}
            for tof, mz in points
        ]

    def _activate_spectrum_calibration(
        self,
        calibration: Calibration,
        points,
    ) -> None:
        """Make one calibration state effective in the spectrum workbench."""
        try:
            previous_calibration = self.current_calibration()
        except (TypeError, ValueError):
            previous_calibration = self.current_plot_calibration
        self.lineEdit_4.setText(format(calibration.a, ".17g"))
        self.lineEdit_5.setText(format(calibration.b, ".17g"))
        self.lineEdit_6.setText(format(calibration.c, ".17g"))
        self._set_calibration_points_table(points)
        if getattr(self, "current_plot_x", None) is not None and self.current_plot_x.size:
            self.refresh_current_plot_calibration(previous_calibration)
        elif hasattr(self, "p2"):
            self.refresh_plot_axis_mode()

    def _activate_temporary_spectrum_calibration(self) -> None:
        settings, _ = self._ensure_temporary_spectrum_settings()
        self._activate_spectrum_calibration(
            settings.to_calibration(),
            self._settings_calibration_points(settings),
        )

    def _activate_project_spectrum_calibration(self) -> bool:
        try:
            from bl03u_masstool.core.project_settings import ProjectSettingsManager

            manager = ProjectSettingsManager()
            if not manager.has_project_path():
                return False
            settings = manager.snapshot()
            self._activate_spectrum_calibration(
                settings.to_calibration(),
                self._settings_calibration_points(settings),
            )
            return True
        except Exception:
            logger.exception("Failed to activate project calibration")
            return False

    def open_temporary_spectrum_parameters(self) -> None:
        """Edit temporary spectrum parameters without persisting project state."""
        from bl03u_masstool.frontends.pyqt_app.temporary_analysis_settings import (
            TemporaryAnalysisSettingsDialog,
        )

        self._capture_temporary_spectrum_state()
        settings, _ = self._ensure_temporary_spectrum_settings()
        dialog = TemporaryAnalysisSettingsDialog(
            settings,
            self,
            initial_tab="common",
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._temporary_spectrum_settings = dialog.settings()
        self._activate_temporary_spectrum_calibration()
        self.statusbar.showMessage("临时参数已应用；不会写回项目", 4000)

    def _default_spectrum_source_scope(self) -> str:
        # 单谱/累计谱是从项目温度/PIE扫描目录派生出来的工作台查看来源，
        # 不再作为项目级原始数据源自动锁定工作台路径。
        return "custom"

    def _remember_custom_spectrum_paths(self, _text: str | None = None) -> None:
        if getattr(self, "spectrum_source_scope", "custom") != "custom":
            return
        self._custom_single_spectrum_file = self.lineEdit.text().strip()
        self._custom_sum_spectrum_folder = self.folder_path.text().strip()

    def set_spectrum_source_scope(self, scope: str, *, apply_project: bool = True) -> None:
        scope = "project" if scope == "project" else "custom"
        previous_scope = getattr(self, "spectrum_source_scope", "custom")
        if previous_scope == "custom" and scope == "project":
            self._remember_custom_spectrum_paths()
            self._capture_temporary_spectrum_state()
            if not self._activate_project_spectrum_calibration():
                scope = "custom"
        self.spectrum_source_scope = scope

        if hasattr(self, "projectSourceButton"):
            self.projectSourceButton.setChecked(scope == "project")
        if hasattr(self, "customSourceButton"):
            self.customSourceButton.setChecked(scope == "custom")

        if scope == "project" and apply_project:
            try:
                from bl03u_masstool.core.project_settings import ProjectSettingsManager

                self.apply_project_spectrum_paths(ProjectSettingsManager().snapshot())
            except Exception:
                pass
        elif scope == "custom" and previous_scope == "project":
            if self._custom_single_spectrum_file:
                self.lineEdit.setText(self._custom_single_spectrum_file)
            if self._custom_sum_spectrum_folder:
                self.folder_path.setText(self._custom_sum_spectrum_folder)
            self._activate_temporary_spectrum_calibration()

        if scope != previous_scope:
            self._set_calibration_candidate(None)
        self._refresh_spectrum_source_controls()
        self._refresh_calibration_candidate_actions()

    def _refresh_spectrum_source_controls(self) -> None:
        use_project = getattr(self, "spectrum_source_scope", "custom") == "project"
        if hasattr(self, "projectSourceButton"):
            self.projectSourceButton.setChecked(use_project)
        if hasattr(self, "customSourceButton"):
            self.customSourceButton.setChecked(not use_project)
        if hasattr(self, "commonParamsButton"):
            self.commonParamsButton.setText("项目参数" if use_project else "临时参数")
            self.commonParamsButton.setToolTip(
                "打开当前项目的通用参数"
                if use_project
                else "编辑本次临时数据参数；不会写回项目"
            )
        if hasattr(self, "projectSourceButton"):
            try:
                from bl03u_masstool.core.project_settings import ProjectSettingsManager

                self.projectSourceButton.setEnabled(
                    ProjectSettingsManager().has_project_path()
                )
            except Exception:
                self.projectSourceButton.setEnabled(False)
        for edit, project_placeholder, custom_placeholder in (
            (self.lineEdit, "项目未登记单谱文件", "选择或输入单谱文件路径"),
            (self.folder_path, "项目未登记累计谱文件夹", "选择或输入累计谱文件夹路径"),
        ):
            edit.setReadOnly(use_project)
            edit.setClearButtonEnabled(not use_project)
            edit.setPlaceholderText(project_placeholder if use_project else custom_placeholder)
        for button in (
            getattr(self, "singleBrowseButton", None),
            getattr(self, "sumBrowseButton", None),
        ):
            if button is not None:
                button.setEnabled(True)
                button.setText("项目" if use_project else "选择")

    def apply_project_spectrum_paths(self, project_settings, *, activate: bool = False) -> None:
        if activate:
            self.set_spectrum_source_scope("project", apply_project=False)
        if getattr(self, "spectrum_source_scope", "custom") != "project":
            self._refresh_spectrum_source_controls()
            return
        self.lineEdit.setText(getattr(project_settings, "single_spectrum_file", ""))
        self.folder_path.setText(getattr(project_settings, "sum_spectrum_folder", ""))
        self._refresh_spectrum_source_controls()

    def _project_scan_start_dir(self) -> str:
        try:
            from bl03u_masstool.core.project_settings import ProjectSettingsManager

            ps = ProjectSettingsManager().snapshot()
            for value in (getattr(ps, "temperature_scan_folder", ""), getattr(ps, "pie_scan_folder", "")):
                path = Path(str(value)).expanduser()
                if path.exists():
                    return str(path)
        except Exception:
            pass
        return str(Path.home())

    def choose_single_source(self) -> None:
        if getattr(self, "spectrum_source_scope", "custom") == "project":
            path, _ = QFileDialog.getOpenFileName(
                self,
                "从项目扫描目录选择单谱文件",
                self._project_scan_start_dir(),
                "质谱数据 (*.txt *.asc *.888);;所有文件 (*)",
            )
            if path:
                self.lineEdit.setText(path)
                self._save_project_workbench_source("single_spectrum_file", path)
            return
        self.choose_single_file()

    def choose_sum_source(self) -> None:
        if getattr(self, "spectrum_source_scope", "custom") == "project":
            folder = QFileDialog.getExistingDirectory(
                self,
                "从项目扫描目录选择累计谱文件夹",
                self._project_scan_start_dir(),
            )
            if folder:
                self.folder_path.setText(folder)
                self._save_project_workbench_source("sum_spectrum_folder", folder)
            return
        self.choose_sum_folder()

    def _save_project_workbench_source(self, field_name: str, value: str) -> None:
        """Keep an ad-hoc workbench source in the current session only."""
        temporary = getattr(self, "temporary_spectrum_settings", None)
        if temporary is not None and hasattr(temporary, field_name):
            setattr(temporary, field_name, value)

    def set_x_axis_mode(self):
        combo = getattr(self, "xAxisModeCombo", None)
        new_mode = str(combo.currentData()) if combo is not None else "mz"
        if new_mode == self.x_axis_mode:
            self.refresh_plot_axis_mode()
            return

        old_mode = self.x_axis_mode
        region_tof = None
        view_tof = None
        if self.current_plot_x.size:
            if self.selection_region is not None:
                region_tof = self._axis_range_to_tof(
                    *self.selection_region.getRegion(),
                    mode=old_mode,
                )
            if self.p2 is not None:
                view_tof = self._axis_range_to_tof(*self.p2.viewRange()[0], mode=old_mode)

        self.x_axis_mode = new_mode
        if self.current_plot_x.size == 0:
            self.refresh_plot_axis_mode()
            return

        x_values = self.current_plot_x.copy()
        y_values = self.current_plot_y.copy()
        title = self.current_plot_title
        try:
            self.clear_plot_area()
            self._draw_spectrum(x_values, y_values, title=title, source=self._plotted_source)
            if region_tof is not None and self.selection_region is not None:
                self.selection_region.setRegion(self._tof_range_to_axis_range(*region_tof))
            if view_tof is not None and self.p2 is not None:
                left, right = self._tof_range_to_axis_range(*view_tof)
                left, right = self._clamp_region_values(left, right)
                if right > left:
                    self.p2.setXRange(left, right, padding=0)
                    self.update_spectrum_y_range_for_visible_x((left, right))
            self.update_plot()
            self.update_region_readout()
            if self.p1 is not None and self.checkBox_show_gaussian.isChecked():
                self.update_gaussian_fit()
        except Exception as exc:
            QMessageBox.warning(self, "Warning", f"切换横轴失败: {exc}")

    def refresh_plot_axis_mode(self) -> None:
        axis_label = "m/z" if self.x_axis_mode == "mz" else "TOF"
        calibration = self.current_calibration()
        for axis in (self.p1_axis, self.p2_axis):
            if axis is not None:
                axis.set_display_mode(self.x_axis_mode, calibration)
        for plot in (self.p1, self.p2):
            if plot is not None:
                plot.setLabel("bottom", axis_label)

    def _tof_to_axis_x(self, tof, mode: str | None = None):
        axis_mode = self.x_axis_mode if mode is None else mode
        tof_values = np.asarray(tof, dtype=float)
        if axis_mode == "mz":
            converted = self.current_calibration().tof_to_mz(tof_values)
        else:
            converted = tof_values
        return float(converted) if np.ndim(converted) == 0 else converted

    def _axis_x_to_tof(self, axis_x: float, mode: str | None = None) -> float:
        axis_mode = self.x_axis_mode if mode is None else mode
        if axis_mode == "mz":
            return self.current_calibration().mz_to_tof(float(axis_x))
        return float(axis_x)

    def _axis_range_to_tof(
        self,
        left: float,
        right: float,
        mode: str | None = None,
    ) -> tuple[float, float]:
        left_tof = self._axis_x_to_tof(left, mode)
        right_tof = self._axis_x_to_tof(right, mode)
        if right_tof < left_tof:
            left_tof, right_tof = right_tof, left_tof
        return left_tof, right_tof

    def _tof_range_to_axis_range(self, left_tof: float, right_tof: float) -> tuple[float, float]:
        left = float(self._tof_to_axis_x(left_tof))
        right = float(self._tof_to_axis_x(right_tof))
        if right < left:
            left, right = right, left
        return left, right

    def _tof_bounds_to_indices(self, left_tof: float, right_tof: float) -> tuple[int, int]:
        if right_tof < left_tof:
            left_tof, right_tof = right_tof, left_tof
        left_idx = int(np.searchsorted(self.current_plot_x, left_tof, side="left"))
        right_idx = int(np.searchsorted(self.current_plot_x, right_tof, side="right") - 1)
        left_idx = max(0, min(left_idx, self.current_plot_y.size - 1))
        right_idx = max(left_idx, min(right_idx, self.current_plot_y.size - 1))
        return left_idx, right_idx

    def _current_axis_x_values(self) -> np.ndarray:
        if self.current_plot_x.size == 0:
            return np.array([], dtype=float)
        return np.asarray(self._tof_to_axis_x(self.current_plot_x), dtype=float)

    def _rebuild_main_splitter(self):
        self.widget_2.setObjectName("PlotPanel")
        self.widget_3.setObjectName("SidePanel")
        self._take_all_items(self.horizontalLayout_13)
        self.horizontalLayout_13.setContentsMargins(0, 0, 0, 0)
        self.horizontalLayout_13.setSpacing(0)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal, self.centralwidget)
        splitter.setObjectName("MainSplitter")
        splitter.addWidget(self.widget_2)
        splitter.addWidget(self.widget_3)
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, True)
        splitter.setSizes([800, SPECTRUM_SIDE_PREFERRED_WIDTH])
        self.horizontalLayout_13.addWidget(splitter)
        self.main_splitter = splitter
        splitter_state = self._qsettings.value("window/splitter_state")
        if splitter_state is not None:
            splitter.restoreState(splitter_state)
        self._set_spectrum_content_ready(
            bool(self.current_plot_x.size and self.current_plot_y.size)
        )

    def _rebuild_side_panel(self):
        self.widget_3.setMinimumWidth(SPECTRUM_SIDE_MIN_WIDTH)
        self.widget_3.setMaximumWidth(SPECTRUM_SIDE_MAX_WIDTH)
        self._take_all_items(self.verticalLayout)
        self.verticalLayout.setContentsMargins(6, 6, 6, 6)
        self.verticalLayout.setSpacing(6)

        self.peakSummaryPanel = QtWidgets.QWidget(self.widget_2)
        self.peakSummaryPanel.setObjectName("PeakSummary")
        self.peakSummaryPanel.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.peakSummaryPanel.setMinimumHeight(36)
        self.peakSummaryPanel.setMaximumHeight(42)
        summary_layout = QHBoxLayout(self.peakSummaryPanel)
        summary_layout.setContentsMargins(8, 4, 8, 4)
        summary_layout.setSpacing(6)

        self.peakSummaryTitle = QLabel("当前峰", self.peakSummaryPanel)
        self.peakSummaryTitle.setObjectName("ToolbarSectionTitle")
        self.label_12.setText("TOF")
        self.label_16.setText("m/z")
        self.label_13.setText("左界")
        self.label_15.setText("右界")
        for label in (self.label_12, self.label_16, self.label_13, self.label_15):
            label.setObjectName("ReadoutLabel")
            label.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
        for value in (self.label_8, self.label_9, self.label_10, self.label_11):
            value.setObjectName("ReadoutValue")
            value.setMinimumHeight(23)
            value.setMinimumWidth(80)
            value.setMaximumWidth(140)
            value.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Preferred,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )
            value.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.label_10.setToolTip("当前卡峰范围左边界")
        self.label_11.setToolTip("当前卡峰范围右边界")

        summary_layout.addWidget(self.peakSummaryTitle)
        for label, value in (
            (self.label_12, self.label_8),
            (self.label_16, self.label_9),
            (self.label_13, self.label_10),
            (self.label_15, self.label_11),
        ):
            summary_layout.addWidget(label)
            summary_layout.addWidget(value)
        summary_layout.addStretch(1)

        self.label_14.hide()
        self.verticalLayout_8.insertWidget(0, self.peakSummaryPanel)

        self.horizontalLayout_4.setContentsMargins(0, 0, 0, 0)
        self.horizontalLayout_4.setSpacing(4)
        self.savePeakdata.setText("导出")
        self.pushButton_4.setText("自动寻峰")
        self.pushButton_4.setObjectName("PrimaryButton")
        self.peakDetectionPreset = QtWidgets.QComboBox(self.widget_3)
        self.peakDetectionPreset.setObjectName("PeakDetectionPreset")
        self.peakDetectionPreset.addItem("项目设置", "project")
        self.peakDetectionPreset.addItem("少噪声", "less_noise")
        self.peakDetectionPreset.addItem("高召回", "high_recall")
        self.peakDetectionPreset.addItem("高置信", "high_confidence")
        self.peakDetectionPreset.setToolTip("临时寻峰模式；高级参数仍由项目管理保存和维护")
        self.peakDetectionPreset.currentIndexChanged.connect(self._on_peak_detection_preset_changed)
        self.horizontalLayout_4.insertWidget(0, self.pushButton_4)
        self.horizontalLayout_4.insertWidget(0, self.peakDetectionPreset)
        if hasattr(self, "clearPeaksButton"):
            self.horizontalLayout_4.addWidget(self.clearPeaksButton)
        for button in (self.pushButton_4, self.addPeak, self.savePeakdata):
            button.setMinimumWidth(0)
            button.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Expanding,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )
            button.setFixedHeight(30)
        self.peakDetectionPreset.setMinimumWidth(86)
        self.peakDetectionPreset.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.peakDetectionPreset.setFixedHeight(30)
        self.peakWorkflowPanel = QtWidgets.QWidget(self.widget_3)
        self.peakWorkflowPanel.setObjectName("PeakWorkflowPanel")
        workflow_layout = QVBoxLayout(self.peakWorkflowPanel)
        workflow_layout.setContentsMargins(8, 6, 8, 6)
        workflow_layout.setSpacing(4)
        self.peakWorkflowTitle = QLabel("卡峰处理", self.peakWorkflowPanel)
        self.peakWorkflowTitle.setObjectName("ToolbarSectionTitle")
        workflow_layout.addWidget(self.peakWorkflowTitle)
        workflow_layout.addLayout(self.horizontalLayout_4)
        self.verticalLayout.addWidget(self.peakWorkflowPanel)
        self._add_peak_project_controls()
        self.verticalLayout_3.setContentsMargins(0, 0, 0, 0)
        self.verticalLayout_3.setSpacing(0)
        self.verticalLayout_4.setContentsMargins(0, 0, 0, 0)
        self.verticalLayout_4.setSpacing(0)
        self.verticalLayout.addWidget(self.peakResult, stretch=1)
        self.verticalLayout.addWidget(self.label_4)
        self.verticalLayout.addLayout(self.horizontalLayout_7)
        self._set_spectrum_content_ready(
            bool(self.current_plot_x.size and self.current_plot_y.size)
        )

    def _dialog_start_dir(self, current_path: str) -> str:
        current_path = current_path.strip().strip('"')
        if current_path and os.path.isdir(current_path):
            return os.path.abspath(current_path)
        if current_path and os.path.isfile(current_path):
            return os.path.dirname(os.path.abspath(current_path))
        return os.getcwd()

    def choose_single_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择单谱文件",
            self._dialog_start_dir(self.lineEdit.text()),
            "质谱数据 (*.txt *.asc *.888);;所有文件 (*)",
        )
        if file_path:
            self.lineEdit.setText(file_path)
            self._remember_custom_spectrum_paths()

    def choose_sum_folder(self):
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "选择累计谱文件夹",
            self._dialog_start_dir(self.folder_path.text()),
        )
        if folder_path:
            self.folder_path.setText(folder_path)
            self._remember_custom_spectrum_paths()

    def current_calibration(self):
        return Calibration(
            a=float(self.lineEdit_4.text()),
            b=float(self.lineEdit_5.text()),
            c=float(self.lineEdit_6.text()),
        )

    @staticmethod
    def _calibration_close(left: Calibration | None, right: Calibration | None) -> bool:
        if left is None or right is None:
            return left is right
        return bool(
            np.allclose(
                [left.a, left.b, left.c],
                [right.a, right.b, right.c],
                rtol=1e-12,
                atol=1e-18,
            )
        )

    def _axis_x_to_tof_with_calibration(
        self,
        axis_x: float,
        calibration: Calibration,
        mode: str | None = None,
    ) -> float:
        axis_mode = self.x_axis_mode if mode is None else mode
        if axis_mode == "mz":
            return calibration.mz_to_tof(float(axis_x))
        return float(axis_x)

    def _axis_range_to_tof_with_calibration(
        self,
        left: float,
        right: float,
        calibration: Calibration,
        mode: str | None = None,
    ) -> tuple[float, float]:
        left_tof = self._axis_x_to_tof_with_calibration(left, calibration, mode)
        right_tof = self._axis_x_to_tof_with_calibration(right, calibration, mode)
        if right_tof < left_tof:
            left_tof, right_tof = right_tof, left_tof
        return left_tof, right_tof

    def _recalibrate_peak_table_mz(self) -> None:
        calibration = self.current_calibration()
        self._updating_peak_table = True
        try:
            for row in range(self.peakData.rowCount()):
                time = self._table_float(row, 1)
                if time is None or not np.isfinite(time):
                    continue
                self.peakData.setItem(
                    row,
                    2,
                    QTableWidgetItem(f"{float(calibration.tof_to_mz(time)):.2f}"),
                )
        finally:
            self._updating_peak_table = False

    def refresh_current_plot_calibration(self, previous_calibration: Calibration | None = None) -> None:
        """Re-project the loaded spectrum after calibration coefficients change."""
        new_calibration = self.current_calibration()
        old_calibration = previous_calibration or self.current_plot_calibration
        if not self._calibration_close(old_calibration, new_calibration):
            self.cancel_auto_find_peaks()
        self.current_plot_calibration = new_calibration
        self.refresh_plot_axis_mode()

        if self.current_plot_x.size == 0 or self.current_plot_y.size == 0:
            return

        view_tof = None
        region_tof = None
        if old_calibration is not None:
            try:
                if self.selection_region is not None:
                    region_tof = self._axis_range_to_tof_with_calibration(
                        *self.selection_region.getRegion(),
                        old_calibration,
                    )
                if self.p2 is not None:
                    view_tof = self._axis_range_to_tof_with_calibration(
                        *self.p2.viewRange()[0],
                        old_calibration,
                    )
            except Exception:
                region_tof = None
                view_tof = None

        axis_x_values = self._current_axis_x_values()
        if axis_x_values.size == 0 or not np.any(np.isfinite(axis_x_values)):
            return
        self.current_plot_axis_x = axis_x_values
        self.plot_x_min = float(np.nanmin(axis_x_values))
        self.plot_x_max = float(np.nanmax(axis_x_values))

        if self.spectrum_plot is not None:
            self.spectrum_plot.setData(axis_x_values, self.current_plot_y)

        y_min = float(np.nanmin(self.current_plot_y))
        y_max = float(np.nanmax(self.current_plot_y))
        y_padding = max(1.0, (y_max - y_min) * 0.08)
        x_range = max(1e-9, self.plot_x_max - self.plot_x_min)
        if self.p2 is not None:
            self._apply_plot_limits(self.p2, y_min - y_padding, y_max + y_padding, x_range)
        if self.p1 is not None:
            self._apply_plot_limits(self.p1, y_min - y_padding, y_max + y_padding, x_range)

        if self.selection_region is not None:
            self.selection_region.setBounds((self.plot_x_min, self.plot_x_max))
            if region_tof is not None:
                self.selection_region.setRegion(self._tof_range_to_axis_range(*region_tof))
            else:
                self.selection_region.setRegion(
                    self._clamp_region_values(*self.selection_region.getRegion())
                )

        if self.p2 is not None and view_tof is not None:
            left, right = self._tof_range_to_axis_range(*view_tof)
            left, right = self._clamp_region_values(left, right)
            if right > left:
                self.p2.setXRange(left, right, padding=0)
                self.update_spectrum_y_range_for_visible_x((left, right))

        if self._preview_peak_ranges:
            self._refresh_peak_range_assessment()
        elif not self._calibration_close(old_calibration, new_calibration):
            self._recalibrate_peak_table_mz()
        self.update_plot()
        self.update_region_readout()
        if self.p1 is not None and self.checkBox_show_gaussian.isChecked():
            self.update_gaussian_fit()

    def _sync_calibration_to_project_settings(self, calibration_points=None) -> bool:
        """Keep direct coefficient edits in the current session only."""
        try:
            calibration = self.current_calibration()
            if calibration_points is None:
                calibration_points = self._calibration_points_from_table()
            settings, _ = self._ensure_temporary_spectrum_settings()
            settings.cal_a = calibration.a
            settings.cal_b = calibration.b
            settings.cal_c = calibration.c
            settings.calibration_points = [
                {"tof": float(tof), "mz": float(mz)}
                for tof, mz in calibration_points
            ]
            self.refresh_current_plot_calibration()
            return True
        except Exception as exc:
            logger.warning("Calibration session sync failed", exc_info=True)
            QMessageBox.warning(
                self,
                "定标同步失败",
                "定标参数或定标点无法应用到当前会话。\n"
                f"错误信息: {exc}\n"
                "请检查当前会话定标参数后重试。",
            )
            return False

    def _persist_project_calibration(
        self,
        calibration: Calibration,
        points: list[tuple[float, float]],
    ) -> None:
        from bl03u_masstool.core.project_settings import ProjectSettingsManager

        manager = ProjectSettingsManager()
        if not manager.has_project_path():
            raise RuntimeError("当前没有打开项目")
        settings = manager.snapshot()
        settings.cal_a = calibration.a
        settings.cal_b = calibration.b
        settings.cal_c = calibration.c
        settings.calibration_points = [
            {"tof": float(tof), "mz": float(mz)}
            for tof, mz in points
        ]
        settings = manager.update_module_settings("spectrum", settings)
        if hasattr(self, "project_common_parameters_widget"):
            self.project_common_parameters_widget.set_project_settings(settings)
        if hasattr(self, "_sync_project_settings_to_tool_pages"):
            self._sync_project_settings_to_tool_pages(
                settings,
                calibration=calibration,
            )

    def _install_spectrum_empty_state(self) -> None:
        placeholder = getattr(self, "label_picture", None)
        if placeholder is not None:
            self.graph_layout.removeWidget(placeholder)
            placeholder.setParent(None)
            placeholder.deleteLater()
        self.label_picture = None

        self._spectrum_empty_state = AnalysisEmptyState(
            title="尚未加载质谱数据",
            description="请选择单谱或累计谱数据。",
            action_text="选择数据",
            parent=self.widget_2,
        )
        self._spectrum_empty_state.browse_requested.connect(
            self._choose_spectrum_data_from_empty_state
        )
        self.graph_layout.addWidget(self._spectrum_empty_state)

    def _choose_spectrum_data_from_empty_state(self) -> None:
        if self.tabWidget.currentIndex() == 0:
            self.choose_single_source()
        else:
            self.choose_sum_source()

    def _set_spectrum_empty_message(
        self,
        *,
        title: str = "尚未加载质谱数据",
        description: str = "请选择单谱或累计谱数据。",
    ) -> None:
        empty_state = getattr(self, "_spectrum_empty_state", None)
        if empty_state is not None:
            empty_state.set_content(title=title, description=description)

    def _set_spectrum_content_ready(self, ready: bool) -> None:
        ready = bool(ready)
        self._spectrum_data_ready = ready
        empty_state = getattr(self, "_spectrum_empty_state", None)
        if empty_state is not None:
            empty_state.setVisible(not ready)
        peak_summary = getattr(self, "peakSummaryPanel", None)
        if peak_summary is not None:
            peak_summary.setVisible(ready)

        side_panel = getattr(self, "widget_3", None)
        splitter = getattr(self, "main_splitter", None)
        if side_panel is None:
            return
        if not ready:
            if splitter is not None and side_panel.isVisible():
                sizes = splitter.sizes()
                if len(sizes) > 1 and sizes[1] > 0:
                    self._spectrum_side_width = sizes[1]
            side_panel.hide()
            return

        side_panel.show()
        if splitter is not None:
            total = max(sum(splitter.sizes()), splitter.width(), 1)
            side_width = max(
                SPECTRUM_SIDE_MIN_WIDTH,
                min(int(self._spectrum_side_width), SPECTRUM_SIDE_MAX_WIDTH),
            )
            splitter.setSizes([max(1, total - side_width), side_width])

    def clear_widgets(self):
        """清除旧的小部件"""
        self.cancel_auto_find_peaks()
        self.clear_plot_area()
        self.current_plot_x = np.array([], dtype=float)
        self.current_plot_axis_x = np.array([], dtype=float)
        self.current_plot_y = np.array([], dtype=float)
        self.current_plot_calibration = None
        self.current_plot_title = "质谱图"
        self.plot_x_min = None
        self.plot_x_max = None
        self._set_spectrum_empty_message()
        self.update_peak_navigation_state()

    def clear_plot_area(self):
        """清除当前绘图区，不触发文件重载。"""
        if hasattr(self, "update_timer"):
            self.update_timer.stop()
            self.pending_update = False
        empty_state = getattr(self, "_spectrum_empty_state", None)
        while self.graph_layout.count():
            item = self.graph_layout.takeAt(0)
            widget = item.widget()
            if widget is not None and widget is not empty_state:
                widget.setParent(None)
                widget.deleteLater()
        if empty_state is not None:
            self.graph_layout.addWidget(empty_state)
        self.p1 = None
        self.p2 = None
        self.p1_axis = None
        self.p2_axis = None
        self.selection_region = None
        self.spectrum_plot = None
        self._peak_range_overlay_items = []
        self._peak_range_marker_item = None
        self._set_spectrum_content_ready(False)

    def setup_plots(self, x_data, y_data, title="质谱图", *, source=None):
        """Display a new trace and retire any search for the previous one."""
        self.cancel_auto_find_peaks()
        self._draw_spectrum(x_data, y_data, title=title, source=source)

    def _draw_spectrum(self, x_data, y_data, *, title, source):
        """Build the plot widgets, including view-only redraws of the same trace."""
        pg.setConfigOptions(antialias=False)

        x_values = np.asarray(x_data, dtype=float)
        y_values = np.asarray(y_data, dtype=float)
        if x_values.size == 0 or y_values.size == 0:
            raise ValueError("谱图没有可绘制的数据")
        self._plotted_source = source
        point_count = min(x_values.size, y_values.size)
        x_values = x_values[:point_count]
        y_values = y_values[:point_count]
        self.current_plot_x = x_values
        axis_x_values = self._current_axis_x_values()
        if axis_x_values.size == 0 or not np.any(np.isfinite(axis_x_values)):
            raise ValueError("谱图横坐标无效")
        self.current_plot_axis_x = axis_x_values
        self.current_plot_y = y_values
        self._use_display_coordinates()
        self.current_plot_title = title
        self.current_plot_calibration = self.current_calibration()
        self.plot_x_min = float(np.nanmin(axis_x_values))
        self.plot_x_max = float(np.nanmax(axis_x_values))
        x_range = max(1e-9, self.plot_x_max - self.plot_x_min)
        y_min = float(np.nanmin(y_values))
        y_max = float(np.nanmax(y_values))
        y_padding = max(1.0, (y_max - y_min) * 0.08)

        plot_theme = get_plot_theme()
        win = GraphicsLayoutWidget()
        win.setBackground(plot_theme.background)
        self._spectrum_empty_state.hide()
        self.graph_layout.addWidget(win)
        self.p1 = None
        self.p1_axis = None

        # 检查复选框状态，决定是否显示高斯拟合图
        show_gaussian = self.checkBox_show_gaussian.isChecked()
        if show_gaussian:
            self.p1_axis = SpectrumBottomAxis()
            self.p1 = win.addPlot(title="高斯拟合图", axisItems={"bottom": self.p1_axis})
            self.p1.setLabel('left', 'COUNTS')
            self.p1.showGrid(x=True, y=True, alpha=0.25)
            self._apply_plot_limits(self.p1, y_min - y_padding, y_max + y_padding, x_range)
            win.nextRow()

        self.p2_axis = SpectrumBottomAxis()
        self.p2 = win.addPlot(title=title, axisItems={"bottom": self.p2_axis})
        self.p2.setLabel('left', 'COUNTS')
        self.p2.showGrid(x=True, y=True, alpha=0.25)
        self._apply_plot_limits(self.p2, y_min - y_padding, y_max + y_padding, x_range)
        self.spectrum_plot = self.p2.plot(axis_x_values, y_values, pen=mkPen(plot_theme.spectrum_curve, width=1.2), name='质谱图')
        self._optimize_curve(self.spectrum_plot)
        self._configure_spectrum_plot_interaction()

        # 添加 LinearRegionItem 到 p2，设置移动模式和边界约束
        peak_idx = int(np.nanargmax(y_values))
        peak_center = float(axis_x_values[peak_idx])
        finite_axis_x = axis_x_values[np.isfinite(axis_x_values)]
        if finite_axis_x.size > 1:
            spacing_values = np.diff(np.sort(finite_axis_x))
            spacing_values = spacing_values[np.isfinite(spacing_values) & (spacing_values > 0)]
            data_spacing = float(np.median(spacing_values)) if spacing_values.size else 1.0
        else:
            data_spacing = 1.0
        min_half_width = max(data_spacing * 6, 0.02 if self.x_axis_mode == "mz" else 4.0)
        half_width = max(min_half_width, x_range * 0.001)
        region_left = max(self.plot_x_min, peak_center - half_width)
        region_right = min(self.plot_x_max, peak_center + half_width)
        self.selection_region = CalibrationLinearRegionItem(
            values=[region_left, region_right],
            bounds=(self.plot_x_min, self.plot_x_max),
            movable=True,  # 允许整体移动
            brush=pg.mkBrush(color=plot_theme.region_brush)
        )
        self.selection_region.calibrationDoubleClicked.connect(
            self.add_calibration_point_from_region_if_active
        )
        self.selection_region.setZValue(20)
        self.p2.addItem(self.selection_region, ignoreBounds=True)

        self.refresh_plot_axis_mode()
        self.update_region_readout()
        if show_gaussian:
            self.update_gaussian_fit()

        self.selection_region.sigRegionChanged.connect(self.update_region_readout)
        if show_gaussian:
            if hasattr(self.selection_region, "sigRegionChangeFinished"):
                self.selection_region.sigRegionChangeFinished.connect(self.update_gaussian_fit)
            else:
                self.selection_region.sigRegionChanged.connect(self.update_gaussian_fit)
            self.p1.sigRangeChanged.connect(lambda window, viewRange: self.update_region(viewRange))
        self._set_spectrum_empty_message()
        self._set_spectrum_content_ready(True)
        self.update_peak_navigation_state()
        if self._preview_peak_ranges:
            self._refresh_peak_range_assessment()
            self.update_plot()

    def _apply_plot_limits(self, plot, y_min: float, y_max: float, x_range: float) -> None:
        if self.plot_x_min is None or self.plot_x_max is None:
            return
        y_span = max(1.0, y_max - y_min)
        plot.setLimits(
            xMin=self.plot_x_min,
            xMax=self.plot_x_max,
            maxXRange=x_range,
            minXRange=max(1e-6 if self.x_axis_mode == "mz" else 1.0, x_range / 100_000),
            yMin=y_min - y_span,
            yMax=y_max + y_span,
        )
        plot.setXRange(self.plot_x_min, self.plot_x_max, padding=0)
        plot.setYRange(y_min, y_max, padding=0)

    def _configure_spectrum_plot_interaction(self) -> None:
        if self.p2 is None:
            return
        self.p2.setMouseEnabled(x=True, y=False)
        sig_x_range_changed = getattr(self.p2, "sigXRangeChanged", None)
        if sig_x_range_changed is not None:
            sig_x_range_changed.connect(
                lambda _plot, x_range: self.update_spectrum_y_range_for_visible_x(x_range)
            )
        else:
            self.p2.sigRangeChanged.connect(
                lambda _plot, view_range: self.update_spectrum_y_range_for_visible_x(view_range[0])
            )

    def update_spectrum_y_range_for_visible_x(self, x_range=None) -> None:
        if self.p2 is None or self._updating_spectrum_y_range:
            return
        if x_range is None:
            x_range = self.p2.viewRange()[0]
        self._set_spectrum_y_range_for_x_range(float(x_range[0]), float(x_range[1]))

    def _set_spectrum_y_range_for_x_range(
        self,
        x_left: float,
        x_right: float,
        include_y: float | None = None,
    ) -> None:
        if self.p2 is None or self.current_plot_axis_x.size == 0 or self.current_plot_y.size == 0:
            return
        if not (np.isfinite(x_left) and np.isfinite(x_right)):
            return
        if x_right < x_left:
            x_left, x_right = x_right, x_left

        start = int(np.searchsorted(self.current_plot_axis_x, x_left, side="left"))
        end = int(np.searchsorted(self.current_plot_axis_x, x_right, side="right"))
        start = max(0, min(start, self.current_plot_y.size - 1))
        end = max(start + 1, min(end, self.current_plot_y.size))
        segment_y = self.current_plot_y[start:end]
        segment_y = segment_y[np.isfinite(segment_y)]
        if segment_y.size == 0:
            return

        y_min = float(np.nanmin(segment_y))
        y_max = float(np.nanmax(segment_y))
        if include_y is not None and np.isfinite(include_y):
            y_max = max(y_max, float(include_y))
        y_span = max(1.0, y_max - y_min)
        lower = y_min - y_span * 0.08
        upper = y_max + y_span * 0.20
        self._updating_spectrum_y_range = True
        try:
            self.p2.setYRange(lower, upper, padding=0)
        finally:
            self._updating_spectrum_y_range = False

    @staticmethod
    def _optimize_curve(curve) -> None:
        for method_name, args, kwargs in (
            ("setClipToView", (True,), {}),
            ("setDownsampling", (), {"auto": True, "method": "peak"}),
        ):
            method = getattr(curve, method_name, None)
            if method is not None:
                try:
                    method(*args, **kwargs)
                except TypeError:
                    pass

    def plot_graph(self, *, trim_start=None):
        """从单个文件绘制图表"""
        try:
            self.clear_widgets()
            file_path = self.lineEdit.text().strip('"')
            if trim_start is None:
                trim_start = 0
            spectrum = read_bl03u_txt(file_path, trim_start=trim_start)
            self._plotted_trim_start = trim_start
            self.current_time_offset = float(spectrum.x[0]) if len(spectrum.x) else 0.0
            self.setup_plots(spectrum.x, spectrum.y, source=("single", file_path))
        except FileNotFoundError as e:
            QMessageBox.warning(self, 'Error', f'无法加载文件: {str(e)}')
        except (OSError, PermissionError) as e:
            QMessageBox.warning(self, 'Error', f'无法读取文件: {str(e)}')
        except ValueError as e:
            QMessageBox.warning(
                self,
                '定标或数据错误',
                f'绘图失败: {str(e)}\n\n若提示横坐标无效，请检查定标参数 (a/b/c) 是否正确设置。',
            )
        except Exception as e:
            QMessageBox.warning(self, 'Error', f'无法加载文件: {str(e)}')

    def plot_graph_sum(self, *, trim_start=None):
        """从文件夹中的多个文件绘制累积图表"""
        try:
            self.clear_widgets()
            folder_path = self.folder_path.text().strip('"')
            if not os.path.exists(folder_path):
                raise FileNotFoundError("文件夹不存在")

            if trim_start is None:
                trim_start = 0
            spectrum = sum_spectra(folder_path, suffixes=(".txt",), trim_start=trim_start)
            self._plotted_trim_start = trim_start
            self.current_time_offset = float(spectrum.x[0]) if len(spectrum.x) else 0.0
            self.setup_plots(spectrum.x, spectrum.y, title="累加质谱图", source=("sum", folder_path))
        except Exception as e:
            QMessageBox.warning(self, 'Warning', str(e))

    def on_gaussian_visibility_toggled(self, checked: bool):
        """切换高斯拟合图时复用当前谱图数据，避免重新读取文件。"""
        if self.current_plot_x.size == 0 or self.current_plot_y.size == 0:
            return

        region = self.selection_region.getRegion() if self.selection_region is not None else None
        view_range = self.p2.viewRange() if self.p2 is not None else None
        x_values = self.current_plot_x.copy()
        y_values = self.current_plot_y.copy()
        title = self.current_plot_title

        try:
            self.clear_plot_area()
            self._draw_spectrum(x_values, y_values, title=title, source=self._plotted_source)
            if region is not None and self.selection_region is not None:
                self.selection_region.setRegion(self._clamp_region_values(*region))
            self._restore_plot_view_range(view_range)
            self.update_plot()
            self.update_region_readout()
            if checked:
                self.update_gaussian_fit()
        except Exception as exc:
            QMessageBox.warning(self, "Warning", f"切换高斯拟合图失败: {exc}")

    def _restore_plot_view_range(self, view_range) -> None:
        if self.p2 is None or not view_range:
            return
        try:
            left, right = self._clamp_region_values(view_range[0][0], view_range[0][1])
            if right > left:
                self.p2.setXRange(left, right, padding=0)
                self.update_spectrum_y_range_for_visible_x((left, right))
        except (TypeError, ValueError, IndexError):
            return

    def update_gaussian_fit(self):
        """准备更新高斯拟合图"""
        if not self.pending_update:
            self.pending_update = True
            self.update_timer.start()

    def update_region_readout(self):
        if self.selection_region is None:
            return
        left, right = self._clamp_region_values(*self.selection_region.getRegion())
        current_left, current_right = self.selection_region.getRegion()
        if (left, right) != (current_left, current_right) and not self._clamping_region:
            self._clamping_region = True
            try:
                self.selection_region.setRegion([left, right])
            finally:
                self._clamping_region = False
        center_axis = (left + right) / 2
        try:
            center_tof = self._axis_x_to_tof(center_axis)
            left_tof, right_tof = self._axis_range_to_tof(left, right)
            center_mz = float(self.current_calibration().tof_to_mz(center_tof))
        except Exception:
            return
        self.label_8.setText(f"{center_tof:.2f}")
        self.label_9.setText(f"{center_mz:.5f}")
        self.label_10.setText(f"{left_tof:.2f}")
        self.label_11.setText(f"{right_tof:.2f}")

    def _clamp_region_values(self, left: float, right: float) -> tuple[float, float]:
        if self.plot_x_min is None or self.plot_x_max is None:
            return float(left), float(right)
        left = max(self.plot_x_min, min(float(left), self.plot_x_max))
        right = max(self.plot_x_min, min(float(right), self.plot_x_max))
        if right < left:
            left, right = right, left
        if right == left:
            right = min(self.plot_x_max, left + 1.0)
            left = max(self.plot_x_min, right - 1.0)
        return left, right

    def _table_float(self, row: int, column: int) -> float | None:
        item = self.peakData.item(row, column)
        if item is None:
            return None
        text = item.text().strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None

    def _peak_row_values(self, row: int) -> tuple[float, float, float] | None:
        time = self._table_float(row, 1)
        mz = self._table_float(row, 2)
        intensity = self._table_float(row, 3)
        if time is None or mz is None or intensity is None:
            return None
        if not (np.isfinite(time) and np.isfinite(mz) and np.isfinite(intensity)):
            return None
        return time, mz, intensity

    def _valid_peak_rows(self) -> list[int]:
        return [row for row in range(self.peakData.rowCount()) if self._peak_row_values(row) is not None]

    def on_peak_selection_changed(self):
        self.focus_selected_peak()
        self.update_peak_navigation_state()
        if self._peak_range_assessments:
            self.update_plot()

    def on_peak_table_item_changed(self, item: QTableWidgetItem):
        if self._updating_peak_table:
            return
        self._mark_peak_table_dirty("当前卡峰范围已修改，尚未保存到项目")
        self.update_plot()
        self.update_peak_navigation_state()

    def _mark_peak_table_dirty(
        self,
        text: str = "当前卡峰范围已修改，尚未保存到项目",
        *,
        require_confirm: bool = True,
        candidate_origin: str | None = None,
        preserve_assessment: bool = False,
    ) -> None:
        if candidate_origin != "workbench_auto":
            self.cancel_auto_find_peaks()
        if not preserve_assessment:
            self._clear_peak_range_assessment_state()
        self._peak_table_dirty = True
        self._peak_table_dirty_requires_confirm = require_confirm
        self._peak_table_state_text = text
        self._peak_candidate_origin = (
            candidate_origin or "workbench_manual"
        )
        self._refresh_peak_table_project_state()

    def _mark_peak_table_project_saved(self, path: str) -> None:
        self._peak_table_dirty = False
        self._peak_table_dirty_requires_confirm = False
        self._published_project_peak_file = path
        self._peak_table_state_text = "已保存为当前项目卡峰范围"
        self._refresh_peak_table_project_state()

    def _refresh_peak_table_project_state(self) -> None:
        label = getattr(self, "peakProjectStateLabel", None)
        if label is not None:
            label.setText(self._peak_table_state_text)
        button = getattr(self, "saveProjectPeaksButton", None)
        if button is not None:
            button.setEnabled(
                bool(self._valid_peak_rows())
                and self.project_settings_manager.has_project_path()
            )

    def update_peak_navigation_state(self):
        if not hasattr(self, "previousPeakButton"):
            return
        rows = self._valid_peak_rows()
        current = self.peakData.currentRow()
        has_current = current in rows
        self.previousPeakButton.setEnabled(
            bool(rows) if not has_current else any(row < current for row in rows)
        )
        self.nextPeakButton.setEnabled(
            bool(rows) if not has_current else any(row > current for row in rows)
        )
        if hasattr(self, "deleteSelectedPeakButton"):
            can_delete = any(
                self._peak_row_values(row) is not None for row in self._selected_peak_rows()
            )
            self.deleteSelectedPeakButton.setEnabled(can_delete)
            if hasattr(self, "deleteSelectedPeakAction"):
                self.deleteSelectedPeakAction.setEnabled(can_delete)
        self._refresh_peak_table_project_state()
        can_update = (
            has_current
            and self.selection_region is not None
            and self.current_plot_y.size > 0
        )
        self.updatePeakRangeButton.setEnabled(can_update)
        if hasattr(self, "updatePeakRangeAction"):
            self.updatePeakRangeAction.setEnabled(can_update)

    def _select_peak_row(self, row: int) -> None:
        if row < 0 or row >= self.peakData.rowCount():
            return
        self.peakData.setCurrentCell(row, 0)
        self.peakData.selectRow(row)
        item = self.peakData.item(row, 0)
        if item is not None:
            self.peakData.scrollToItem(
                item,
                QtWidgets.QAbstractItemView.ScrollHint.PositionAtCenter,
            )
        self.update_peak_navigation_state()

    def select_previous_peak(self):
        rows = self._valid_peak_rows()
        current = self.peakData.currentRow()
        if current not in rows and rows:
            self._select_peak_row(rows[-1])
            return
        previous_rows = [row for row in rows if row < current]
        if previous_rows:
            self._select_peak_row(previous_rows[-1])

    def select_next_peak(self):
        rows = self._valid_peak_rows()
        current = self.peakData.currentRow()
        if current not in rows and rows:
            self._select_peak_row(rows[0])
            return
        next_rows = [row for row in rows if row > current]
        if next_rows:
            self._select_peak_row(next_rows[0])

    def _set_peak_table_row(self, row: int, peak_data: dict) -> None:
        self.peakData.setItem(row, 0, QTableWidgetItem(str(peak_data["species"])))
        self.peakData.setItem(row, 1, QTableWidgetItem(f"{float(peak_data['time']):.2f}"))
        self.peakData.setItem(row, 2, QTableWidgetItem(f"{float(peak_data['mz']):.2f}"))
        self.peakData.setItem(row, 3, QTableWidgetItem(f"{float(peak_data['intensity']):.2f}"))
        self.peakData.setItem(row, 4, QTableWidgetItem(f"{float(peak_data['left']):.2f}"))
        self.peakData.setItem(row, 5, QTableWidgetItem(f"{float(peak_data['right']):.2f}"))

    def _peak_row_is_empty(self, row: int) -> bool:
        for column in range(self.peakData.columnCount()):
            item = self.peakData.item(row, column)
            if item is not None and item.text().strip():
                return False
        return True

    def _peak_row_data(self, row: int) -> dict | None:
        values = self._peak_row_values(row)
        if values is None:
            return None

        time, mz, intensity = values
        species_item = self.peakData.item(row, 0)
        species = species_item.text().strip() if species_item and species_item.text().strip() else "Unknown"
        left = self._table_float(row, 4)
        right = self._table_float(row, 5)
        return {
            "species": species,
            "time": time,
            "mz": mz,
            "intensity": intensity,
            "left": time if left is None else left,
            "right": time if right is None else right,
        }

    def _set_peak_table_text_row(self, row: int, values: list[str]) -> None:
        for column, value in enumerate(values[: self.peakData.columnCount()]):
            if value:
                self.peakData.setItem(row, column, QTableWidgetItem(value))

    def _insert_peak_data_sorted(self, peak_data: dict) -> int:
        entries = []
        trailing_rows = []
        for row in range(self.peakData.rowCount()):
            row_data = self._peak_row_data(row)
            if row_data is not None:
                entries.append((False, row_data))
            elif not self._peak_row_is_empty(row):
                trailing_rows.append([
                    self.peakData.item(row, column).text() if self.peakData.item(row, column) else ""
                    for column in range(self.peakData.columnCount())
                ])

        entries.append((True, peak_data))
        entries.sort(key=lambda entry: (float(entry[1]["mz"]), float(entry[1]["time"])))

        self.peakData.setUpdatesEnabled(False)
        self.peakData.setRowCount(0)
        insert_row = 0
        for is_new, row_data in entries:
            row = self.peakData.rowCount()
            self.peakData.insertRow(row)
            self._set_peak_table_row(row, row_data)
            if is_new:
                insert_row = row

        for values in trailing_rows:
            row = self.peakData.rowCount()
            self.peakData.insertRow(row)
            self._set_peak_table_text_row(row, values)

        self.peakData.setUpdatesEnabled(True)
        return insert_row

    def _peak_from_current_region(self):
        if self.selection_region is None or self.current_plot_y.size == 0:
            return None
        min_x, max_x = self._clamp_region_values(*self.selection_region.getRegion())
        left_tof, right_tof = self._axis_range_to_tof(min_x, max_x)
        left_idx, right_idx = self._tof_bounds_to_indices(left_tof, right_tof)
        return core_add_manual_peak(
            self.current_plot_y,
            left_idx,
            right_idx,
            calibration=self.current_calibration(),
            time_offset=self.current_time_offset,
        )

    def update_current_peak_range_from_region(self):
        row = self.peakData.currentRow()
        if row < 0 or self._peak_row_values(row) is None:
            QMessageBox.warning(self, "提示", "请先在卡峰范围表中选择一个峰。")
            return

        peak = self._peak_from_current_region()
        if peak is None:
            QMessageBox.warning(self, "提示", "当前框选范围无效，无法更新卡峰范围。")
            return

        species_item = self.peakData.item(row, 0)
        species = species_item.text() if species_item and species_item.text().strip() else peak.species
        peak_data = {
            "species": species,
            "time": peak.time,
            "mz": peak.mz,
            "intensity": peak.intensity,
            "left": peak.left_bound + self.current_time_offset,
            "right": peak.right_bound + self.current_time_offset,
        }
        new_row = self.update_peak_in_table(row, peak_data)
        self._select_peak_row(new_row)
        self.update_plot()
        self.update_region_readout()
        if self.p1 is not None and self.checkBox_show_gaussian.isChecked():
            self.update_gaussian_fit()
        self._mark_peak_table_dirty()
        self.statusbar.showMessage("已根据当前框选范围更新当前峰", 3000)

    def focus_selected_peak(self):
        """根据右侧峰表当前行，将主图定位到对应峰位。"""
        if self._updating_peak_table or self.p2 is None or self.selection_region is None:
            return
        row = self.peakData.currentRow()
        if row < 0:
            return

        peak_time = self._table_float(row, 1)
        peak_intensity = self._table_float(row, 3)
        left = self._table_float(row, 4)
        right = self._table_float(row, 5)
        if peak_time is None or not np.isfinite(peak_time):
            return

        fallback_half_width = self._default_peak_half_width()
        if left is None or right is None or not np.isfinite(left) or not np.isfinite(right) or left == right:
            left = peak_time - fallback_half_width
            right = peak_time + fallback_half_width

        left, right = self._clamp_tof_range(left, right)
        self.selection_region.setRegion(self._tof_range_to_axis_range(left, right))
        self.update_region_readout()
        self._center_plot_on_peak(peak_time, peak_intensity, left, right)
        if self.p1 is not None and self.checkBox_show_gaussian.isChecked():
            self.update_gaussian_fit()

    def _plot_x_range(self) -> float:
        if self.plot_x_min is None or self.plot_x_max is None:
            return 1.0
        return max(1e-9, self.plot_x_max - self.plot_x_min)

    def _tof_x_range(self) -> float:
        if self.current_plot_x.size == 0:
            return 1.0
        return max(1.0, float(np.nanmax(self.current_plot_x) - np.nanmin(self.current_plot_x)))

    def _default_peak_half_width(self) -> float:
        return max(2.0, self._tof_x_range() * 0.0025)

    def _clamp_tof_range(self, left: float, right: float) -> tuple[float, float]:
        if self.current_plot_x.size == 0:
            return float(left), float(right)
        tof_min = float(np.nanmin(self.current_plot_x))
        tof_max = float(np.nanmax(self.current_plot_x))
        left = max(tof_min, min(float(left), tof_max))
        right = max(tof_min, min(float(right), tof_max))
        if right < left:
            left, right = right, left
        if right == left:
            right = min(tof_max, left + 1.0)
            left = max(tof_min, right - 1.0)
        return left, right

    def _center_plot_on_peak(
        self,
        peak_time: float,
        peak_intensity: float | None,
        left: float,
        right: float,
    ) -> None:
        if self.p2 is None or self.plot_x_min is None or self.plot_x_max is None:
            return

        full_range = self._plot_x_range()
        left_axis, right_axis = self._tof_range_to_axis_range(left, right)
        peak_axis = float(self._tof_to_axis_x(peak_time))
        selected_width = max(1e-9, abs(right_axis - left_axis))
        minimum_view_width = 0.05 if self.x_axis_mode == "mz" else 10.0
        view_width = min(full_range, max(selected_width * 6, full_range * 0.02, minimum_view_width))
        center = max(self.plot_x_min, min(peak_axis, self.plot_x_max))
        x_left = center - view_width / 2
        x_right = center + view_width / 2
        if x_left < self.plot_x_min:
            x_right += self.plot_x_min - x_left
            x_left = self.plot_x_min
        if x_right > self.plot_x_max:
            x_left -= x_right - self.plot_x_max
            x_right = self.plot_x_max
        x_left = max(self.plot_x_min, x_left)
        x_right = min(self.plot_x_max, x_right)
        if x_right > x_left:
            self.p2.setXRange(x_left, x_right, padding=0)
            self._set_spectrum_y_range_for_peak_focus(peak_time, peak_intensity, left, right)

    def _set_spectrum_y_range_for_peak_focus(
        self,
        peak_time: float,
        peak_intensity: float | None,
        left: float,
        right: float,
    ) -> None:
        """Scale Y for reviewing the selected peak, not the whole visible window."""
        if self.p2 is None or self.current_plot_y.size == 0:
            return
        try:
            left, right = self._clamp_tof_range(left, right)
            left_idx, right_idx = self._tof_bounds_to_indices(left, right)
        except Exception:
            fallback = self._default_peak_half_width()
            left_idx, right_idx = self._tof_bounds_to_indices(
                peak_time - fallback,
                peak_time + fallback,
            )

        segment_y = self.current_plot_y[left_idx : right_idx + 1]
        segment_y = segment_y[np.isfinite(segment_y)]
        if segment_y.size == 0:
            return

        y_min = float(np.nanmin(segment_y))
        y_max = float(np.nanmax(segment_y))
        if peak_intensity is not None and np.isfinite(peak_intensity):
            y_max = max(y_max, float(peak_intensity))
        y_span = max(1.0, y_max - y_min)
        lower = y_min - y_span * 0.15
        upper = y_max + y_span * 0.35

        self._updating_spectrum_y_range = True
        try:
            self.p2.setYRange(lower, upper, padding=0)
        finally:
            self._updating_spectrum_y_range = False

    def on_update_timeout(self):
        """实际执行更新高斯拟合图"""
        self.update_timer.stop()
        self.pending_update = False

        if self.selection_region and self.p1 and self.p2 and self.current_plot_x.size:
            try:
                region_left, region_right = self._clamp_region_values(*self.selection_region.getRegion())
                minX, maxX = self._axis_range_to_tof(region_left, region_right)
                x_start = int(np.searchsorted(self.current_plot_x, minX, side="left"))
                x_end = int(np.searchsorted(self.current_plot_x, maxX, side="right"))
                x_start = max(0, min(x_start, self.current_plot_x.size))
                x_end = max(x_start, min(x_end, self.current_plot_x.size))
                x_data = self.current_plot_x[x_start:x_end]
                y_data = self.current_plot_y[x_start:x_end]

                if len(x_data) != len(y_data):
                    logger.warning("Gaussian fit skipped because x/y data lengths differ")
                    return

                if len(x_data) < 3 or len(y_data) < 3:
                    logger.warning("Gaussian fit skipped because selected region has too few points")
                    return

                # 数据预处理：移除基线
                baseline = np.min(y_data)
                y_data = y_data - baseline
                if np.sum(y_data) <= 0:
                    return

                # 提供更合理的初始猜测值
                max_y = np.max(y_data)
                mean_x = np.sum(x_data * y_data) / np.sum(y_data)  # 加权平均作为中心点
                sigma_guess = (maxX - minX) / 4  # 使用区域宽度的1/4作为初始sigma
                initial_guess = [mean_x, sigma_guess, max_y]

                # 设置更宽松的参数边界
                bounds = (
                    [min(x_data), 0.1, 0],  # 下界
                    [max(x_data), (maxX - minX) / 2, max_y * 2]  # 上界
                )

                # 使用更稳健的拟合方法
                popt, pcov = curve_fit(
                    self.func_gaosi, 
                    x_data, 
                    y_data, 
                    p0=initial_guess, 
                    bounds=bounds, 
                    maxfev=10000,  # 增加最大迭代次数
                    method='trf'  # 使用更稳健的拟合方法
                )

                readout_labels = (self.label_8, self.label_9, self.label_10, self.label_11)
                if any(label is None for label in readout_labels):
                    return
                self.label_8.setText(str(round(popt[0], 2)))  # 使用拟合得到的中心点
                self.label_9.setText(f"{float(self.current_calibration().tof_to_mz(popt[0])):.5f}")
                self.label_10.setText(str(round(minX, 2)))
                self.label_11.setText(str(round(maxX, 2)))

                self.p1.clear()
                x_interp = np.linspace(x_data[0], x_data[-1], 1000)
                y_fit = self.func_gaosi(x_interp, *popt) + baseline  # 添加回基线
                x_interp_axis = self._tof_to_axis_x(x_interp)
                plot_theme = get_plot_theme()
                self.p1.plot(x_interp_axis, y_fit, pen=mkPen(plot_theme.fit_curve, width=2), name='拟合图')
                self.p1.setXRange(region_left, region_right, padding=0)
                y_min = float(np.nanmin(y_fit))
                y_max = float(np.nanmax(y_fit))
                y_span = max(1.0, y_max - y_min)
                self.p1.setYRange(y_min - y_span * 0.08, y_max + y_span * 0.20, padding=0)

            except Exception:
                logger.exception("Gaussian fit failed")

    @staticmethod
    def func_gaosi(x, miu, sigma, amplitude):
        """高斯函数"""
        return amplitude * np.exp(-(x - miu)**2 / (2 * sigma**2))

    # 读取表格2数据
    def read_table_data(self):
        table = self.findChild(QTableWidget, "peakData")
        data = {
            'Species': [],
            '飞行时间': [],
            '质量数 (m/z)': [],
            '强度': [],
            '左边界': [],
            '右边界': []
        }

        for row in range(table.rowCount()):
            # 检查该行是否有任何数据
            has_data = False
            for col in range(table.columnCount()):
                item = table.item(row, col)
                if item and item.text().strip():
                    has_data = True
                    break
            
            if not has_data:
                continue

            # 读取每一列的数据
            for col, key in enumerate(data):
                item = table.item(row, col)
                value = item.text().strip() if item and item.text().strip() else ""
                
                # 根据列名进行数据类型转换
                if col in [1, 2, 3, 4, 5]:  # 数值类型的列
                    try:
                        value = float(value) if value else 0.0
                    except ValueError:
                        value = 0.0
                
                data[key].append(value)

        df = pd.DataFrame(data)
        return df

    def _on_calibration_table_changed(self, item=None) -> None:
        if self._updating_calibration_table:
            return
        if item is not None and item.row() == self.region.rowCount() - 1:
            tof_item = self.region.item(item.row(), 0)
            mz_item = self.region.item(item.row(), 1)
            tof_text = tof_item.text().strip() if tof_item is not None else ""
            mz_text = mz_item.text().strip() if mz_item is not None else ""
            if tof_text and mz_text:
                self._append_calibration_blank_row()
        self._set_calibration_candidate(None)

    def _append_calibration_blank_row(self) -> int:
        self._updating_calibration_table = True
        try:
            row = self.region.rowCount()
            self.region.insertRow(row)
            self.region.setItem(row, 0, QTableWidgetItem(""))
            self.region.setItem(row, 1, QTableWidgetItem(""))
            return row
        finally:
            self._updating_calibration_table = False

    def _ensure_calibration_trailing_blank_row(self) -> int:
        if self.region.rowCount() == 0:
            return self._append_calibration_blank_row()
        last_row = self.region.rowCount() - 1
        texts = []
        for column in range(2):
            item = self.region.item(last_row, column)
            texts.append(item.text().strip() if item is not None else "")
        if any(texts):
            return self._append_calibration_blank_row()
        for column in range(2):
            if self.region.item(last_row, column) is None:
                self.region.setItem(last_row, column, QTableWidgetItem(""))
        return last_row

    def _set_calibration_candidate(self, candidate: dict | None) -> None:
        self._calibration_candidate = candidate
        self._refresh_calibration_candidate_actions()

    def _refresh_calibration_candidate_actions(self) -> None:
        candidate_ready = self._calibration_candidate is not None
        custom_scope = (
            getattr(self, "spectrum_source_scope", "custom") == "custom"
        )
        has_project = False
        try:
            from bl03u_masstool.core.project_settings import ProjectSettingsManager

            has_project = ProjectSettingsManager().has_project_path()
        except Exception:
            pass
        if hasattr(self, "calibrationApplyMenuButton"):
            self.calibrationApplyMenuButton.setEnabled(candidate_ready)
        if hasattr(self, "applyCalibrationToTemporaryAction"):
            self.applyCalibrationToTemporaryAction.setEnabled(
                candidate_ready and custom_scope
            )
        if hasattr(self, "applyCalibrationToProjectAction"):
            self.applyCalibrationToProjectAction.setEnabled(
                candidate_ready and has_project
            )

    def add_calibration_row(self) -> None:
        """Insert an editable row before the trailing spreadsheet row."""
        trailing_row = self._ensure_calibration_trailing_blank_row()
        current_row = self.region.currentRow()
        row = (
            current_row + 1
            if 0 <= current_row < trailing_row
            else trailing_row
        )
        self._updating_calibration_table = True
        try:
            self.region.insertRow(row)
            self.region.setItem(row, 0, QTableWidgetItem(""))
            self.region.setItem(row, 1, QTableWidgetItem(""))
        finally:
            self._updating_calibration_table = False
        self.region.setCurrentCell(row, 0)
        self.region.scrollToItem(self.region.item(row, 0))
        self._set_calibration_candidate(None)

    def show_calibration_context_menu(self, position) -> None:
        row = self.region.rowAt(position.y())
        if row >= 0 and not self.region.selectionModel().isRowSelected(
            row,
            QtCore.QModelIndex(),
        ):
            self.region.selectRow(row)
        menu = QMenu(self.region)
        insert_action = menu.addAction("插入空白行")
        from_region_action = menu.addAction("从当前框选添加")
        paste_action = menu.addAction("粘贴定标点")
        menu.addSeparator()
        delete_action = menu.addAction("删除选中")
        delete_action.setEnabled(bool(self.region.selectionModel().selectedRows()))
        action = menu.exec(self.region.viewport().mapToGlobal(position))
        if action == insert_action:
            self.add_calibration_row()
        elif action == from_region_action:
            self.add_calibration_point_from_region()
        elif action == paste_action:
            self.paste_calibration_points()
        elif action == delete_action:
            self.delete_selected_calibration_points()

    @staticmethod
    def _parse_calibration_clipboard(text: str) -> list[tuple[float, float]]:
        points: list[tuple[float, float]] = []
        for line_number, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            if "\t" in line:
                fields = [field.strip() for field in line.split("\t")]
            elif "," in line:
                fields = [field.strip() for field in line.split(",")]
            else:
                fields = line.split()
            fields = [field for field in fields if field]
            if len(fields) != 2:
                raise ValueError(
                    f"剪贴板第 {line_number} 行必须恰好包含 Peak/TOF 和 M/Z 两列。"
                )
            try:
                tof, mz = (float(fields[0]), float(fields[1]))
            except ValueError as exc:
                raise ValueError(f"剪贴板第 {line_number} 行包含无效数字。") from exc
            if not (np.isfinite(tof) and np.isfinite(mz) and tof > 0 and mz > 0):
                raise ValueError(
                    f"剪贴板第 {line_number} 行必须包含大于 0 的有限数值。"
                )
            points.append((tof, mz))
        if not points:
            raise ValueError("剪贴板中没有可用的两列定标数据。")
        return points

    def paste_calibration_points(self) -> None:
        try:
            points = self._parse_calibration_clipboard(
                QtWidgets.QApplication.clipboard().text()
            )
        except ValueError as exc:
            QMessageBox.warning(self, "粘贴定标点", str(exc))
            return

        trailing_row = self._ensure_calibration_trailing_blank_row()
        start_row = self.region.currentRow()
        if start_row < 0:
            start_row = trailing_row
        required_rows = start_row + len(points) + 1
        self._updating_calibration_table = True
        self.region.setUpdatesEnabled(False)
        try:
            while self.region.rowCount() < required_rows:
                row = self.region.rowCount()
                self.region.insertRow(row)
                self.region.setItem(row, 0, QTableWidgetItem(""))
                self.region.setItem(row, 1, QTableWidgetItem(""))
            for offset, (tof, mz) in enumerate(points):
                row = start_row + offset
                self.region.setItem(row, 0, QTableWidgetItem(f"{tof:g}"))
                self.region.setItem(row, 1, QTableWidgetItem(f"{mz:g}"))
        finally:
            self.region.setUpdatesEnabled(True)
            self._updating_calibration_table = False
        self._ensure_calibration_trailing_blank_row()
        final_row = start_row + len(points) - 1
        self.region.selectRow(final_row)
        self.region.scrollToItem(self.region.item(final_row, 0))
        self._set_calibration_candidate(None)
        self.statusbar.showMessage(f"已粘贴 {len(points)} 个定标点", 3000)

    def _insert_calibration_point(self, tof: float, mz: float) -> int:
        entries = self._calibration_points_from_table()
        entries.append((float(tof), float(mz)))
        entries.sort(key=lambda item: (item[0], item[1]))
        self._set_calibration_points_table(entries)
        target_row = next(
            (
                row
                for row, values in enumerate(entries)
                if np.isclose(values[0], tof) and np.isclose(values[1], mz)
            ),
            len(entries) - 1,
        )
        self.region.selectRow(target_row)
        self.region.scrollToItem(self.region.item(target_row, 0))
        self._set_calibration_candidate(None)
        return target_row

    def add_calibration_point_from_region_if_active(self) -> None:
        if self.peakResult.currentWidget() is self.tab:
            self.add_calibration_point_from_region()

    def add_calibration_point_from_region(self) -> None:
        """Add the strongest TOF peak in the current selection as a reference."""
        if (
            self.selection_region is None
            or self.current_plot_x.size == 0
            or self.current_plot_y.size == 0
        ):
            QMessageBox.information(self, "添加定标点", "请先加载谱图并框选标准峰。")
            return
        try:
            axis_left, axis_right = self._clamp_region_values(
                *self.selection_region.getRegion()
            )
            left_tof, right_tof = self._axis_range_to_tof(axis_left, axis_right)
            start = int(np.searchsorted(self.current_plot_x, left_tof, side="left"))
            end = int(np.searchsorted(self.current_plot_x, right_tof, side="right"))
            start = max(0, min(start, self.current_plot_y.size))
            end = max(start, min(end, self.current_plot_y.size))
            if end <= start:
                raise ValueError("当前框选范围内没有有效数据")
            segment = self.current_plot_y[start:end]
            finite = np.isfinite(segment)
            if not np.any(finite):
                raise ValueError("当前框选范围内没有有效峰")
            finite_indices = np.flatnonzero(finite)
            local_index = int(finite_indices[np.argmax(segment[finite])])
            peak_tof = float(self.current_plot_x[start + local_index])
        except Exception as exc:
            QMessageBox.warning(self, "添加定标点", str(exc))
            return

        mz_text, accepted = QtWidgets.QInputDialog.getText(
            self,
            "添加定标点",
            f"检测到 Peak/TOF = {peak_tof:.8g}\n请输入该标准峰的已知 M/Z：",
        )
        if not accepted:
            return
        try:
            mz = float(mz_text.strip())
            if not np.isfinite(mz) or mz <= 0:
                raise ValueError
        except (TypeError, ValueError):
            QMessageBox.warning(self, "添加定标点", "M/Z 必须是大于 0 的有效数字。")
            return
        try:
            self._insert_calibration_point(peak_tof, mz)
        except ValueError as exc:
            QMessageBox.warning(self, "添加定标点", str(exc))

    def delete_selected_calibration_points(self) -> None:
        selected_rows = {
            index.row()
            for index in self.region.selectionModel().selectedRows()
            if 0 <= index.row() < self.region.rowCount()
        }
        current_row = self.region.currentRow()
        if not selected_rows and 0 <= current_row < self.region.rowCount():
            selected_rows.add(current_row)
        rows = {
            row
            for row in selected_rows
            if any(
                (
                    self.region.item(row, column).text().strip()
                    if self.region.item(row, column) is not None
                    else ""
                )
                for column in range(2)
            )
        }
        if not rows:
            return
        count = len(rows)
        reply = QMessageBox.question(
            self,
            "删除定标点",
            f"确定删除选中的 {count} 个定标点吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._updating_calibration_table = True
        try:
            for row in sorted(rows, reverse=True):
                self.region.removeRow(row)
        finally:
            self._updating_calibration_table = False
        self._ensure_calibration_trailing_blank_row()
        self._set_calibration_candidate(None)
        self.statusbar.showMessage(f"已删除 {count} 个定标点", 3000)

    def _calibration_points_from_table(
        self,
        *,
        require_minimum: bool = False,
    ) -> list[tuple[float, float]]:
        points: list[tuple[float, float]] = []
        for row in range(self.region.rowCount()):
            tof_item = self.region.item(row, 0)
            mz_item = self.region.item(row, 1)
            tof_text = tof_item.text().strip() if tof_item is not None else ""
            mz_text = mz_item.text().strip() if mz_item is not None else ""
            if not tof_text and not mz_text:
                continue
            if not tof_text or not mz_text:
                raise ValueError(f"第 {row + 1} 行必须同时填写 Peak/TOF 和 M/Z。")
            try:
                tof = float(tof_text)
                mz = float(mz_text)
            except ValueError as exc:
                raise ValueError(f"第 {row + 1} 行包含无效数字。") from exc
            if not (np.isfinite(tof) and np.isfinite(mz) and tof > 0 and mz > 0):
                raise ValueError(f"第 {row + 1} 行必须填写大于 0 的有限数值。")
            points.append((tof, mz))

        tof_values = [tof for tof, _ in points]
        if len(tof_values) != len(set(tof_values)):
            raise ValueError("Peak/TOF 不能重复，请检查定标点。")
        if require_minimum and len(points) < 3:
            raise ValueError("二次拟合至少需要 3 个有效定标点。")
        return points

    # 读取表格2数据
    def read_table_data_1(self):
        points = self._calibration_points_from_table()
        return pd.DataFrame(points, columns=["time", "mass"])

        # print(df)

    def calculate(self):
        """Fit a calibration candidate without changing any saved parameters."""
        try:
            points = self._calibration_points_from_table(require_minimum=True)
            from bl03u_masstool.core.calibration import (
                fit_quadratic_calibration,
                score_quadratic_calibration,
            )

            calibration = fit_quadratic_calibration(points)
            r2 = score_quadratic_calibration(points, calibration)

            result_text = (
                f"m/z = {calibration.c:.8g} + {calibration.b:.8g}×TOF + {calibration.a:.8g}×TOF²\n"
                f"R² = {r2:.6f} · 尚未应用"
            )
            self.label_4.setText(result_text)
            self._set_calibration_candidate(
                {
                    "calibration": calibration,
                    "points": list(points),
                    "r2": float(r2),
                }
            )
            self.statusbar.showMessage(
                f"定标拟合完成（R²={r2:.6f}），请选择“应用结果”",
                6000,
            )
        except ValueError as exc:
            self._set_calibration_candidate(None)
            QMessageBox.warning(self, "定标点无效", str(exc))
        except Exception as e:
            logger.exception("Failed to calculate calibration parameters")
            QMessageBox.critical(self, "错误", f"计算定标参数时发生错误：{str(e)}")

    def _calibration_candidate_values(
        self,
    ) -> tuple[Calibration, list[tuple[float, float]], float] | None:
        candidate = self._calibration_candidate
        if candidate is None:
            QMessageBox.information(self, "应用定标结果", "请先计算定标。")
            return None
        return (
            candidate["calibration"],
            list(candidate["points"]),
            float(candidate["r2"]),
        )

    def _mark_calibration_candidate_applied(self, target: str, r2: float) -> None:
        calibration = self._calibration_candidate["calibration"]
        self.label_4.setText(
            f"m/z = {calibration.c:.8g} + {calibration.b:.8g}×TOF + "
            f"{calibration.a:.8g}×TOF²\nR² = {r2:.6f} · {target}"
        )
        self.statusbar.showMessage(f"定标结果已{target}", 5000)

    def apply_calibration_candidate_to_temporary(self) -> None:
        values = self._calibration_candidate_values()
        if values is None:
            return
        if getattr(self, "spectrum_source_scope", "custom") != "custom":
            QMessageBox.information(
                self,
                "应用定标结果",
                "请先切换到“临时数据”，再应用到当前临时分析。",
            )
            return
        calibration, points, r2 = values
        settings, _ = self._ensure_temporary_spectrum_settings()
        settings.cal_a = calibration.a
        settings.cal_b = calibration.b
        settings.cal_c = calibration.c
        settings.calibration_points = [
            {"tof": float(tof), "mz": float(mz)}
            for tof, mz in points
        ]
        self._activate_spectrum_calibration(calibration, points)
        self._mark_calibration_candidate_applied("应用到临时分析", r2)

    def apply_calibration_candidate_to_project(self) -> None:
        values = self._calibration_candidate_values()
        if values is None:
            return
        calibration, points, r2 = values
        try:
            self._persist_project_calibration(calibration, points)
        except Exception as exc:
            logger.exception("Failed to save calibration candidate to project")
            QMessageBox.warning(self, "更新项目定标失败", str(exc))
            return
        if getattr(self, "spectrum_source_scope", "custom") == "custom":
            settings, _ = self._ensure_temporary_spectrum_settings()
            settings.cal_a = calibration.a
            settings.cal_b = calibration.b
            settings.cal_c = calibration.c
            settings.calibration_points = [
                {"tof": float(tof), "mz": float(mz)}
                for tof, mz in points
            ]
        self._activate_spectrum_calibration(calibration, points)
        self._mark_calibration_candidate_applied("更新到项目参数", r2)

    def transfer(self):
        time = self.findChild(QLineEdit, "lineEdit_2")
        t = float(time.text())
        m = self.current_calibration().tof_to_mz(t)
        lineEdit = self.findChild(QLineEdit, "lineEdit_3")  # 找到名为lineEdit_7的QLineEdit对象
        lineEdit.setText(str(m))  # 将值设置为QLineEdit的文本内容

    def save(self):
        try:
            df = self.read_table_data()
            if df.empty:
                QMessageBox.warning(self, "警告", "没有数据可以保存！")
                return
                
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "保存文件",
                str(ensure_output_dir("exports", "peak_ranges") / "peak_ranges.csv"),
                "CSV Files (*.csv);;Excel Files (*.xlsx);;All Files (*.*)"
            )
            
            if file_path:
                if self._peak_table_coordinates == "file_tof" and self.current_plot_x.size:
                    common_tof_axis([Spectrum(self.current_plot_x, self.current_plot_y, [])])
                if file_path.endswith('.csv'):
                    df.to_csv(file_path, index=False, encoding='utf-8-sig')
                elif file_path.endswith('.xlsx'):
                    df.to_excel(file_path, index=False)
                else:
                    df.to_csv(file_path, index=False, encoding='utf-8-sig')
                self._write_peak_ranges_manifest(Path(file_path), self._current_spectrum_source_manifest())
                QMessageBox.information(self, "成功", "文件保存成功！")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"保存文件时发生错误：{str(e)}")

    def preview_peak_ranges_from_file(self) -> None:
        """Load external ranges as a workbench-only candidate and assess them."""
        if self.current_plot_x.size == 0 or self.current_plot_y.size == 0:
            QMessageBox.warning(
                self,
                "请先加载谱图",
                "请先打开要检查的单谱或累计谱，再预览卡峰范围文件。",
            )
            return

        if self._valid_peak_rows():
            reply = QMessageBox.question(
                self,
                "预览外部卡峰范围",
                "预览会替换工作台当前表格，但不会修改或激活项目卡峰范围。\n\n是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        path, _ = QFileDialog.getOpenFileName(
            self,
            "预览外部卡峰范围",
            self._dialog_start_dir(self._peak_range_preview_path),
            "Peak Files (*.yaml *.yml *.csv *.xlsx *.xls);;所有文件 (*)",
        )
        if not path:
            return

        try:
            peak_ranges = load_peak_ranges(
                path,
                calibration=self.current_calibration(),
            )
            if not peak_ranges:
                raise ValueError("卡峰文件中没有有效记录。")
            self._show_imported_peak_ranges(peak_ranges, path)
            self._set_peak_range_display_mode("all", persist=False)
            self._refresh_peak_range_assessment()
            self._mark_peak_table_dirty(
                f"正在临时预览：{Path(path).name}；确认后可保存到项目",
                require_confirm=True,
                candidate_origin="imported_preview",
                preserve_assessment=True,
            )
            self.update_plot()
            self.update_peak_navigation_state()
            if self._valid_peak_rows():
                self._select_peak_row(self._valid_peak_rows()[0])
            self.statusbar.showMessage(
                f"已预览并检查 {len(peak_ranges)} 个卡峰范围；项目配置未修改",
                6000,
            )
        except Exception as exc:
            logger.exception("Failed to preview external peak ranges")
            QMessageBox.critical(self, "预览卡峰范围失败", str(exc))

    def _refresh_peak_range_assessment(self) -> None:
        if not self._preview_peak_ranges:
            return
        if self.current_plot_x.size == 0 or self.current_plot_y.size == 0:
            return
        assessments = assess_peak_ranges(
            self._preview_peak_ranges,
            self.current_plot_x,
            self.current_plot_y,
            calibration=self.current_calibration(),
        )
        self._updating_peak_table = True
        try:
            for row, assessment in enumerate(assessments):
                if row >= self.peakData.rowCount():
                    break
                intensity = assessment.peak_intensity or 0.0
                self.peakData.setItem(row, 3, QTableWidgetItem(f"{intensity:.2f}"))
        finally:
            self._updating_peak_table = False
        self._set_peak_range_assessments(assessments)

    def _set_peak_range_assessments(
        self,
        assessments: list[PeakRangeAssessment],
    ) -> None:
        self._peak_range_assessments = list(assessments)
        colors = {
            PeakRangeFitStatus.FIT: QtGui.QColor(220, 252, 231),
            PeakRangeFitStatus.REVIEW: QtGui.QColor(254, 249, 195),
            PeakRangeFitStatus.MISMATCH: QtGui.QColor(254, 226, 226),
            PeakRangeFitStatus.UNAVAILABLE: QtGui.QColor(226, 232, 240),
        }
        labels = {
            PeakRangeFitStatus.FIT: "适用",
            PeakRangeFitStatus.REVIEW: "需复核",
            PeakRangeFitStatus.MISMATCH: "不匹配",
            PeakRangeFitStatus.UNAVAILABLE: "无法评价",
        }
        self._updating_peak_table = True
        try:
            for row, assessment in enumerate(assessments):
                if row >= self.peakData.rowCount():
                    break
                tooltip = f"{labels[assessment.status]}：" + "；".join(assessment.reasons)
                for column in range(self.peakData.columnCount()):
                    item = self.peakData.item(row, column)
                    if item is None:
                        continue
                    item.setBackground(QtGui.QBrush(colors[assessment.status]))
                    item.setToolTip(tooltip)
                    item.setData(
                        QtCore.Qt.ItemDataRole.UserRole,
                        str(assessment.status),
                    )
        finally:
            self._updating_peak_table = False

        counts = {
            status: sum(item.status is status for item in assessments)
            for status in PeakRangeFitStatus
        }
        self.peakRangeAssessmentLabel.setText(
            f"适配检查 · 共 {len(assessments)} 个："
            f"适用 {counts[PeakRangeFitStatus.FIT]}，"
            f"需复核 {counts[PeakRangeFitStatus.REVIEW]}，"
            f"不匹配 {counts[PeakRangeFitStatus.MISMATCH]}，"
            f"无法评价 {counts[PeakRangeFitStatus.UNAVAILABLE]}"
        )
        self.peakRangeAssessmentLabel.setToolTip(
            "图中彩色圆点表示各峰的适配状态；当前选中峰显示完整卡峰范围。"
            + (f"\n来源：{self._peak_range_preview_path}" if self._peak_range_preview_path else "")
        )
        self.peakRangeAssessmentPanel.show()
        self._apply_peak_range_review_filter()

    def _apply_peak_range_review_filter(self) -> None:
        review_only = bool(
            hasattr(self, "peakRangeReviewOnlyCheck")
            and self.peakRangeReviewOnlyCheck.isChecked()
        )
        for row in range(self.peakData.rowCount()):
            hide = (
                review_only
                and row < len(self._peak_range_assessments)
                and self._peak_range_assessments[row].status is PeakRangeFitStatus.FIT
            )
            self.peakData.setRowHidden(row, hide)
        current_row = self.peakData.currentRow()
        if review_only and current_row >= 0 and self.peakData.isRowHidden(current_row):
            for row, assessment in enumerate(self._peak_range_assessments):
                if assessment.status is not PeakRangeFitStatus.FIT:
                    self._select_peak_row(row)
                    break
        if self._peak_range_assessments and self.p2 is not None:
            self.update_plot()

    def _peak_range_display_mode(self) -> str:
        combo = getattr(self, "peakRangeDisplayModeCombo", None)
        if combo is None:
            return "selected"
        mode = str(combo.currentData() or "selected")
        return mode if mode in {"hidden", "selected", "all"} else "selected"

    def _set_peak_range_display_mode(
        self,
        mode: str,
        *,
        persist: bool,
    ) -> None:
        combo = getattr(self, "peakRangeDisplayModeCombo", None)
        if combo is None:
            return
        index = combo.findData(mode)
        if index < 0:
            index = combo.findData("selected")
        combo.blockSignals(True)
        try:
            combo.setCurrentIndex(index)
        finally:
            combo.blockSignals(False)
        if persist:
            self._qsettings.setValue(
                "spectrum/peak_range_display_mode",
                self._peak_range_display_mode(),
            )
        if self._peak_range_assessments and self.p2 is not None:
            self.update_plot()

    def _on_peak_range_display_mode_changed(self) -> None:
        self._qsettings.setValue(
            "spectrum/peak_range_display_mode",
            self._peak_range_display_mode(),
        )
        if self._peak_range_assessments and self.p2 is not None:
            self.update_plot()

    def _clear_peak_range_assessment_state(self) -> None:
        self._remove_peak_range_overlays()
        self._preview_peak_ranges = []
        self._peak_range_preview_path = ""
        self._peak_range_assessments = []
        if hasattr(self, "peakRangeReviewOnlyCheck"):
            self.peakRangeReviewOnlyCheck.blockSignals(True)
            self.peakRangeReviewOnlyCheck.setChecked(False)
            self.peakRangeReviewOnlyCheck.blockSignals(False)
        if hasattr(self, "peakRangeAssessmentPanel"):
            self.peakRangeAssessmentPanel.hide()
        self._updating_peak_table = True
        try:
            for row in range(self.peakData.rowCount()):
                self.peakData.setRowHidden(row, False)
                for column in range(self.peakData.columnCount()):
                    item = self.peakData.item(row, column)
                    if item is None:
                        continue
                    item.setBackground(QtGui.QBrush())
                    item.setToolTip("")
                    item.setData(QtCore.Qt.ItemDataRole.UserRole, None)
        finally:
            self._updating_peak_table = False

    def _remove_peak_range_overlays(self) -> None:
        if self.p2 is not None:
            for item in self._peak_range_overlay_items:
                try:
                    self.p2.removeItem(item)
                except Exception:
                    pass
            if self._peak_range_marker_item is not None:
                try:
                    self.p2.removeItem(self._peak_range_marker_item)
                except Exception:
                    pass
        self._peak_range_overlay_items = []
        self._peak_range_marker_item = None

    def _peak_ranges_export_dataframe(self) -> pd.DataFrame:
        rows = []
        for row in self._valid_peak_rows():
            values = self._peak_row_data(row)
            if values is None:
                continue
            rows.append(
                {
                    "label": values["species"],
                    "peak_index": int(round(float(values["time"]))),
                    "mz": float(values["mz"]),
                    "left_bound": int(round(float(values["left"]))),
                    "right_bound": int(round(float(values["right"]))),
                }
            )
        return pd.DataFrame(rows, columns=["label", "peak_index", "mz", "left_bound", "right_bound"])

    def _current_spectrum_source_manifest(self) -> dict:
        source = getattr(self, "_plotted_source", None)
        if source is not None:
            source_mode, path = source
        elif self.tabWidget.currentIndex() != 0:
            source_mode, path = "sum", self.folder_path.text().strip()
        else:
            source_mode, path = "single", self.lineEdit.text().strip()
        return {
            "scope": getattr(self, "spectrum_source_scope", "custom"),
            "mode": source_mode,
            "path": path,
            "x_axis_mode": self.x_axis_mode,
            "time_offset": float(self.current_time_offset),
            "trim_start": getattr(self, "_plotted_trim_start", 0),
            "calibration": {
                "a": float(self.current_calibration().a),
                "b": float(self.current_calibration().b),
                "c": float(self.current_calibration().c),
            },
            "fingerprint": self._source_fingerprint(path, source_mode),
        }

    def _validated_current_spectrum_source_manifest(self) -> dict:
        if self.current_plot_x.size == 0 or self.current_plot_y.size == 0:
            raise ValueError("请先打开原始谱图，再将卡峰范围保存到项目。")

        common_tof_axis([Spectrum(self.current_plot_x, self.current_plot_y, [])])
        source = self._current_spectrum_source_manifest()
        path_text = str(source.get("path") or "").strip()
        source_mode = str(source.get("mode") or "").strip()
        if not path_text:
            raise ValueError("当前谱图没有可记录的源路径，不能保存为可重开的项目卡峰。")

        path = Path(path_text).expanduser()
        if source_mode == "single" and not path.is_file():
            raise FileNotFoundError(f"当前单谱源文件不存在：{path}")
        if source_mode == "sum" and not path.is_dir():
            raise FileNotFoundError(f"当前累计谱源目录不存在：{path}")
        if source_mode not in {"single", "sum"}:
            raise ValueError(f"未知谱图来源类型：{source_mode}")

        fingerprint = source.get("fingerprint")
        if not isinstance(fingerprint, dict) or not fingerprint.get("exists"):
            raise ValueError("当前谱图源数据无法建立指纹，不能保存为可重开的项目卡峰。")
        return source

    def _source_fingerprint(self, path_text: str, source_mode: str) -> dict:
        path = Path(path_text).expanduser()
        try:
            if source_mode == "single" and path.is_file():
                stat = path.stat()
                return {"exists": True, "kind": "file", "size": stat.st_size, "mtime": stat.st_mtime}
            if source_mode == "sum" and path.is_dir():
                files = sorted(item for item in path.iterdir() if item.is_file() and item.suffix.lower() == ".txt")
                total_size = sum(item.stat().st_size for item in files)
                latest_mtime = max((item.stat().st_mtime for item in files), default=0.0)
                return {
                    "exists": True,
                    "kind": "folder",
                    "file_count": len(files),
                    "total_size": total_size,
                    "latest_mtime": latest_mtime,
                }
        except OSError:
            pass
        return {"exists": False, "kind": source_mode}

    def _manifest_path_for_peak_file(self, peak_file: str | Path) -> Path:
        path = Path(peak_file)
        return path.with_suffix(".manifest.yaml")

    def _peak_ranges_manifest_data(self, peak_file: Path, source: dict) -> dict:
        return {
            "version": 1,
            "peak_file": peak_file.name,
            "peak_coordinates": self._peak_table_coordinates,
            "source": source,
            "created_from": {
                "tool": "spectrum_workbench",
                "state": self._peak_table_state_text,
            },
        }

    def _write_peak_ranges_manifest(self, peak_file: Path, source: dict, manifest_path: Path | None = None) -> Path:
        manifest_path = manifest_path or self._manifest_path_for_peak_file(peak_file)
        manifest = self._peak_ranges_manifest_data(peak_file, source)
        with manifest_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(manifest, handle, allow_unicode=True, sort_keys=False)
        return manifest_path

    def _validate_peak_ranges_artifact(self, peak_file: Path) -> None:
        manifest_path = self._manifest_path_for_peak_file(peak_file)
        if not peak_file.is_file():
            raise FileNotFoundError(f"项目卡峰 CSV 未写入：{peak_file}")
        if not manifest_path.is_file():
            raise FileNotFoundError(f"项目卡峰 manifest 未写入：{manifest_path}")

        ranges = pd.read_csv(peak_file)
        if ranges.empty:
            raise ValueError("项目卡峰 CSV 为空。")
        required_columns = {"label", "peak_index", "mz", "left_bound", "right_bound"}
        missing = required_columns.difference(ranges.columns)
        if missing:
            raise ValueError(f"项目卡峰 CSV 缺少列：{', '.join(sorted(missing))}")

        manifest = self._load_peak_ranges_manifest(peak_file)
        source = manifest.get("source") if isinstance(manifest, dict) else None
        if not isinstance(source, dict):
            raise ValueError("项目卡峰 manifest 缺少谱图来源信息。")
        for key in ("mode", "path", "x_axis_mode", "time_offset", "calibration", "fingerprint"):
            if key not in source:
                raise ValueError(f"项目卡峰 manifest 缺少字段：source.{key}")
        if source.get("mode") not in {"single", "sum"}:
            raise ValueError(f"项目卡峰 manifest 来源类型无效：{source.get('mode')}")
        if not str(source.get("path") or "").strip():
            raise ValueError("项目卡峰 manifest 中谱图路径为空。")
        if manifest.get("peak_file") != peak_file.name:
            raise ValueError(
                f"项目卡峰 manifest 与 CSV 不匹配：{manifest.get('peak_file')} != {peak_file.name}"
            )

    @staticmethod
    def _peak_range_change_summary(candidate: pd.DataFrame, current_path: str) -> str:
        if not current_path:
            return f"首次保存：当前表格包含 {len(candidate)} 个峰。"
        path = Path(current_path).expanduser()
        if path.suffix.lower() != ".csv" or not path.is_file():
            return "当前项目卡峰范围无法直接比较；软件仍会保留原有历史快照。"
        try:
            current = pd.read_csv(path)
            required = {"label", "mz", "left_bound", "right_bound"}
            if not required.issubset(current.columns) or not required.issubset(candidate.columns):
                raise ValueError

            def keyed(frame: pd.DataFrame) -> dict[tuple[str, float], tuple[float, float]]:
                result: dict[tuple[str, float], tuple[float, float]] = {}
                for _index, row in frame.iterrows():
                    key = (str(row["label"]), round(float(row["mz"]), 6))
                    result[key] = (
                        round(float(row["left_bound"]), 6),
                        round(float(row["right_bound"]), 6),
                    )
                return result

            old = keyed(current)
            new = keyed(candidate)
            added = len(new.keys() - old.keys())
            removed = len(old.keys() - new.keys())
            changed = sum(
                old[key] != new[key]
                for key in old.keys() & new.keys()
            )
            unchanged = sum(
                old[key] == new[key]
                for key in old.keys() & new.keys()
            )
            return (
                f"相对当前项目卡峰范围：新增 {added}，删除 {removed}，"
                f"边界修改 {changed}，未变 {unchanged}。"
            )
        except (OSError, TypeError, ValueError):
            return "无法自动比较当前项目卡峰范围；软件仍会保留原有历史快照。"

    def save_peak_ranges_to_project(self):
        """Save the current table as the project's active peak ranges."""
        try:
            df = self._peak_ranges_export_dataframe()
            if df.empty:
                QMessageBox.warning(self, "提示", "没有有效卡峰范围可保存到项目。")
                return

            manager = self.project_settings_manager
            if not manager.has_project_path():
                QMessageBox.warning(self, "提示", "请先在项目管理中创建或打开项目，再保存项目卡峰范围。")
                return

            source = self._validated_current_spectrum_source_manifest()
            ps = manager.snapshot()
            change_summary = self._peak_range_change_summary(
                df,
                ps.manual_peak_file,
            )

            reply = QMessageBox.question(
                self,
                "保存卡峰范围",
                f"{self._peak_table_state_text}\n"
                f"{change_summary}\n\n"
                "保存后，温度扫描、PIE 和摩尔分数分析将使用这份卡峰范围。\n"
                "历史快照由软件自动保留。\n\n"
                "是否保存？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

            ensure_project_structure(ps)
            csv_content = df.to_csv(index=False).encode("utf-8-sig")
            peak_set = create_peak_set(
                project_root(ps),
                content=csv_content,
                extension=".csv",
                label=f"工作台保存 · {len(df)} 个峰",
                origin=self._peak_candidate_origin,
                manifest=self._peak_ranges_manifest_data(Path("pending.csv"), source),
                metadata={
                    "peak_count": int(len(df)),
                    "candidate_state": self._peak_table_state_text,
                },
            )
            output_path = verify_peak_set(project_root(ps), peak_set)
            self._validate_peak_ranges_artifact(output_path)

            ps.active_peak_set_id = peak_set.peak_set_id
            ps.manual_peak_file = str(output_path)
            ps.temp_peak_source = "manual"
            saved = manager.replace_and_save(ps)
            if Path(saved.manual_peak_file).expanduser() != output_path:
                raise RuntimeError(
                    "项目配置保存后没有指向刚写入的项目卡峰文件，"
                    f"当前为：{saved.manual_peak_file}"
                )
            self._sync_project_manual_peak_file_to_ui(saved)
            self._clear_peak_range_assessment_state()
            self._mark_peak_table_project_saved(str(output_path))
            self._preview_peak_ranges = load_peak_ranges(
                output_path,
                calibration=self.current_calibration(),
            )
            self._peak_range_preview_path = str(output_path)
            self._refresh_peak_range_assessment()
            self.update_plot()
            self.statusbar.showMessage(
                f"已保存当前项目卡峰范围：{len(df)} 个峰",
                5000,
            )
        except (FileNotFoundError, ValueError) as e:
            logger.info("Project peak ranges were not saved: %s", e)
            QMessageBox.warning(self, "无法保存项目卡峰范围", str(e))
        except Exception as e:
            logger.exception("Failed to save peak ranges to project")
            QMessageBox.critical(self, "错误", f"保存项目卡峰范围失败：{e}")

    def open_project_peak_ranges(
        self,
        *,
        settings=None,
        prompt_before_replace: bool = True,
        show_feedback: bool = True,
    ) -> bool:
        """Load the project's current peak ranges into the workbench."""
        try:
            ps = settings or self.project_settings_manager.snapshot()
            if not ps.manual_peak_file:
                self._mark_project_without_peak_ranges()
                if show_feedback:
                    QMessageBox.warning(self, "提示", "当前项目尚未保存卡峰范围。")
                return False
            peak_file = resolve_active_peak_file(
                project_root(ps),
                active_peak_set_id=ps.active_peak_set_id,
                configured_peak_file=ps.manual_peak_file,
            )
            if peak_file is None:
                self._mark_project_without_peak_ranges()
                if show_feedback:
                    QMessageBox.warning(self, "提示", "当前项目尚未保存卡峰范围。")
                return False

            if (
                prompt_before_replace
                and self._peak_table_dirty
                and self._peak_table_dirty_requires_confirm
                and self._valid_peak_rows()
            ):
                reply = QMessageBox.question(
                    self,
                    "加载项目卡峰范围",
                    "当前工作台有尚未保存的卡峰修改。\n"
                    "加载项目卡峰范围会替换当前表格。\n\n是否继续？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    return False

            peak_ranges = load_peak_ranges(
                peak_file,
                calibration=ps.to_calibration(),
            )
            if not peak_ranges:
                raise ValueError("项目卡峰文件中没有有效记录。")
            manifest = self._load_peak_ranges_manifest(peak_file)
            self.set_spectrum_source_scope("project", apply_project=False)
            source_loaded = False
            source_message = "当前卡峰范围未关联谱图。"
            if isinstance(manifest.get("source"), dict):
                source_loaded, source_message = self._restore_spectrum_from_peak_manifest(
                    manifest
                )
            self._show_imported_peak_ranges(peak_ranges, peak_file)
            self.update_peak_navigation_state()
            self._mark_peak_table_project_saved(str(peak_file))
            self._refresh_peak_range_assessment()
            self.update_plot()
            if self._valid_peak_rows():
                self._select_peak_row(self._valid_peak_rows()[0])
            if not source_loaded and self.current_plot_x.size == 0:
                self._set_spectrum_empty_message(
                    title="项目卡峰范围已加载",
                    description="请加载谱图后查看和编辑卡峰范围。",
                )
                self._set_spectrum_content_ready(False)

            if show_feedback and source_loaded:
                if source_message:
                    self.statusbar.showMessage(source_message, 6000)
                else:
                    self.statusbar.showMessage("已加载项目卡峰范围并恢复关联谱图", 4000)
            elif show_feedback:
                QMessageBox.warning(
                    self,
                    "谱图未恢复",
                    f"项目卡峰范围已加载，但没有恢复关联谱图。\n{source_message}",
                )
            return True
        except Exception as e:
            logger.exception("Failed to open project peak ranges")
            if show_feedback:
                QMessageBox.critical(self, "错误", f"加载项目卡峰范围失败：{e}")
            elif hasattr(self, "statusbar"):
                self.statusbar.showMessage(f"项目卡峰范围自动加载失败：{e}", 8000)
            return False

    def _mark_project_without_peak_ranges(self) -> None:
        if not self._peak_table_dirty and self._published_project_peak_file:
            self._load_peak_records_into_table([])
            self.update_plot()
            self.update_peak_navigation_state()
        self._published_project_peak_file = ""
        if self._peak_table_dirty:
            self._peak_table_state_text = (
                "当前项目尚无卡峰范围；工作台修改尚未保存"
            )
        else:
            self._peak_table_state_text = "当前项目尚无已保存卡峰范围"
        if self.current_plot_x.size == 0:
            self._set_spectrum_empty_message()
            self._set_spectrum_content_ready(False)
        self._refresh_peak_table_project_state()

    def detach_project_peak_ranges(self) -> None:
        """Detach saved project ranges when leaving a project."""
        if self._peak_table_dirty:
            self._published_project_peak_file = ""
            self._peak_table_state_text = "当前卡峰范围为临时修改，尚未保存到项目"
            self._refresh_peak_table_project_state()
            return
        if self._published_project_peak_file:
            self._load_peak_records_into_table([])
            self.update_plot()
            self.update_peak_navigation_state()
        self._published_project_peak_file = ""
        self._peak_table_dirty = False
        self._peak_table_dirty_requires_confirm = False
        self._peak_table_state_text = "当前卡峰范围尚未保存到项目"
        if self.current_plot_x.size == 0:
            self._set_spectrum_empty_message()
            self._set_spectrum_content_ready(False)
        self._refresh_peak_table_project_state()

    def _load_peak_ranges_manifest(self, peak_file: Path) -> dict:
        manifest_path = self._manifest_path_for_peak_file(peak_file)
        if not manifest_path.exists():
            return {}
        with manifest_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return data if isinstance(data, dict) else {}

    def _restore_spectrum_from_peak_manifest(self, manifest: dict) -> tuple[bool, str]:
        source = manifest.get("source") if isinstance(manifest, dict) else None
        if not isinstance(source, dict):
            return False, "未找到 manifest 或 manifest 中没有谱图来源信息。"
        path_text = str(source.get("path") or "").strip()
        source_mode = str(source.get("mode") or "").strip()
        if not path_text:
            return False, "manifest 中没有谱图路径。"
        path = Path(path_text).expanduser()
        if source_mode == "single":
            if not path.is_file():
                return False, f"单谱文件不存在：{path}"
            self.tabWidget.setCurrentIndex(0)
            self.lineEdit.setText(str(path))
            self.plot_graph(trim_start=source.get("trim_start", 4000))
        elif source_mode == "sum":
            if not path.is_dir():
                return False, f"累计谱目录不存在：{path}"
            self.tabWidget.setCurrentIndex(1)
            self.folder_path.setText(str(path))
            self.plot_graph_sum(trim_start=source.get("trim_start", 4000))
        else:
            return False, f"未知谱图来源类型：{source_mode}"

        axis_mode = source.get("x_axis_mode")
        if axis_mode in {"tof", "mz"} and axis_mode != self.x_axis_mode:
            self.x_axis_mode = axis_mode
            if hasattr(self, "axisModeCombo"):
                index = self.axisModeCombo.findData(axis_mode)
                if index >= 0:
                    self.axisModeCombo.setCurrentIndex(index)
            self.refresh_plot_axis_mode()

        old_fingerprint = source.get("fingerprint")
        if source_mode == "sum" and isinstance(old_fingerprint, dict) and "listing_sha256" in old_fingerprint:
            new_fingerprint = spectrum_folder_fingerprint(path, list_spectrum_files(path, suffixes=(".txt",)))
        else:
            new_fingerprint = self._source_fingerprint(path_text, source_mode)
        if isinstance(old_fingerprint, dict) and old_fingerprint and old_fingerprint != new_fingerprint:
            return True, "谱图已恢复，但源数据指纹与保存时不同，请复核卡峰范围。"
        return True, ""

    def _show_imported_peak_ranges(self, ranges: list[PeakRange], path: str | Path) -> None:
        convention = peak_coordinates(path)
        self._load_peak_records_into_table([asdict(item) for item in ranges])
        self._preview_peak_ranges = list(ranges)
        self._peak_range_preview_path = str(path)
        self._peak_table_coordinates = convention
        self._use_display_coordinates()

    def _use_display_coordinates(self) -> None:
        """Move imported indices to file TOF once the acquisition origin is known."""
        if self._peak_table_coordinates != "array_index" or not self.current_plot_x.size:
            return
        axis = common_tof_axis([Spectrum(self.current_plot_x, self.current_plot_y, [])])
        origin = round(axis[0]) - getattr(self, "_plotted_trim_start", 0)
        self._updating_peak_table = True
        try:
            for row in range(self.peakData.rowCount()):
                for column in (1, 4, 5):
                    value = self._table_float(row, column)
                    if value is not None:
                        self.peakData.item(row, column).setText(f"{value + origin:.2f}")
        finally:
            self._updating_peak_table = False
        self._preview_peak_ranges = [
            replace(item, peak_index=item.peak_index + origin, left_bound=item.left_bound + origin,
                    right_bound=item.right_bound + origin)
            for item in self._preview_peak_ranges
        ]
        self._peak_table_coordinates = "file_tof"

    def _load_peak_records_into_table(self, records: list[dict]) -> None:
        self.cancel_auto_find_peaks()
        self._clear_peak_range_assessment_state()
        self._peak_table_coordinates = "file_tof"
        self._updating_peak_table = True
        try:
            self.peakData.setRowCount(0)
            for record in records:
                row = self.peakData.rowCount()
                self.peakData.insertRow(row)
                peak_data = {
                    "species": str(record.get("label") or record.get("Species") or record.get("species") or "Unknown"),
                    "time": float(record.get("peak_index", record.get("飞行时间", record.get("time", 0.0)))),
                    "mz": float(record.get("mz", record.get("质量数 (m/z)", 0.0))),
                    "intensity": float(record.get("intensity", record.get("强度", 0.0)) or 0.0),
                    "left": float(record.get("left_bound", record.get("左边界", 0.0))),
                    "right": float(record.get("right_bound", record.get("右边界", 0.0))),
                }
                self._set_peak_table_row(row, peak_data)
        finally:
            self._updating_peak_table = False

    def _sync_project_manual_peak_file_to_ui(self, ps) -> None:
        if hasattr(self, "project_manual_peak_edit"):
            self.project_manual_peak_edit.setText(ps.manual_peak_file)
        if hasattr(self, "_refresh_project_peak_sets"):
            self._refresh_project_peak_sets(ps)
        if hasattr(self, "project_function_defaults_widget"):
            try:
                self.project_function_defaults_widget.set_project_settings(ps)
            except Exception:
                logger.debug("Failed to refresh function defaults after publishing peaks", exc_info=True)
        if hasattr(self, "temperature_page"):
            self.temperature_page.set_project_settings(
                ps,
                load_cached_results=False,
            )
        if hasattr(self, "pie_page"):
            self.pie_page.set_project_settings(
                ps,
                load_cached_results=False,
            )
        if hasattr(self, "_invalidate_untraceable_project_curves"):
            self._invalidate_untraceable_project_curves(ps)
        if hasattr(self, "mole_fraction_page"):
            self.mole_fraction_page.set_project_settings(ps)
        if hasattr(self, "refresh_project_datasource_page"):
            self.refresh_project_datasource_page(ps)

    def add_peak(self):
        """添加峰值到表格"""
        try:
            # 获取当前选择区域的范围
            if self.selection_region is None:
                raise ValueError("请先加载谱图并选择卡峰区域")
            minX, maxX = self._clamp_region_values(*self.selection_region.getRegion())
            left_tof, right_tof = self._axis_range_to_tof(minX, maxX)
            left_idx, right_idx = self._tof_bounds_to_indices(left_tof, right_tof)
            peak = core_add_manual_peak(
                self.current_plot_y,
                left_idx,
                right_idx,
                calibration=self.current_calibration(),
                time_offset=self.current_time_offset,
            )
            if peak is None:
                raise ValueError("选择区域无效")
            
            peak_data = {
                "species": peak.species,
                "time": peak.time,
                "mz": peak.mz,
                "intensity": peak.intensity,
                "left": peak.left_bound + self.current_time_offset,
                "right": peak.right_bound + self.current_time_offset,
            }
            self._updating_peak_table = True
            try:
                row = self._insert_peak_data_sorted(peak_data)
            finally:
                self._updating_peak_table = False
            self._select_peak_row(row)
            self.update_plot()
            self._mark_peak_table_dirty()
            
        except Exception as e:
            QMessageBox.warning(self, 'Error', f'添加峰值失败: {str(e)}')

    def auto_find_peaks(self):
        """Start detection for the currently plotted trace."""
        if self._close_waiting_for_workers:
            return
        self.cancel_auto_find_peaks()
        try:
            if self._peak_table_dirty and self._peak_table_dirty_requires_confirm and self._valid_peak_rows():
                reply = QMessageBox.question(
                    self,
                    "替换当前卡峰范围",
                    "自动寻峰会替换当前工作台表格，但不会覆盖项目卡峰范围。\n"
                    "未保存到项目的手动修改会从当前表格中消失。\n\n是否继续？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    return
            if self.spectrum_plot is None or self.spectrum_plot.yData is None:
                QMessageBox.warning(self, "提示", "请先加载谱图数据。")
                return
            self._peak_search_generation += 1
            request = self._peak_search_snapshot(self.spectrum_plot.yData, self.current_peak_detection_config())
            worker = WorkerThread(
                lambda: (request, request.detect(worker.report_progress, worker.check_cancelled)),
                self,
            )
            worker.progress.connect(self._on_peak_search_progress)
            worker.failed.connect(self._on_peak_search_failed)
            worker.finished_with_result.connect(self._on_peak_search_result)
            worker.finished.connect(self._on_peak_search_finished)
            worker.finished.connect(worker.deleteLater)
            self._peak_search_worker = worker
            self._cancel_peak_search_button.show()
            self.statusbar.showMessage("正在自动寻峰…")
            worker.start()
        except Exception as exc:
            QMessageBox.warning(self, "Error", f"自动寻峰失败: {exc}")

    def cancel_auto_find_peaks(self) -> None:
        """Invalidate queued signals immediately. The window owns the worker until it finishes."""
        worker = self._peak_search_worker
        if worker is not None:
            self._peak_search_generation += 1
            self._peak_search_worker = None
            worker.cancel()
            self._cancel_peak_search_button.hide()
            self.statusbar.showMessage("自动寻峰已取消", 3000)

    @QtCore.pyqtSlot(int, str)
    def _on_peak_search_progress(self, percent: int, message: str) -> None:
        if self._peak_search_worker is not None and self.sender() is self._peak_search_worker:
            self.statusbar.showMessage(f"{message}（{percent}%）")

    @QtCore.pyqtSlot(str)
    def _on_peak_search_failed(self, message: str) -> None:
        if self._peak_search_worker is not None and self.sender() is self._peak_search_worker:
            self.statusbar.showMessage("自动寻峰失败", 4000)
            QMessageBox.warning(self, "Error", f"自动寻峰失败: {message}")

    @QtCore.pyqtSlot()
    def _on_peak_search_finished(self) -> None:
        if self.sender() is self._peak_search_worker:
            self._peak_search_worker = None
            self._cancel_peak_search_button.hide()

    @QtCore.pyqtSlot(object)
    def _on_peak_search_result(self, result) -> None:
        request, peaks = result
        if self.sender() is not self._peak_search_worker or request.generation != self._peak_search_generation:
            return
        if (
            self.spectrum_plot is None
            or request.source != self._plotted_source
            or request.time_offset != self.current_time_offset
            or request.calibration != self.current_plot_calibration
        ):
            self.cancel_auto_find_peaks()
            return
        try:
            self.display_peaks(peaks)
            self.update_plot()
            self._mark_peak_table_dirty(
                "自动寻峰结果尚未保存到项目",
                require_confirm=False,
                candidate_origin="workbench_auto",
            )
            self.statusbar.showMessage(f"{request.preset_label} 自动寻峰完成：{len(peaks)} 个峰", 4000)
        except Exception as exc:
            QMessageBox.warning(self, "Error", f"自动寻峰失败: {exc}")

    def current_peak_detection_config(self):
        try:
            from bl03u_masstool.core.project_settings import ProjectSettingsManager

            manager = ProjectSettingsManager()
            if manager.has_project_path():
                return manager.snapshot().to_peak_detection_config()
        except Exception:
            pass
        return load_factory_project_settings().to_peak_detection_config()

    def _peak_detection_preset_key(self) -> str:
        combo = getattr(self, "peakDetectionPreset", None)
        if combo is None:
            return "project"
        return str(combo.currentData() or "project")

    def _peak_detection_preset_label(self) -> str:
        combo = getattr(self, "peakDetectionPreset", None)
        if combo is None:
            return "项目设置"
        return combo.currentText() or "项目设置"

    def _on_peak_detection_preset_changed(self) -> None:
        if self._peak_detection_preset_key() == "project":
            self.statusbar.showMessage("自动寻峰使用项目管理中的参数", 3000)
        else:
            self.statusbar.showMessage(
                f"已选择临时寻峰模式：{self._peak_detection_preset_label()}，项目参数未修改",
                4000,
            )

    def _apply_peak_detection_preset(self, peak_config):
        """Return a temporary workbench-only detection config.

        Project Management remains the owner of saved peak-detection defaults;
        these presets only tune the next automatic detection call.
        """
        mode = self._peak_detection_preset_key()
        factor = {"less_noise": 1.25, "high_recall": 0.8, "high_confidence": 1.5}.get(mode, 1.0)
        return replace(peak_config, tof_min_snr=peak_config.tof_min_snr * factor)

    def _peak_search_snapshot(self, y_data, peak_config: PeakDetectionConfig) -> PeakSearchRequest:
        # The selected source tab can change while the original trace is still on screen.
        x = self.current_plot_x.copy()
        y = np.array(y_data, copy=True)
        x.setflags(write=False)
        y.setflags(write=False)
        return PeakSearchRequest(
            generation=self._peak_search_generation,
            source=self._plotted_source,
            trim_start=self._plotted_trim_start,
            x=x,
            y=y,
            time_offset=self.current_time_offset,
            calibration=self.current_calibration(),
            peak_kwargs=MappingProxyType(self._apply_peak_detection_preset(peak_config).to_peak_kwargs()),
            preset_label=self._peak_detection_preset_label(),
        )

    def detect_peaks_for_config(self, y_data, peak_config):
        """Synchronously detect peaks for callers that need the result directly."""
        return self._peak_search_snapshot(y_data, peak_config).detect()

    def display_peaks(self, peaks):
        """在表格中显示检测到的峰值"""
        table = self.findChild(QTableWidget, "peakData")
        table.setUpdatesEnabled(False)
        self._updating_peak_table = True
        try:
            table.setRowCount(len(peaks))

            # 设置表格的列标题
            headers = ["物种", "TOF", "m/z", "强度", "左边界", "右边界"]
            table.setHorizontalHeaderLabels(headers)

            sorted_peaks = sorted(peaks, key=lambda peak: (float(peak.mz), float(peak.time)))
            for i, peak in enumerate(sorted_peaks):
                # 按列顺序设置数据
                table.setItem(i, 0, QTableWidgetItem("Unknown"))  # Species 列
                table.setItem(i, 1, QTableWidgetItem(f"{peak.time:.2f}"))  # 飞行时间列
                table.setItem(i, 2, QTableWidgetItem(f"{peak.mz:.2f}"))    # 质量数列
                table.setItem(i, 3, QTableWidgetItem(f"{peak.intensity:.2f}"))  # 强度列
                table.setItem(i, 4, QTableWidgetItem(f"{peak.left_bound + self.current_time_offset:.2f}"))  # 左边界列
                table.setItem(i, 5, QTableWidgetItem(f"{peak.right_bound + self.current_time_offset:.2f}"))  # 右边界列
        finally:
            self._updating_peak_table = False
            table.setUpdatesEnabled(True)
        self.update_peak_navigation_state()

    def update_region(self, viewRange):
        """更新选择区域"""
        minX, maxX = viewRange[0]
        if self.selection_region is not None:
            left, right = self._clamp_region_values(minX, maxX)
            self.selection_region.setRegion([left, right])

    def on_tab_changed(self):
        """选项卡切换事件处理"""
        # 检查当前选项卡是否为"质谱定标"
        calibration_tab_active = (
            self.peakResult.tabText(self.peakResult.currentIndex()) == "质谱定标"
        )
        if calibration_tab_active:
            self.label_4.setVisible(True)  # 显示文本框
            self.pushButton_3.setVisible(True)
        else:
            self.label_4.setVisible(False)  # 隐藏文本框
            self.pushButton_3.setVisible(False)
        if hasattr(self, "calibrationApplyMenuButton"):
            self.calibrationApplyMenuButton.setVisible(calibration_tab_active)

    def show_peak_context_menu(self, position):
        """显示峰值表格的上下文菜单"""
        menu = QMenu()
        add_region_action = menu.addAction("添加当前框选为峰")
        update_range_action = menu.addAction("用当前框选更新峰范围")
        add_manual_action = menu.addAction("手动输入峰")
        menu.addSeparator()
        delete_action = menu.addAction("删除选中峰")
        edit_action = menu.addAction("修改当前峰")
        
        # 获取点击的行
        row = self.peakData.rowAt(position.y())
        if row >= 0:
            selection_model = self.peakData.selectionModel()
            if selection_model.isRowSelected(row, QtCore.QModelIndex()):
                selection_model.setCurrentIndex(
                    self.peakData.model().index(row, 0),
                    QtCore.QItemSelectionModel.SelectionFlag.NoUpdate,
                )
            else:
                self.peakData.selectRow(row)
        selected_rows = self._selected_peak_rows()
        
        # 根据是否选中行来启用/禁用菜单项
        update_range_action.setEnabled(row >= 0)
        delete_action.setEnabled(bool(selected_rows))
        edit_action.setEnabled(row >= 0)
        
        action = menu.exec(self.peakData.mapToGlobal(position))
        
        if action == add_region_action:
            self.add_peak()
        elif action == update_range_action and row >= 0:
            self.update_current_peak_range_from_region()
        elif action == add_manual_action:
            self.add_peak_manually()
        elif action == delete_action:
            self.delete_selected_peaks()
        elif action == edit_action and row >= 0:
            self.edit_peak(self.peakData.currentRow())

    def add_peak_manually(self):
        """手动添加峰值"""
        dialog = PeakDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            peak_data = dialog.get_peak_data()
            self.add_peak_to_table(peak_data)
            self.update_plot()

    def delete_peak(self, row):
        """删除峰值"""
        if row < 0:
            return
        reply = QMessageBox.question(self, '确认删除', 
                                   '确定要删除这个峰值吗？',
                                   QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                   QMessageBox.StandardButton.No)
        
        if reply == QMessageBox.StandardButton.Yes:
            self.peakData.removeRow(row)
            self.update_plot()  # 更新图表
            self.update_peak_navigation_state()
            self._mark_peak_table_dirty()

    def _selected_peak_rows(self) -> list[int]:
        rows = {
            index.row()
            for index in self.peakData.selectionModel().selectedRows()
            if 0 <= index.row() < self.peakData.rowCount()
        }
        current_row = self.peakData.currentRow()
        if not rows and 0 <= current_row < self.peakData.rowCount():
            rows.add(current_row)
        return sorted(rows)

    def delete_selected_peaks(self):
        """删除当前表格中选中的一个或多个峰。"""
        rows = self._selected_peak_rows()
        if not rows:
            return

        valid_rows = [row for row in rows if self._peak_row_values(row) is not None]
        if not valid_rows:
            return

        message = "确定要删除选中的峰值吗？"
        if len(valid_rows) > 1:
            message = f"确定要删除选中的 {len(valid_rows)} 个峰值吗？"
        reply = QMessageBox.question(
            self,
            "确认删除",
            message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self._updating_peak_table = True
        try:
            for row in sorted(valid_rows, reverse=True):
                self.peakData.removeRow(row)
        finally:
            self._updating_peak_table = False

        remaining_row = min(valid_rows[0], self.peakData.rowCount() - 1)
        if remaining_row >= 0:
            self._select_peak_row(remaining_row)
        self.update_plot()
        self.update_peak_navigation_state()
        self._mark_peak_table_dirty()
        self.statusbar.showMessage(f"已删除 {len(valid_rows)} 个峰", 3000)

    def edit_peak(self, row):
        """编辑峰值"""
        if row < 0:
            return
        current_data = []
        for col in range(self.peakData.columnCount()):
            item = self.peakData.item(row, col)
            current_data.append(item.text() if item else "")
            
        dialog = PeakDialog(self, current_data)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            peak_data = dialog.get_peak_data()
            new_row = self.update_peak_in_table(row, peak_data)
            self._select_peak_row(new_row)
            self.update_plot()  # 更新图表
            self.update_peak_navigation_state()
            self._mark_peak_table_dirty()

    def add_peak_to_table(self, peak_data):
        """将峰值添加到表格"""
        self._updating_peak_table = True
        try:
            row = self._insert_peak_data_sorted(peak_data)
        finally:
            self._updating_peak_table = False
        self._select_peak_row(row)
        self._mark_peak_table_dirty()

    def update_peak_in_table(self, row, peak_data):
        """更新表格中的峰值"""
        self._updating_peak_table = True
        try:
            self.peakData.removeRow(row)
            new_row = self._insert_peak_data_sorted(peak_data)
        finally:
            self._updating_peak_table = False
        self.update_peak_navigation_state()
        return new_row

    def update_plot(self):
        """更新图表显示"""
        if self.p2 is None:
            return
        self._remove_peak_range_overlays()
        # 清除现有标注
        for item in self.p2.items[:]:
            if isinstance(item, pg.TextItem):
                self.p2.removeItem(item)

        if self._peak_range_assessments:
            self._add_peak_range_overlays()
            current_row = self.peakData.currentRow()
            label_rows = [current_row] if current_row >= 0 else []
        else:
            label_rows = range(self.peakData.rowCount())

        # 预览时只标注当前峰，普通工作台继续显示所有峰值标注。
        for row in label_rows:
            values = self._peak_row_values(row)
            if values is None:
                continue
            time, mz, intensity = values
            text_item = pg.TextItem(text=f'{mz:.2f}', color='red', anchor=(0.5, 1.5))
            text_item.setPos(float(self._tof_to_axis_x(time)), intensity)
            self.p2.addItem(text_item)

    def _add_peak_range_overlays(self) -> None:
        if self.p2 is None or self.plot_x_min is None or self.plot_x_max is None:
            return
        colors = {
            PeakRangeFitStatus.FIT: (22, 163, 74),
            PeakRangeFitStatus.REVIEW: (217, 119, 6),
            PeakRangeFitStatus.MISMATCH: (220, 38, 38),
            PeakRangeFitStatus.UNAVAILABLE: (100, 116, 139),
        }
        display_mode = self._peak_range_display_mode()
        if display_mode == "hidden":
            return
        selected_row = self.peakData.currentRow()
        if display_mode == "all":
            spots = []
            for row, assessment in enumerate(self._peak_range_assessments):
                if self.peakData.isRowHidden(row):
                    continue
                peak_range = assessment.peak_range
                marker_tof = assessment.actual_peak_x
                if marker_tof is None or not np.isfinite(marker_tof):
                    marker_tof = float(peak_range.peak_index)
                try:
                    marker_x = float(self._tof_to_axis_x(marker_tof))
                except Exception:
                    continue
                if not float(self.plot_x_min) <= marker_x <= float(self.plot_x_max):
                    continue
                red, green, blue = colors[assessment.status]
                selected = row == selected_row
                marker_y = assessment.peak_intensity
                if marker_y is None or not np.isfinite(marker_y):
                    marker_y = self._spectrum_intensity_at_tof(marker_tof)
                status_label = {
                    PeakRangeFitStatus.FIT: "适用",
                    PeakRangeFitStatus.REVIEW: "需复核",
                    PeakRangeFitStatus.MISMATCH: "不匹配",
                    PeakRangeFitStatus.UNAVAILABLE: "无法评价",
                }[assessment.status]
                spots.append(
                    {
                        "pos": (marker_x, float(marker_y)),
                        "size": 10 if selected else 7,
                        "symbol": "d" if selected else "o",
                        "pen": pg.mkPen(color=(255, 255, 255, 230), width=0.8),
                        "brush": pg.mkBrush((red, green, blue, 220)),
                        "data": {
                            "row": row,
                            "tip": f"{peak_range.label} · {status_label}\n"
                            + "；".join(assessment.reasons),
                        },
                    }
                )

            if spots:
                marker_item = pg.ScatterPlotItem(
                    spots=spots,
                    pxMode=True,
                    hoverable=True,
                    hoverSize=11,
                    tip=lambda _x, _y, data: data.get("tip", ""),
                )
                marker_item.setZValue(12)
                marker_item.sigClicked.connect(self._on_peak_range_marker_clicked)
                self.p2.addItem(marker_item, ignoreBounds=True)
                self._peak_range_marker_item = marker_item

        if not 0 <= selected_row < len(self._peak_range_assessments):
            return
        if self.peakData.isRowHidden(selected_row):
            return
        assessment = self._peak_range_assessments[selected_row]
        peak_range = assessment.peak_range
        try:
            left, right = self._tof_range_to_axis_range(
                float(peak_range.left_bound),
                float(peak_range.right_bound),
            )
        except Exception:
            return
        left = max(float(self.plot_x_min), left)
        right = min(float(self.plot_x_max), right)
        if right <= left:
            return
        red, green, blue = colors[assessment.status]
        item = PeakRangeOverlayItem(
            selected_row,
            values=[left, right],
            movable=False,
            brush=pg.mkBrush((red, green, blue, 48)),
            pen=pg.mkPen(color=(red, green, blue, 240), width=2.2),
            hoverBrush=pg.mkBrush((red, green, blue, 66)),
            hoverPen=pg.mkPen(color=(red, green, blue, 255), width=2.4),
        )
        item.setZValue(8)
        item.setToolTip("；".join(assessment.reasons))
        item.rowClicked.connect(self._select_peak_row)
        self.p2.addItem(item, ignoreBounds=True)
        self._peak_range_overlay_items.append(item)

    def _spectrum_intensity_at_tof(self, tof: float) -> float:
        if self.current_plot_x.size == 0 or self.current_plot_y.size == 0:
            return 0.0
        index = int(np.searchsorted(self.current_plot_x, float(tof), side="left"))
        index = max(0, min(index, self.current_plot_y.size - 1))
        return float(self.current_plot_y[index])

    def _on_peak_range_marker_clicked(self, _item, points, _event) -> None:
        if not points:
            return
        data = points[0].data()
        if not isinstance(data, dict):
            return
        row = data.get("row")
        if isinstance(row, int):
            self._select_peak_row(row)

    def clear_peak_data(self):
        """清除峰值数据表格中的所有数据"""
        try:
            # 清除表格数据
            self._updating_peak_table = True
            try:
                self.peakData.setRowCount(0)
            finally:
                self._updating_peak_table = False
            
            # 清除图表上的峰值标注
            if self.p2:
                for item in self.p2.items[:]:
                    if isinstance(item, pg.TextItem):
                        self.p2.removeItem(item)
            
            # 清除高斯拟合图
            if self.p1:
                self.p1.clear()
            
            # 清除标签显示
            time_max = self.findChild(QLabel, "label_8")
            mass = self.findChild(QLabel, "label_9")
            peak_left = self.findChild(QLabel, "label_10")
            peak_right = self.findChild(QLabel, "label_11")
            
            if time_max:
                time_max.setText("")
            if mass:
                mass.setText("")
            if peak_left:
                peak_left.setText("")
            if peak_right:
                peak_right.setText("")
            self.update_peak_navigation_state()
            self._mark_peak_table_dirty("当前卡峰范围已清空，尚未保存到项目")
            
            QMessageBox.information(self, "成功", "峰值数据已清除")
            
        except Exception as e:
            QMessageBox.warning(self, "错误", f"清除数据时发生错误：{str(e)}")

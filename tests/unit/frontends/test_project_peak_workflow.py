from __future__ import annotations

import os
from unittest.mock import Mock

import pytest


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")
try:
    from PyQt6 import QtWidgets
except ImportError as exc:
    pytest.skip(
        f"PyQt6 display libraries not available: {exc}",
        allow_module_level=True,
    )

pytestmark = pytest.mark.gui

from bl03u_masstool.core.peak_sets import create_peak_set, verify_peak_set
from bl03u_masstool.core.project_settings import ProjectSettings, ProjectSettingsManager
from bl03u_masstool.frontends.pyqt_app.project_peak_workflow import (
    prepare_project_peak_set,
)
from bl03u_masstool.frontends.pyqt_app.spectrum.workbench import MainWindow
from bl03u_masstool.frontends.pyqt_app.workers import WorkerThread


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


def test_valid_project_peak_set_never_prompts(qapp, tmp_path, monkeypatch):
    project = tmp_path / "project"
    record = create_peak_set(
        project,
        content=b"label,peak_index,mz,left_bound,right_bound\nA,10,10,8,12\n",
        extension=".csv",
        label="approved",
        origin="imported",
    )
    settings = ProjectSettings(
        output_dir=str(project),
        active_peak_set_id=record.peak_set_id,
        manual_peak_file=str(verify_peak_set(project, record)),
        cal_a=0.0,
        cal_b=0.5,
        cal_c=2.0,
    )
    original_content = verify_peak_set(project, record).read_bytes()
    owner = QtWidgets.QWidget()
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        lambda *args, **kwargs: pytest.fail("有效卡峰集不应再次提示自动寻峰"),
    )
    try:
        assert prepare_project_peak_set(
            owner,
            settings,
            retry=lambda: None,
            set_busy=lambda *_args: None,
            show_error=lambda message: pytest.fail(message),
        )
        assert verify_peak_set(project, record).read_bytes() == original_content
    finally:
        owner.deleteLater()


def test_cancelled_project_peak_generation_has_no_side_effects(
    qapp,
    tmp_path,
    monkeypatch,
):
    project = tmp_path / "project"
    settings = ProjectSettings(output_dir=str(project))
    owner = QtWidgets.QWidget()
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        lambda *args, **kwargs: QtWidgets.QMessageBox.StandardButton.Cancel,
    )
    try:
        assert not prepare_project_peak_set(
            owner,
            settings,
            retry=lambda: pytest.fail("取消后不应重试分析"),
            set_busy=lambda *_args: pytest.fail("取消后不应启动后台任务"),
            show_error=lambda message: pytest.fail(message),
        )
        assert settings.active_peak_set_id == ""
        assert not (project / "analysis" / "spectrum" / "manual_peaks").exists()
    finally:
        owner.deleteLater()


@pytest.mark.parametrize("entry_point", ["workspace", "analysis"])
@pytest.mark.parametrize("change", ["edit", "switch", "close"])
def test_peak_generation_uses_current_project_at_completion(qapp, tmp_path, monkeypatch, entry_point, change):
    monkeypatch.setattr(ProjectSettingsManager, "_instance", None)
    # Deliver the worker result explicitly after editing or switching projects.
    monkeypatch.setattr(WorkerThread, "start", lambda self: None)
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *args: QtWidgets.QMessageBox.StandardButton.Yes)
    errors = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda owner, title, message: errors.append(message))
    owner = MainWindow() if entry_point == "workspace" else QtWidgets.QWidget()
    manager = ProjectSettingsManager()
    root = tmp_path / "original"
    spectra = root / "spectra"
    spectra.mkdir(parents=True)
    manager.set_project_path(root)
    initial = manager.replace_and_save(ProjectSettings(output_dir=str(root), sum_spectrum_folder=str(spectra)))
    config = manager.get_project_config_path()
    original_bytes = config.read_bytes()
    retry = Mock()
    try:
        if entry_point == "workspace":
            owner.generate_project_peak_set_from_sum()
            worker = owner._project_peak_generation_worker
        else:
            assert not prepare_project_peak_set(owner, initial, retry=retry, set_busy=Mock(), show_error=errors.append)
            worker = owner._project_peak_worker

        other_config = None
        other_bytes = None
        if change == "edit":
            current = manager.snapshot()
            current.description = "edited while generating"
            manager.replace_and_save(current)
        elif change == "switch":
            manager.set_project_path(tmp_path / "other")
            manager.save()
            other_config = manager.get_project_config_path()
            other_bytes = other_config.read_bytes()
        else:
            manager.clear_project_path()

        record = create_peak_set(
            root,
            content=b"label,peak_index,mz,left_bound,right_bound\nA,10,10,8,12\n",
            extension=".csv",
            label="generated",
            origin="generated",
        )
        worker.finished_with_result.emit(record)
        qapp.processEvents()
        if change == "edit":
            assert not errors
            saved = manager.reload()
            assert saved.description == "edited while generating"
            assert saved.active_peak_set_id == record.peak_set_id
            assert saved.manual_peak_file == str(verify_peak_set(root, record))
            assert saved.temp_peak_source == "manual"
            if entry_point == "analysis":
                retry.assert_called_once_with()
        else:
            assert errors
            retry.assert_not_called()
            assert config.read_bytes() == original_bytes
            if change == "switch":
                assert other_config is not None and other_bytes is not None
                assert other_config.read_bytes() == other_bytes
    finally:
        manager.clear_project_path()
        owner.deleteLater()

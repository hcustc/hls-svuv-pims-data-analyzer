from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
import yaml

from bl03u_masstool.core.project_lifecycle import (
    build_project_stage_statuses,
    collect_project_files,
    create_project_snapshot,
    DATA_SOURCE_FILE_COUNT_LIMIT,
    ensure_project_structure,
    export_project_archive,
    import_initial_project_data,
    import_project_source,
    scan_project_artifacts,
    materialize_project_data_sources,
    next_project_stage,
    validate_data_source,
)
from bl03u_masstool.core.project_settings import ProjectSettings


def test_project_lifecycle_creates_structure_and_imports_initial_data(tmp_path):
    single_file = tmp_path / "source" / "single.txt"
    single_file.parent.mkdir()
    single_file.write_text("tof intensity\n1 2\n", encoding="utf-8")

    settings = ProjectSettings(
        project_name="C6F11O2H",
        system="C6F11O2H",
        output_dir=str(tmp_path / "Project_C6F11O2H"),
    )

    directories = ensure_project_structure(settings)
    assert directories["raw_data"].exists()
    assert directories["pie_analysis"].exists()
    assert directories["pie_analysis"] == tmp_path / "Project_C6F11O2H" / "analysis" / "pie"
    assert not (tmp_path / "Project_C6F11O2H" / "final_report").exists()

    results = import_initial_project_data(
        settings,
        {
            "single_spectrum": single_file,
        },
    )

    assert len(results) == 1
    linked_file = tmp_path / "Project_C6F11O2H" / "raw_data" / "single_spectrum" / "single.txt"
    assert Path(settings.single_spectrum_file) == linked_file
    assert linked_file.is_symlink()
    assert linked_file.resolve() == single_file.resolve()
    manifest = tmp_path / "Project_C6F11O2H" / "raw_data" / "_sources.yaml"
    assert manifest.exists()

    statuses = {status.key: status for status in build_project_stage_statuses(settings)}
    assert statuses["project_setup"].completed is True
    assert statuses["raw_data"].completed is True
    assert next_project_stage(settings).key == "calibration"


def test_project_lifecycle_materializes_registered_raw_sources_by_copy(tmp_path):
    temp_source = tmp_path / "external" / "温度扫描"
    pie_source = tmp_path / "external" / "PIE"
    kr_source = tmp_path / "external" / "Kr定标"
    kr_peak_source = tmp_path / "external" / "kr_peaks.csv"
    single_source = tmp_path / "external" / "single.txt"
    sum_source = tmp_path / "external" / "sum"
    (temp_source / "8.0eV").mkdir(parents=True)
    pie_source.mkdir(parents=True)
    kr_source.mkdir(parents=True)
    sum_source.mkdir(parents=True)
    single_source.write_text("single", encoding="utf-8")
    (sum_source / "sum.txt").write_text("sum", encoding="utf-8")
    (temp_source / "8.0eV" / "650K.txt").write_text("temp", encoding="utf-8")
    (pie_source / "8.0eV.txt").write_text("pie", encoding="utf-8")
    (kr_source / "Kr_650K.txt").write_text("kr", encoding="utf-8")
    kr_peak_source.write_text("mz,start,end\n84,1,2\n", encoding="utf-8")

    settings = ProjectSettings(
        project_name="Managed Sources",
        system="C6H6",
        output_dir=str(tmp_path / "Project_Managed"),
        single_spectrum_file=str(single_source),
        sum_spectrum_folder=str(sum_source),
        temperature_scan_folder=str(temp_source),
        pie_scan_folder=str(pie_source),
        kr_calibration_folder=str(kr_source),
        kr_calibration_peak_file=str(kr_peak_source),
    )

    results = materialize_project_data_sources(settings)

    assert {result.source.name for result in results} == {"温度扫描", "PIE", "Kr定标", "kr_peaks.csv"}
    assert Path(settings.temperature_scan_folder) == (
        tmp_path / "Project_Managed" / "raw_data" / "temperature_scan" / "温度扫描"
    )
    assert Path(settings.pie_scan_folder) == tmp_path / "Project_Managed" / "raw_data" / "pie_scan" / "PIE"
    assert Path(settings.kr_calibration_folder) == (
        tmp_path / "Project_Managed" / "raw_data" / "kr_calibration" / "Kr定标"
    )
    assert Path(settings.kr_calibration_peak_file) == (
        tmp_path / "Project_Managed" / "analysis" / "spectrum" / "kr_manual_peaks" / "kr_peaks.csv"
    )
    assert settings.single_spectrum_file == str(single_source)
    assert settings.sum_spectrum_folder == str(sum_source)
    assert not (tmp_path / "Project_Managed" / "raw_data" / "single_spectrum").exists()
    assert not (tmp_path / "Project_Managed" / "raw_data" / "sum_spectrum").exists()
    assert not Path(settings.temperature_scan_folder).is_symlink()
    assert (Path(settings.temperature_scan_folder) / "8.0eV" / "650K.txt").read_text(encoding="utf-8") == "temp"
    assert (Path(settings.pie_scan_folder) / "8.0eV.txt").read_text(encoding="utf-8") == "pie"
    assert (Path(settings.kr_calibration_folder) / "Kr_650K.txt").read_text(encoding="utf-8") == "kr"
    assert Path(settings.kr_calibration_peak_file).read_text(encoding="utf-8").startswith("mz,start,end")

    second_results = materialize_project_data_sources(settings)
    assert second_results == []


def test_project_lifecycle_materializes_all_pie_segment_folders(tmp_path):
    low_source = tmp_path / "external" / "PIE_low"
    high_source = tmp_path / "external" / "PIE_high"
    low_source.mkdir(parents=True)
    high_source.mkdir(parents=True)
    (low_source / "8.0eV.txt").write_text("low", encoding="utf-8")
    (high_source / "10.0eV.txt").write_text("high", encoding="utf-8")
    settings = ProjectSettings(
        project_name="Multi PIE",
        output_dir=str(tmp_path / "Project_Multi_PIE"),
        pie_scan_folder=str(low_source),
        pie_scan_folders=[str(low_source), str(high_source)],
        pie_multi_folder_mode=True,
    )

    results = materialize_project_data_sources(settings, source_keys=("pie_scan",))

    assert len(results) == 2
    assert len(settings.pie_scan_folders) == 2
    assert settings.pie_scan_folder == settings.pie_scan_folders[0]
    assert Path(settings.pie_scan_folders[0]).parent == (
        tmp_path / "Project_Multi_PIE" / "raw_data" / "pie_scan"
    )
    assert (Path(settings.pie_scan_folders[0]) / "8.0eV.txt").read_text(encoding="utf-8") == "low"
    assert (Path(settings.pie_scan_folders[1]) / "10.0eV.txt").read_text(encoding="utf-8") == "high"
    assert validate_data_source(settings, "pie_scan").is_valid
    assert materialize_project_data_sources(settings, source_keys=("pie_scan",)) == []


def test_project_lifecycle_collects_registered_outputs_and_exports_archive(tmp_path):
    project_root = tmp_path / "Project_C6F11O2H"
    temp_result = project_root / "analysis" / "temperature_scan" / "temperature.xlsx"
    temp_result.parent.mkdir(parents=True)
    temp_result.write_text("temperature result", encoding="utf-8")
    external_pie = tmp_path / "external" / "pie.xlsx"
    external_pie.parent.mkdir()
    external_pie.write_text("pie result", encoding="utf-8")

    settings = ProjectSettings(
        project_name="C6F11O2H",
        system="C6F11O2H",
        output_dir=str(project_root),
        temperature_scan_result_file=str(temp_result),
        pie_identification_result_file=str(external_pie),
    )

    records = collect_project_files(settings)
    record_names = {record.path.name for record in records}
    assert "temperature.xlsx" in record_names
    assert "pie.xlsx" in record_names
    assert any(record.registered for record in records if record.path.name == "pie.xlsx")

    archive_path = export_project_archive(settings, tmp_path / "exports" / "project.zip")
    assert archive_path.exists()
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        project_state = yaml.safe_load(
            archive.read(f"{project_root.name}/project_state.yaml").decode("utf-8")
        )
    assert f"{project_root.name}/project_state.yaml" in names
    assert f"{project_root.name}/analysis/temperature_scan/temperature.xlsx" in names
    assert f"{project_root.name}/_registered_external/pie_identification_result_file/pie.xlsx" in names
    assert project_state["output_dir"] == "."
    assert project_state["temperature_scan_result_file"] == "analysis/temperature_scan/temperature.xlsx"

    snapshot_path = create_project_snapshot(settings, "after pie")
    assert snapshot_path.exists()
    assert snapshot_path.parent == project_root / "versions"


def test_data_source_validation_caps_large_directory_counts(tmp_path):
    source_dir = tmp_path / "large_source"
    source_dir.mkdir()
    for index in range(DATA_SOURCE_FILE_COUNT_LIMIT + 3):
        (source_dir / f"{index}.txt").write_text("data", encoding="utf-8")

    settings = ProjectSettings(sum_spectrum_folder=str(source_dir))

    record = validate_data_source(settings, "sum_spectrum")

    assert record.is_valid is True
    assert record.file_count == DATA_SOURCE_FILE_COUNT_LIMIT
    assert record.detail == f"至少 {DATA_SOURCE_FILE_COUNT_LIMIT} 个文件"


def test_import_skips_dangling_destination_names(tmp_path):
    project = tmp_path / "project"
    settings = ProjectSettings(output_dir=str(project))
    source = tmp_path / "spectrum.txt"
    source.write_text("new spectrum")
    folder = project / "raw_data" / "single_spectrum"
    folder.mkdir(parents=True)
    for name in ("spectrum.txt", "spectrum_2.txt"):
        (folder / name).symlink_to(tmp_path / "missing")

    import_project_source(settings, source, "single_spectrum", mode="copy")
    assert Path(settings.single_spectrum_file) == folder / "spectrum_3.txt"
    assert (folder / "spectrum_3.txt").read_text() == "new spectrum"
    assert not (tmp_path / "missing").exists()


def test_archive_includes_registered_link_and_preserves_prior_zip_on_failure(tmp_path, monkeypatch):
    root = tmp_path / "project"
    settings = ProjectSettings(output_dir=str(root))
    source = tmp_path / "external.txt"
    source.write_text("registered source")
    import_project_source(settings, source, "single_spectrum", mode="link")
    destination = root / "exports" / "project.zip"
    export_project_archive(settings, destination)
    with zipfile.ZipFile(destination) as archive:
        assert archive.read("project/_registered_external/single_spectrum_file/external.txt") == b"registered source"
        assert not any(name.endswith((".tmp", ".zip")) for name in archive.namelist())
    before = destination.read_bytes()

    def fail_write(*args, **kwargs):
        raise OSError("archive write failed")

    monkeypatch.setattr(zipfile.ZipFile, "write", fail_write)
    with pytest.raises(OSError, match="archive write failed"):
        export_project_archive(settings, destination)
    assert destination.read_bytes() == before
    assert list(destination.parent.iterdir()) == [destination]


def test_snapshot_scan_skips_broken_symlinks(tmp_path):
    versions = tmp_path / "versions"
    versions.mkdir()
    (versions / "vanished.zip").symlink_to(versions / "missing")
    snapshot = versions / "snapshot.zip"
    snapshot.touch()
    records = scan_project_artifacts(ProjectSettings(output_dir=str(tmp_path)))
    assert [r.path for r in records if r.artifact_type == "snapshot"] == [str(snapshot)]

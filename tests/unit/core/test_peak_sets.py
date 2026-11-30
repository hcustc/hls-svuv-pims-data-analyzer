from __future__ import annotations

from pathlib import Path

import pytest

from bl03u_masstool.core.peak_sets import (
    activate_peak_set,
    create_peak_set,
    import_peak_set,
    list_peak_sets,
    migrate_legacy_peak_file,
    resolve_active_peak_file,
    verify_peak_set,
)


def test_peak_sets_are_versioned_and_never_overwritten(tmp_path):
    project = tmp_path / "project"
    first_content = b"label,mz,left_bound,right_bound\nA,10,8,12\n"
    second_content = b"label,mz,left_bound,right_bound\nA,10,7,13\n"

    first = create_peak_set(
        project,
        content=first_content,
        extension=".csv",
        label="first approved",
        origin="spectrum_workbench",
    )
    second = create_peak_set(
        project,
        content=second_content,
        extension=".csv",
        label="second approved",
        origin="spectrum_workbench",
    )

    assert first.peak_set_id != second.peak_set_id
    assert first.peak_file != second.peak_file
    assert not Path(first.peak_file).is_absolute()
    assert verify_peak_set(project, first).read_bytes() == first_content
    assert verify_peak_set(project, second).read_bytes() == second_content
    assert [item.peak_set_id for item in list_peak_sets(project)] == [
        second.peak_set_id,
        first.peak_set_id,
    ]


def test_activation_refuses_peak_set_modified_outside_application(tmp_path):
    project = tmp_path / "project"
    record = create_peak_set(
        project,
        content=b"label,mz\nA,10\n",
        extension=".csv",
        label="approved",
        origin="imported",
    )
    verify_peak_set(project, record).write_bytes(b"label,mz\nB,11\n")

    with pytest.raises(ValueError, match="外部修改"):
        activate_peak_set(project, record.peak_set_id)


def test_import_peak_set_copies_source_as_approved_version(tmp_path):
    project = tmp_path / "project"
    source = tmp_path / "legacy.csv"
    source.write_text("label,mz\nA,10\n", encoding="utf-8")

    record = import_peak_set(project, source)
    source.write_text("label,mz\nB,11\n", encoding="utf-8")

    assert verify_peak_set(project, record).read_text(encoding="utf-8") == "label,mz\nA,10\n"
    active, active_path = activate_peak_set(project, record.peak_set_id)
    assert active == record
    assert active_path.read_text(encoding="utf-8") == "label,mz\nA,10\n"


def test_active_peak_set_id_is_authoritative_over_configured_path(tmp_path):
    project = tmp_path / "project"
    record = create_peak_set(
        project,
        content=b"label,mz\nA,10\n",
        extension=".csv",
        label="approved",
        origin="spectrum_workbench",
    )
    other = tmp_path / "candidate.csv"
    other.write_text("label,mz\nB,11\n", encoding="utf-8")

    assert resolve_active_peak_file(
        project,
        active_peak_set_id=record.peak_set_id,
        configured_peak_file=record.peak_file,
    ) == verify_peak_set(project, record)
    with pytest.raises(ValueError, match="不一致"):
        resolve_active_peak_file(
            project,
            active_peak_set_id=record.peak_set_id,
            configured_peak_file=other,
        )


def test_unversioned_project_peak_path_is_not_returned_directly(tmp_path):
    legacy = tmp_path / "legacy.csv"
    legacy.write_text("label,mz\nA,10\n", encoding="utf-8")

    assert resolve_active_peak_file(
        tmp_path / "project",
        active_peak_set_id="",
        configured_peak_file=legacy,
    ) is None


def test_legacy_peak_file_is_copied_once_and_reused_by_digest(tmp_path):
    project = tmp_path / "project"
    legacy = tmp_path / "legacy.csv"
    legacy.write_text("label,mz\nA,10\n", encoding="utf-8")

    first = migrate_legacy_peak_file(project, legacy)
    second = migrate_legacy_peak_file(project, legacy)

    assert first is not None
    assert second is not None
    assert first.peak_set_id == second.peak_set_id
    assert len(list_peak_sets(project)) == 1
    assert verify_peak_set(project, first).parent == (
        project / "analysis" / "spectrum" / "manual_peaks" / "peak_sets"
    ).resolve()


def _register_window(project, left, right):
    return create_peak_set(
        project, content=f"label,peak_index,mz,left_bound,right_bound\nA,102,10,{left},{right}\n".encode(),
        extension="csv", label="window", origin="test", manifest={"peak_coordinates": "file_tof"},
    )


@pytest.mark.parametrize("damage", ["missing_manifest", "removed", "changed", "missing_registration_field"])
def test_integration_requires_registered_coordinate_convention(tmp_path, damage):
    import json

    import yaml

    from bl03u_masstool.core.calibration import Calibration
    from bl03u_masstool.core.peak_ranges import load_scan_integration_peaks
    from bl03u_masstool.core.peak_sets import peak_set_registry_path

    record = _register_window(tmp_path, 100, 103)
    path = verify_peak_set(tmp_path, record)
    manifest = path.with_suffix(".manifest.yaml")
    if damage == "missing_manifest":
        manifest.unlink()
    elif damage == "missing_registration_field":
        registry = peak_set_registry_path(tmp_path)
        data = json.loads(registry.read_text(encoding="utf-8"))
        del data["peak_sets"][0]["metadata"]["peak_coordinates"]
        registry.write_text(json.dumps(data), encoding="utf-8")
    else:
        data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
        del data["peak_coordinates"]
        if damage == "changed":
            data["peak_coordinates"] = "array_index"
        manifest.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="peak_coordinates"):
        load_scan_integration_peaks(path, Calibration(), [])


def test_unregistered_manual_csv_retains_array_indices(tmp_path):
    from bl03u_masstool.core.calibration import Calibration
    from bl03u_masstool.core.peak_ranges import load_scan_integration_peaks

    path = tmp_path / "manual.csv"
    path.write_text("mz,left_bound,right_bound\n10,2,4\n", encoding="utf-8")
    peak, = load_scan_integration_peaks(path, Calibration(), [])
    assert (peak.left_bound, peak.right_bound) == (2, 4)


def test_registered_alias_uses_verified_coordinates_and_migration_respects_them(tmp_path):
    from bl03u_masstool.core.peak_sets import peak_coordinates

    registered = _register_window(tmp_path, 100, 103)
    path = verify_peak_set(tmp_path, registered)
    alias = tmp_path / "alias.csv"
    alias.symlink_to(path)
    assert peak_coordinates(alias) == "file_tof"
    copy = tmp_path / "manual.csv"
    copy.write_bytes(path.read_bytes())
    migrated = migrate_legacy_peak_file(tmp_path, copy)
    assert migrated.peak_set_id != registered.peak_set_id
    assert migrated.metadata["peak_coordinates"] == "array_index"
    path.with_suffix(".manifest.yaml").unlink()
    with pytest.raises(ValueError, match="peak_coordinates"):
        peak_coordinates(alias)


@pytest.mark.parametrize("origin,left,right,error", [
    (100.5, 101, 103, "integer TOF origin"),
    (100, 99, 103, "outside scan coverage"),
    (100, 101, 105, "outside scan coverage"),
    (100, 100, 104, None),
])
def test_registered_windows_use_common_inclusive_scan_coverage(tmp_path, origin, left, right, error):
    import numpy as np

    from bl03u_masstool.core.calibration import Calibration
    from bl03u_masstool.core.peak_ranges import load_scan_integration_peaks
    from bl03u_masstool.core.spectrum_io import Spectrum

    path = verify_peak_set(tmp_path, _register_window(tmp_path, left, right))
    spectra = [Spectrum(origin + np.arange(n), np.zeros(n), []) for n in (8, 5)]
    if error:
        with pytest.raises(ValueError, match=error):
            load_scan_integration_peaks(path, Calibration(), spectra)
    else:
        peak, = load_scan_integration_peaks(path, Calibration(), spectra)
        assert (peak.left_bound, peak.right_bound) == (0, 4)

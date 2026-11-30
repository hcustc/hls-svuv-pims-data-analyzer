from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from bl03u_masstool.core.peak_detection import Peak
from bl03u_masstool.core.peak_sets import verify_peak_set
from bl03u_masstool.core.project_peak_generation import generate_project_peak_set
from bl03u_masstool.core.project_settings import ProjectSettings


def _write_spectrum(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [f"header {index}" for index in range(10)]
    values = ["1.0" for _index in range(4020)]
    path.write_text("\n".join([*header, *values]), encoding="utf-8")


@pytest.mark.parametrize("algorithm", [None, "legacy"])
@pytest.mark.parametrize("relative", [False, True])
def test_generate_project_peak_set_persists_detected_ranges(
    tmp_path,
    monkeypatch,
    relative,
    algorithm,
):
    monkeypatch.setenv("BL03U_USER_DATA_DIR", str(tmp_path))
    project = tmp_path / "project"
    source = project / "raw_data" / "sum"
    _write_spectrum(source / "scan.txt")
    settings = ProjectSettings(
        output_dir="project" if relative else str(project),
        sum_spectrum_folder="raw_data/sum" if relative else str(source),
        detection_min_idx=0,
    )
    if algorithm is not None:
        settings.peak_algorithm = algorithm

    def detect(trace, *, time_offset, algorithm, **kwargs):
        assert algorithm == "tof_physics"
        assert time_offset == 1
        index = int(4003 - time_offset)
        assert 0 <= index < len(trace)
        return [Peak(index, 4003.0, 28.031, 10.0, 4.0, index - 2, index + 2)]

    monkeypatch.setattr("bl03u_masstool.core.project_peak_generation.detect_peaks_by_algorithm", detect)

    record = generate_project_peak_set(settings)

    approved = verify_peak_set(project, record)
    assert record.origin == "auto_generated"
    assert not Path(record.peak_file).is_absolute()
    assert record.metadata["peak_count"] == 1
    assert "Unknown,4003,28.031,4001,4005" in approved.read_text(
        encoding="utf-8-sig"
    )
    manifest = yaml.safe_load(
        approved.with_suffix(".manifest.yaml").read_text(encoding="utf-8")
    )
    assert manifest["source"]["mode"] == "sum"
    assert manifest["source"]["fingerprint"]["file_count"] == 1
    assert manifest["created_from"]["tool"] == "project_analysis_preflight"


def test_generate_project_peak_set_requires_registered_sum_folder(tmp_path):
    settings = ProjectSettings(
        output_dir=str(tmp_path / "project"),
        sum_spectrum_folder=str(tmp_path / "missing"),
    )

    with pytest.raises(FileNotFoundError, match="累计谱目录不存在"):
        generate_project_peak_set(settings)


@pytest.mark.parametrize("blank", ["", "  ", None])
def test_blank_sum_folder_never_scans_project_root(tmp_path, blank):
    _write_spectrum(tmp_path / "unrelated.txt")
    settings = ProjectSettings(output_dir=str(tmp_path), sum_spectrum_folder=blank)
    with pytest.raises(FileNotFoundError, match="累计谱"):
        generate_project_peak_set(settings)

def test_joint_project_generation_persists_source_rows_and_file_coordinates(tmp_path):
    import numpy as np
    import pandas as pd

    from bl03u_masstool.core.temperature_scan import analyze_temperature_folder

    project = tmp_path / "project"
    source = project / "spectra"
    source.mkdir(parents=True)
    x = np.arange(700)

    def g(center):
        return np.exp(-0.5 * ((x - center) / 3) ** 2)

    for row in range(4):
        y = 15 * g(120) + (10 * g(420) if row == 1 else 0)
        np.savetxt(
            source / f"scan-{row}.txt",
            np.column_stack([x + 4001, y]),
            header="\n".join([f"Temperature:{300 + row} C", "Energy:11 eV", "IO:1 nA"] + ["header"] * 7),
            comments="",
        )
    settings = ProjectSettings(
        output_dir=str(project), sum_spectrum_folder="spectra", peak_algorithm="ensemble", detection_min_idx=0
    )
    approved = verify_peak_set(project, generate_project_peak_set(settings))
    frame = pd.read_csv(approved)
    assert list(frame) == ["label", "peak_index", "mz", "left_bound", "right_bound"]
    assert list(frame.peak_index) == [4121, 4421]
    assert all(frame.left_bound < frame.peak_index) and all(frame.peak_index < frame.right_bound)
    manifest = yaml.safe_load(approved.with_suffix(".manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["source"]["time_offset"] == 4001
    joint = manifest["joint"]
    assert joint["algorithm"] == "joint" and joint["profile_algorithm"] == "tof_physics"
    assert joint["row_files"] == [f"scan-{row}.txt" for row in range(4)]
    assert joint["peaks"][0]["supporting_rows"] == [0, 1, 2, 3]
    assert joint["peaks"][1]["supporting_rows"] == [1]
    assert joint["width_model"]["calibrants"] >= 1
    assert manifest["peak_detection"]["algorithm"] == "joint"
    integrated = analyze_temperature_folder(source, manual_peak_path=approved, integration_method="sum_counts")
    transient = integrated[np.isclose(integrated.mz, frame.mz.iloc[1])]
    bounds = frame.iloc[1]
    expected = 10 * g(420)[bounds.left_bound - 4001 : bounds.right_bound - 4001 + 1].sum()
    np.testing.assert_allclose(transient.sort_values("temperature").raw_area, [0, expected, 0, 0], atol=1e-12)


def test_joint_project_rejects_shifted_file_grids(tmp_path):
    import numpy as np

    for row in range(2):
        x = np.arange(50) + row
        np.savetxt(
            tmp_path / f"scan-{row}.txt",
            np.column_stack([x, x]),
            header="\n".join(["header"] * 10),
            comments="",
        )
    settings = ProjectSettings(output_dir=str(tmp_path / "project"), sum_spectrum_folder=str(tmp_path))
    with pytest.raises(ValueError, match="different TOF grids"):
        generate_project_peak_set(settings)


@pytest.mark.parametrize("start,step,error", [(100, 2, "unit-spaced"), (100.5, 1, "integer TOF origin")])
def test_single_file_peak_set_rejects_unindexable_tof_grid(tmp_path, start, step, error):
    import numpy as np

    x = start + step * np.arange(40)
    np.savetxt(tmp_path / "scan.txt", np.column_stack([x, x]), header="\n".join(["header"] * 10), comments="")
    settings = ProjectSettings(output_dir=str(tmp_path / "project"), sum_spectrum_folder=str(tmp_path))
    with pytest.raises(ValueError, match=error):
        generate_project_peak_set(settings)
    assert not (tmp_path / "project/analysis").exists()

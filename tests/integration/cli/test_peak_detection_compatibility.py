"""Migration through persisted projects, configuration, CLI, and API boundaries."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from bl03u_masstool.api.schemas import PieStartPayload
from bl03u_masstool.core.config import load_peak_detection_config, save_peak_detection_config
from bl03u_masstool.core.peak_detection import detect_peaks_by_algorithm
from bl03u_masstool.core.project_settings import load_project_settings, save_project_settings
from bl03u_masstool.scripts.bl03u_cli import _peak_kwargs, build_parser


@pytest.mark.parametrize("old_name", ["legacy", "prominence", "cwt", "ensemble", "adaptive"])
def test_old_detector_settings_migrate_through_public_entrypoints(tmp_path, old_name):
    obsolete = {"threshold_end": 1000, "cwt_snr_threshold": 12, "vote_threshold": 1, "min_intensity": 999}
    current = {"detection_min_idx": 0, "tof_min_snr": 4.5}
    expected = {"algorithm": "tof_physics", **current}
    old = {"algorithm": old_name, **current, **obsolete}
    path = tmp_path / "peak_detection.yaml"
    path.write_text(yaml.safe_dump({"peak_detection": old}), encoding="utf-8")
    config = load_peak_detection_config(path)
    assert config.to_peak_kwargs() == expected
    save_peak_detection_config(config, path)
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["peak_detection"] == expected

    path = tmp_path / "project.yaml"
    for project in (
        {"function_defaults": {"peak_detection": old}},
        {"function_params": {"peak_detection": old}},
        {"peak_detection": old},
        {"peak_algorithm": old_name, **obsolete, **current},
    ):
        path.write_text(yaml.safe_dump(project), encoding="utf-8")
        settings = load_project_settings(path)
        assert settings.to_peak_detection_config().to_peak_kwargs() == expected
        save_project_settings(settings, path)
        assert yaml.safe_load(path.read_text(encoding="utf-8"))["function_defaults"]["peak_detection"] == expected

    payload = PieStartPayload(folder="scan", **old)
    assert payload.algorithm == "tof_physics" and payload.tof_min_snr == 4.5
    assert not obsolete.keys() & payload.model_dump().keys()
    args = build_parser().parse_args(["pie", "scan", "--algorithm", old_name,
                                      "--tof-min-snr", "4.5", "--detection-min-idx", "0"])
    assert args.algorithm == "tof_physics" and _peak_kwargs(args) == expected

    trace = 12 * np.exp(-0.5 * ((np.arange(256) - 120) / 3) ** 2)
    reference = detect_peaks_by_algorithm(trace, **expected)
    assert len(reference) == 1
    assert detect_peaks_by_algorithm(trace, **old) == reference


def test_rejects_unrecognized_detector_name():
    with pytest.raises(ValueError, match="Unknown peak detection algorithm"):
        detect_peaks_by_algorithm([1, 2, 3], algorithm="unrecognized")
    with pytest.raises(ValidationError):
        PieStartPayload(folder="scan", algorithm="unrecognized")


@pytest.mark.real_data
def test_existing_chlorophenol_project_loads_and_can_save_a_migrated_copy(tmp_path):
    source = Path(__file__).resolve().parents[4] / "datasets/Project_C6H5ClO/config/project.yaml"
    if not source.is_file():
        pytest.skip("External Project_C6H5ClO validation project unavailable")
    original = yaml.safe_load(source.read_text(encoding="utf-8"))
    settings = load_project_settings(source)
    loaded = settings.to_peak_detection_config().to_peak_kwargs()
    assert loaded["algorithm"] == "tof_physics"
    assert loaded["detection_min_idx"] == original["function_defaults"]["peak_detection"]["detection_min_idx"]
    copy = tmp_path / "project.yaml"
    save_project_settings(settings, copy)
    assert yaml.safe_load(copy.read_text(encoding="utf-8"))["function_defaults"]["peak_detection"] == loaded
    assert load_project_settings(copy).project_name == settings.project_name

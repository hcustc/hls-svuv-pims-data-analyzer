"""Both scan pipelines integrate the same joint reference in file TOF coordinates."""

from itertools import pairwise

import numpy as np
import pytest

from bl03u_masstool.core.calibration import Calibration
from bl03u_masstool.core.pie_analysis import analyze_pie_folder
from bl03u_masstool.core.temperature_scan import analyze_temperature_folder
from bl03u_masstool.scripts.bl03u_cli import build_parser


@pytest.mark.parametrize("scan", ["pie", "temperature"])
def test_auto_scan_integrates_transient_absent_from_highest_setting(tmp_path, scan):
    x = np.arange(600)
    for i in range(3):
        header = [f"Energy:{10 + i} eV", f"Temperature:{300 + 100 * i} C", "IO:1 nA", "Time:1 s"] + ["Metadata"] * 6
        y = 100 * np.exp(-0.5 * ((x - 250) / 2) ** 2)
        if i == 0:
            y += 12 * np.exp(-0.5 * ((x - 440) / 2) ** 2)
        np.savetxt(tmp_path / f"data_{i}.txt", y, header="\n".join(header), comments="")
    args = build_parser().parse_args([scan, str(tmp_path), "--algorithm", "tof_physics"])
    analyze = analyze_pie_folder if scan == "pie" else analyze_temperature_folder
    frame = analyze(
        tmp_path,
        algorithm=args.algorithm,
        calibration=Calibration(a=0, b=1, c=0),
        detection_min_idx=0,
        photon_normalize=False,
        integration_method="sum_counts",
    )
    assert set(frame.reference_source) == {"joint"}
    assert len(frame) == 6
    np.testing.assert_allclose(sorted(set(frame.mz)), [251, 441], atol=0.2)
    weak = frame[frame.mz > 400]
    assert (weak.raw_area > 1).sum() == 1


@pytest.mark.real_data
def test_11ev_recovered_weak_peaks_and_integration_windows(bl03u_real_data_dir):
    from bl03u_masstool.core.config import load_calibration_config
    from bl03u_masstool.core.joint_peak_detection import detect_peaks_joint
    from bl03u_masstool.core.peak_detection import detect_peaks_by_algorithm
    from bl03u_masstool.scripts.validate_peak_detection_dataset import (
        PROJECT_ROOT,
        load_annotations,
        load_spectra,
        match_peaks,
    )

    folder = bl03u_real_data_dir / "peak_detection_validation_11eV"
    if not folder.is_dir():
        pytest.skip("optional annotated 11 eV temperature scan is unavailable")
    _, spectra = load_spectra(folder / "11.0eV")
    truth = load_annotations(folder / "peak_ranges.csv")
    calibration = load_calibration_config(PROJECT_ROOT / "config/calibration.yaml")
    kwargs = dict(time_offset=1, calibration=calibration)
    for peaks in (
        detect_peaks_by_algorithm(spectra.sum(axis=0), **kwargs),
        detect_peaks_joint(spectra, **kwargs).peaks,
    ):
        hits, missed, extras = match_peaks(peaks, truth)
        assert len(missed) <= 3 and len(extras) <= 46
        recovered = truth.iloc[[h["truth_index"] for h in hits]].tof.to_numpy()
        for weak in (12828.41, 16196.42, 25333.52, 26500.56, 27768.85):
            assert np.min(np.abs(recovered - weak)) < 0.02
        assert np.percentile([h["center_error_samples"] for h in hits], 95) < 1.3
        ref = truth.iloc[[h["truth_index"] for h in hits]]
        left = np.array([h["detected_left_bound"] for h in hits])
        right = np.array([h["detected_right_bound"] for h in hits])
        overlap = np.maximum(0, np.minimum(right, ref.right_bound) - np.maximum(left, ref.left_bound) + 1)
        union = right - left + 1 + ref.right_bound - ref.left_bound + 1 - overlap
        assert np.mean(overlap / union) >= 0.89
        assert all(a.right_bound < b.left_bound for a, b in pairwise(peaks))
        assert all(p.left_bound + 1 <= round(p.time) <= p.right_bound + 1 for p in peaks)


def test_default_single_temperature_reference_keeps_file_offset(tmp_path):
    x = np.arange(4001, 4501)
    y = 80 * np.exp(-0.5 * ((x - 4210) / 3) ** 2)
    header = ["Temperature:350 C", "Energy:11 eV", "IO:1 nA"] + ["header"] * 7
    np.savetxt(tmp_path / "scan.txt", np.column_stack((x, y)), header="\n".join(header), comments="")
    frame = analyze_temperature_folder(
        tmp_path, calibration=Calibration(0, 1, 0), detection_min_idx=0, photon_normalize=False
    )
    assert frame.mz.tolist() == pytest.approx([4210])

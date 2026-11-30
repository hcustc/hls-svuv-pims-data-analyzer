from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from bl03u_masstool.core.calibration import Calibration
from bl03u_masstool.core.config import PeakDetectionConfig
from bl03u_masstool.core.joint_peak_detection import detect_peaks_joint
from bl03u_masstool.core.peak_detection import detect_peaks_by_algorithm
from bl03u_masstool.core.tof_peak_detection import (
    WidthModel,
    detect_peaks_tof,
    estimate_width_model,
    profile_candidates,
)


def gaussian(x, center, sigma):
    return np.exp(-0.5 * ((x - center) / sigma) ** 2)


def geometry(peaks):
    return [(p.index, p.time, p.left_bound, p.right_bound) for p in peaks]


def test_width_model_recovers_intercept_and_slope_on_file_tof():
    offset = 8000
    x = np.arange(15000) + offset
    centers = np.arange(8500, 22500, 850)
    signal = sum(90 * gaussian(x, c, 1.1 + 0.00015 * c) for c in centers)
    signal += np.random.default_rng(16).normal(0, 0.5, len(x))
    signal[200] = 5000  # impulse must not become a width calibrant
    model = estimate_width_model(signal, time_offset=offset)
    assert model.calibrants >= len(centers) - 2
    assert model.slope == pytest.approx(0.00015, rel=0.12)
    assert model.sigma(centers) == pytest.approx(1.1 + 0.00015 * centers, rel=0.05)
    assert estimate_width_model(np.zeros(50)) == WidthModel()


@pytest.mark.parametrize("continuous", [True, False])
def test_dispatch_is_scale_invariant_and_preserves_coordinates_and_units(continuous):
    rng = np.random.default_rng(21)
    x = np.arange(2500)
    signal = 0.4 + 28 * gaussian(x, 750, 2.5) + 8 * gaussian(x, 1250, 4) + 15 * gaussian(x, 2200, 3)
    y = signal + rng.normal(0, 0.45, len(x)) if continuous else rng.poisson(signal)
    kwargs = dict(algorithm="tof_physics", time_offset=37, detection_min_idx=500, end_idx=1950)
    original = detect_peaks_by_algorithm(y, **kwargs)
    assert all(any(abs(p.index - center) <= 2 for p in original) for center in [750, 1250])
    assert all(500 <= p.left_bound <= p.index <= p.right_bound < 1950 for p in original)
    assert all(p.mz == pytest.approx(Calibration().tof_to_mz(p.time)) for p in original)
    for scale in [1 / 12, 0.1, 10, np.pi, 1e-120, 1e120]:
        scaled = detect_peaks_by_algorithm(y * scale, **kwargs)
        assert geometry(scaled) == geometry(original)
        np.testing.assert_allclose(
            [p.intensity for p in scaled], [p.intensity * scale for p in original], atol=0, rtol=1e-14
        )
        np.testing.assert_allclose([p.fwhm for p in scaled], [p.fwhm for p in original], rtol=1e-9)


def test_asymmetric_feet_and_resolved_shoulder_share_no_bins():
    x = np.arange(1200)
    # The right half of this isolated peak has twice the left-hand width.
    tailed = np.exp(-0.5 * ((x - 600) / np.where(x < 600, 3, 6)) ** 2)
    left, shoulder, tail = detect_peaks_tof(
        gaussian(x, 200, 3) + 0.45 * gaussian(x, 209, 3) + tailed, detection_min_idx=0
    )
    assert abs(left.time - 200) < 1 and abs(shoulder.time - 209) < 1.5
    assert left.right_bound < shoulder.left_bound
    assert 204 <= left.right_bound <= 207
    assert 598 < tail.time < 603
    assert 16 <= tail.right_bound - 600 <= 23
    assert 8 <= 600 - tail.left_bound <= 13


def test_spike_ripple_and_damped_ringing_leave_real_weak_neighbor():
    x = np.arange(1200)
    signal = (
        100 * gaussian(x, 300, 3)
        + 11 * gaussian(x, 313, 2)
        + 5 * gaussian(x, 326, 2)
        - 9 * gaussian(x, 319, 2)
        - 6 * gaussian(x, 306.5, 2)
        + 0.6 * gaussian(x, 360, 3)
    )
    signal[700] = 250
    peaks = detect_peaks_tof(signal, detection_min_idx=0)
    assert [p.index for p in peaks] == [300, 360]
    ripple = 0.3 * np.sin(x / 15) + gaussian(x, 450, 2)
    assert [p.index for p in detect_peaks_tof(ripple, detection_min_idx=0)] == [450]


def test_joint_recovers_transients_lost_in_sum_and_rejects_impulse():
    rng = np.random.default_rng(405)
    x = np.arange(1200)
    scans = rng.normal(0, 1, (24, len(x)))
    scans += 0.95 * gaussian(x, 350, 3)
    scans[2] += 5 * gaussian(x, 700, 3)
    scans[[3, 5]] += 3 * gaussian(x, 900, 3)
    scans[1, 100] += 100
    single = detect_peaks_tof(scans.sum(0), detection_min_idx=0)
    assert all(abs(p.index - t) > 3 for t in (700, 900) for p in single)
    config = PeakDetectionConfig(detection_min_idx=0)
    result = detect_peaks_joint(scans, peak_config=config)
    near = {c: [e for e in result.evidence if abs(e.time - c) < 3] for c in (350, 700, 900)}
    assert all(len(items) == 1 for items in near.values())
    assert near[350][0].source == "sum"
    assert near[700][0].source == "localized" and near[700][0].source_row == 2
    assert {3, 5} <= set(near[900][0].supporting_rows)
    assert near[900][0].conditional_snr > 0
    assert all(abs(p.index - 100) > 3 for p in result.peaks)
    assert all(a.right_bound < b.left_bound for a, b in pairwise(result.peaks))
    assert geometry(detect_peaks_joint(scans / 12, peak_config=config).peaks) == geometry(result.peaks)
    assert geometry(detect_peaks_joint(scans[:1], peak_config=config).peaks) == geometry(
        detect_peaks_tof(scans[0], detection_min_idx=0)
    )


def test_invalid_or_empty_input_and_roi_limits():
    assert detect_peaks_tof([], detection_min_idx=0) == []
    assert detect_peaks_tof(np.ones(40), detection_min_idx=0) == []
    assert detect_peaks_tof(np.arange(5), start_idx=4, end_idx=2, detection_min_idx=0) == []
    with pytest.raises(ValueError, match="finite"):
        detect_peaks_tof([1, np.nan, 2])
    with pytest.raises(ValueError, match="snr"):
        detect_peaks_tof([0, 1, 0], tof_min_snr=-1)
    with pytest.raises(ValueError, match="matrix"):
        detect_peaks_joint(np.arange(12))


def test_weak_peak_requires_local_series_evidence():
    x = np.arange(1600)
    centers = np.rint(60 * 1.003355 * np.arange(2, 24)).astype(int)
    weak = centers[10]
    y = np.ones(len(x))
    for center in centers:
        y += np.rint((2 if center == weak else 40) * gaussian(x, center, 2))

    def candidates(mass_per_bin):
        return profile_candidates(y, offset=1, start=0, calibration=Calibration(0, mass_per_bin, 0), min_snr=4)[0]

    found = {item.peak.index: item.snr for item in candidates(1 / 60)}
    assert 2.8 <= found[weak] < 4
    # With the same counts and no consistent nominal-mass series, only
    # the independently significant lines should survive.
    uncorroborated = {item.peak.index for item in candidates(1 / 85)}
    assert uncorroborated == set(centers) - {weak}


def test_high_snr_lobe_with_depressed_apex_survives_matched_scale_curvature():
    x = np.arange(1500)
    peak = 1280
    y = np.ones(len(x))
    for center in [*range(150, 1100, 120), peak]:
        y += np.rint(40 * gaussian(x, center, 2.8))
    # A central counting fluctuation changes the fine-profile curvature sign.
    y[np.abs(x - peak) <= 1] = np.rint(0.45 * y[np.abs(x - peak) <= 1])
    found = detect_peaks_by_algorithm(y, time_offset=12000, detection_min_idx=0)
    assert [p.index for p in found if abs(p.index - peak) <= 10] == [peak]


def test_raw_profile_fit_recovers_sub_bin_centers_and_asymmetric_feet():
    x = np.arange(1400)
    centers = np.array([170.3, 381.7, 617.2, 842.65, 1133.4])
    y = sum(40 * gaussian(x, c, 2.5) for c in centers)
    tail_center = 1260
    y += 50 * np.exp(-0.5 * ((x - tail_center) / np.where(x < tail_center, 3, 6)) ** 2)
    y += np.random.default_rng(801).normal(0, 0.2, len(x))
    found = detect_peaks_tof(y, detection_min_idx=0, time_offset=1)
    for center in centers:
        pk = min(found, key=lambda p: abs(p.index - center))
        assert pk.time == pytest.approx(center + 1, abs=0.12)
        assert pk.left_bound == pytest.approx(center - 1.5 * 2.355 * 2.5 - 2, abs=1.5)
        assert pk.right_bound == pytest.approx(center + 1.5 * 2.355 * 2.5 + 2, abs=1.5)
    tail = min(found, key=lambda p: abs(p.index - tail_center))
    assert tail.left_bound == pytest.approx(tail_center - 1.5 * 2.355 * 3 - 2, abs=1.5)
    assert tail.right_bound == pytest.approx(tail_center + 1.5 * 2.355 * 6 + 2, abs=1.5)


def test_factory_configs_and_project_settings_use_tof_default():
    from bl03u_masstool.core.config import PROJECT_ROOT, load_peak_detection_config
    from bl03u_masstool.core.project_settings import ProjectSettings, load_project_settings

    assert PeakDetectionConfig().algorithm == ProjectSettings().peak_algorithm == "tof_physics"
    for directory in (PROJECT_ROOT / "config", PROJECT_ROOT / "src/bl03u_masstool/resources/config"):
        assert load_peak_detection_config(directory / "peak_detection.yaml").algorithm == "tof_physics"
        assert load_project_settings(directory / "project.yaml").to_peak_detection_config().algorithm == "tof_physics"


@pytest.mark.parametrize("negative", [False, True])
def test_one_count_bump_on_a_count_lattice_has_finite_low_snr(negative):
    y = np.full(256, 2.0)
    y[120:123] = 3
    if negative:
        y[15] = -1
    for scale in (1, 1 / 12, 0.1, 10):
        candidates, _ = profile_candidates(
            y * scale, offset=1, start=0, calibration=Calibration(), min_snr=0.1,
        )
        bump, = [c for c in candidates if 120 <= c.peak.index <= 122]
        assert 0.1 < bump.snr < 2
        assert detect_peaks_by_algorithm(y * scale, detection_min_idx=0) == []


def test_dispatch_rejects_misspelled_detector_option():
    with pytest.raises(TypeError, match="unexpected keyword argument 'tof_min_scr'"):
        detect_peaks_by_algorithm([1, 2, 3], tof_min_scr=10)

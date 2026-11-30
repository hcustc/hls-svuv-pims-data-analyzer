import sqlite3

import numpy as np
import pandas as pd
import pytest

from bl03u_masstool.core.calibration import Calibration, fit_quadratic_calibration
from bl03u_masstool.core.cwt_peak_detection import CwtPeakDetectionConfig, detect_peaks_cwt
from bl03u_masstool.core.config import load_calibration_config, load_calibration_points, species_database_path
from bl03u_masstool.core.integration import integrate_peak, load_peak_config
from bl03u_masstool.core.isotope import (
    calculate_isotope_distribution,
    formula_monoisotopic_mass,
    formula_nominal_mass,
    generate_formula_candidates,
    parse_element_count_ranges,
    parse_formula,
)
from bl03u_masstool.core.nist_webbook import (
    NistWebBookClient,
    infer_nist_search_type,
    parse_ionization_energy_determinations,
    parse_ionization_energy_summary,
    pick_evaluated_ie,
)
from bl03u_masstool.core.normalization import extract_light_intensity
from bl03u_masstool.core import peak_detection as peak_detection_module
from bl03u_masstool.core.peak_detection import (
    GaussianFit,
    Peak,
    detect_peaks_ensemble,
    detect_peaks_in_range,
    detect_peaks_prominence,
    fit_gaussian,
)
from bl03u_masstool.core.peak_ranges import load_peak_ranges
from bl03u_masstool.core.pie_analysis import (
    analyze_pie_folder,
    build_pie_curves,
    fit_species_combination_with_curve,
    load_species_database,
    save_species_database_sqlite,
)
from bl03u_masstool.core.temperature_scan import (
    analyze_temperature_folder,
    build_temperature_curves,
    classify_temperature_curve,
    compute_kr_expansion_factors,
)


def test_peak_detection_detects_simple_peak():
    y = [0.0] * 20 + [1.0, 4.0, 10.0, 4.0, 1.0] + [0.0] * 20
    peaks = detect_peaks_in_range(
        y,
        calibration=Calibration(a=0, b=1, c=0),
        detection_min_idx=0,
        min_intensity=3,
        threshold_end=0.5,
    )
    assert len(peaks) == 1
    assert peaks[0].mz == peaks[0].time


def test_legacy_peak_bounds_do_not_expand_to_full_positive_baseline():
    y = np.full(200, 10.0)
    y[97:104] += [1.0, 3.0, 8.0, 25.0, 8.0, 3.0, 1.0]

    peaks = detect_peaks_in_range(
        y,
        calibration=Calibration(a=0, b=1, c=0),
        detection_min_idx=0,
        min_intensity=20,
        threshold_end=2,
        nearby_peak_window=30,
        duplicate_window=20,
        gaussian_window_max=30,
        boundary_padding=2,
    )

    assert len(peaks) == 1
    assert peaks[0].left_bound <= peaks[0].index <= peaks[0].right_bound
    assert peaks[0].right_bound - peaks[0].left_bound < 160
    assert peaks[0].left_bound > 0
    assert peaks[0].right_bound < len(y) - 1


def test_prominence_peak_bounds_do_not_expand_to_full_positive_baseline():
    y = np.full(200, 10.0)
    y[97:104] += [1.0, 3.0, 8.0, 25.0, 8.0, 3.0, 1.0]

    peaks = detect_peaks_prominence(
        y,
        calibration=Calibration(a=0, b=1, c=0),
        detection_min_idx=0,
        min_intensity=5,
        threshold_end=2,
        prominence_ratio=0.05,
        min_peak_width=1,
        max_peak_width=30,
        baseline_window=21,
        smoothing_window=3,
    )

    assert len(peaks) == 1
    assert peaks[0].left_bound <= peaks[0].index <= peaks[0].right_bound
    assert peaks[0].right_bound - peaks[0].left_bound < 160
    assert peaks[0].left_bound > 0
    assert peaks[0].right_bound < len(y) - 1


def test_integrate_peak_falls_back_when_gaussian_area_is_zero():
    y = [0.0] * 100
    y[42] = 46.0
    y[43] = 30.0
    y[44] = 8.0
    y[45] = 2.0
    peak = Peak(
        index=50,
        time=50.0,
        mz=84.0,
        intensity=0.0,
        fwhm=21.0,
        left_bound=40,
        right_bound=61,
        is_auto=False,
    )

    assert integrate_peak(y, peak, prefer_gaussian=True) == pytest.approx(
        integrate_peak(y, peak, prefer_gaussian=False)
    )
    assert integrate_peak(y, peak, prefer_gaussian=True) > 0


def test_prominence_peak_detection_handles_baseline_and_noise():
    y = [5.0] * 20 + [5.5, 8.0, 18.0, 8.0, 5.5] + [5.0] * 20
    peaks = detect_peaks_prominence(
        y,
        calibration=Calibration(a=0, b=1, c=0),
        detection_min_idx=0,
        min_intensity=3,
        threshold_end=0.5,
        baseline_window=11,
        smoothing_window=3,
        prominence_ratio=0.05,
        min_peak_width=1,
        max_peak_width=10,
    )
    assert len(peaks) == 1
    assert abs(peaks[0].time - 22) < 0.75
    assert peaks[0].mz == peaks[0].time


def test_gaussian_fit_stays_local_on_sloped_baseline():
    x = np.arange(160, dtype=float)
    y = 20.0 + 0.2 * x + 35.0 * np.exp(-0.5 * ((x - 80.0) / 4.0) ** 2)

    fit = fit_gaussian(y, center_idx=80, window_size=25)

    assert fit is not None
    assert abs(fit.mean - 80.0) < 1.0
    assert fit.amplitude > 0
    assert 5.0 < fit.fwhm < 15.0


def test_prominence_keeps_weak_peak_when_another_peak_is_much_stronger():
    x = np.arange(500, dtype=float)
    y = (
        3.0
        + 1200.0 * np.exp(-0.5 * ((x - 130.0) / 4.0) ** 2)
        + 8.0 * np.exp(-0.5 * ((x - 370.0) / 4.0) ** 2)
    )

    peaks = detect_peaks_prominence(
        y,
        calibration=Calibration(a=0, b=1, c=0),
        detection_min_idx=0,
        min_intensity=2.0,
        prominence_ratio=0.02,
        baseline_window=101,
        smoothing_window=5,
        duplicate_window=10,
        min_peak_width=1,
        max_peak_width=30,
    )

    assert len(peaks) == 2
    assert peaks[0].time == pytest.approx(130.0, abs=0.5)
    assert peaks[1].time == pytest.approx(370.0, abs=0.5)


def test_ensemble_votes_count_distinct_algorithms(monkeypatch):
    duplicate_peaks = [
        Peak(index=22, time=22.0, mz=22.0, intensity=10.0, fwhm=2.0, left_bound=21, right_bound=23),
        Peak(index=23, time=23.0, mz=22.1, intensity=9.0, fwhm=2.0, left_bound=22, right_bound=24),
    ]

    monkeypatch.setattr(peak_detection_module, "detect_peaks_in_range", lambda *args, **kwargs: duplicate_peaks)
    monkeypatch.setattr(peak_detection_module, "detect_peaks_prominence", lambda *args, **kwargs: [])

    peaks = detect_peaks_ensemble(
        [1.0] * 50,
        calibration=Calibration(a=0, b=1, c=0),
        detection_min_idx=0,
        use_legacy=True,
        use_prominence=True,
        use_cwt=False,
        vote_threshold=1.0,
        min_intensity_for_single_vote=100.0,
        mz_tolerance=0.2,
    )

    assert peaks == []


def test_ensemble_default_vote_threshold_means_two_of_three(monkeypatch):
    shared_peak = Peak(index=22, time=22.0, mz=22.0, intensity=10.0, fwhm=2.0, left_bound=21, right_bound=23)

    monkeypatch.setattr(peak_detection_module, "detect_peaks_in_range", lambda *args, **kwargs: [])
    monkeypatch.setattr(peak_detection_module, "detect_peaks_prominence", lambda *args, **kwargs: [shared_peak])
    monkeypatch.setattr(
        peak_detection_module,
        "detect_peaks_by_algorithm",
        lambda *args, **kwargs: [shared_peak] if kwargs.get("algorithm") == "cwt" else [],
    )

    peaks = detect_peaks_ensemble(
        [1.0] * 50,
        calibration=Calibration(a=0, b=1, c=0),
        detection_min_idx=0,
        use_legacy=True,
        use_prominence=True,
        use_cwt=True,
        vote_threshold=0.667,
        min_intensity_for_single_vote=100.0,
        mz_tolerance=0.2,
    )

    assert len(peaks) == 1
    assert peaks[0].mz == pytest.approx(22.0)


def test_ensemble_clustering_does_not_chain_distant_endpoints():
    labelled = [
        ("legacy", Peak(10, 10.0, 10.0, 10.0, 2.0, 9, 11)),
        ("prominence", Peak(10, 10.0, 10.15, 10.0, 2.0, 9, 11)),
        ("cwt", Peak(10, 10.0, 10.30, 10.0, 2.0, 9, 11)),
    ]

    clusters = peak_detection_module._cluster_algorithm_peaks_by_mz(labelled, tolerance=0.2)

    assert [len(cluster) for cluster in clusters] == [2, 1]


def test_ensemble_rejects_one_sample_spike_even_with_multiple_votes(monkeypatch):
    y = np.ones(60, dtype=float)
    y[30] = 50.0
    spike = Peak(index=30, time=30.0, mz=30.0, intensity=50.0, fwhm=1.0, left_bound=29, right_bound=31)

    monkeypatch.setattr(peak_detection_module, "detect_peaks_in_range", lambda *args, **kwargs: [spike])
    monkeypatch.setattr(peak_detection_module, "detect_peaks_prominence", lambda *args, **kwargs: [spike])

    peaks = detect_peaks_ensemble(
        y,
        calibration=Calibration(a=0, b=1, c=0),
        detection_min_idx=0,
        use_legacy=True,
        use_prominence=True,
        use_cwt=False,
        vote_threshold=1.0,
    )

    assert peaks == []


def test_cwt_peak_detection_handles_multiscale_peaks():
    x = np.arange(120, dtype=float)
    y = (
        3.0
        + 0.02 * x
        + 25.0 * np.exp(-0.5 * ((x - 40) / 3) ** 2)
        + 16.0 * np.exp(-0.5 * ((x - 82) / 6) ** 2)
    )
    config = CwtPeakDetectionConfig(
        window_size=5,
        poly_order=2,
        prominence_ratio=0.08,
        min_peak_distance=20,
        min_peak_width=2,
        max_peak_width=30,
        wavelet_widths=tuple(range(1, 18)),
        baseline_window_factor=8,
    )

    peaks = detect_peaks_cwt(y, calibration=Calibration(a=0, b=1, c=0), config=config)

    assert len(peaks) == 2
    assert abs(peaks[0].time - 40) < 1
    assert abs(peaks[1].time - 82) < 1
    assert peaks[0].left_bound < peaks[0].time < peaks[0].right_bound
    assert peaks[1].left_bound < peaks[1].time < peaks[1].right_bound


def test_extract_light_intensity_supports_io_and_beam_current():
    metadata = ["IO:52.262221 nA", "Beam Current:395.172mA"]
    assert extract_light_intensity(metadata, "io") == 52.262221
    assert extract_light_intensity(metadata, "beam_current") == 395.172


def test_integrate_peak_refits_gaussian_on_current_spectrum():
    peak = Peak(
        index=22,
        time=22.0,
        mz=22.0,
        intensity=100.0,
        fwhm=6.0,
        left_bound=20,
        right_bound=24,
        gaussian_params=GaussianFit(amplitude=1000.0, mean=22.0, std_dev=2.0, fwhm=4.7, baseline=0.0),
    )
    assert integrate_peak([0.0] * 50, peak, prefer_gaussian=True) == 0.0


def test_cwt_uses_global_sample_indices_with_separate_time_axis_and_offset():
    x = np.arange(100)
    y = 50 * np.exp(-0.5 * ((x - 50) / 4) ** 2)
    y[[5, 10, 15]] = [np.nan, np.inf, -np.inf]
    config = CwtPeakDetectionConfig(baseline_method="min", prominence_ratio=0.2)
    peak, = detect_peaks_cwt(y, start_idx=200, time_values=1000 + 2.5 * x, time_offset=25, config=config)
    assert peak.index == 250
    assert peak.gaussian_params.mean == pytest.approx(250, abs=0.1)
    assert peak.time == pytest.approx(1150, abs=0.25)
    assert 200 <= peak.left_bound < peak.index < peak.right_bound < 300


def test_legacy_peak_detection_skips_index_zero_and_sanitizes_adjacent_nan():
    values = np.zeros(80)
    values[0] = 100
    values[39:42] = [np.nan, 15, 0]
    peaks = detect_peaks_in_range(values, detection_min_idx=0)
    assert [peak.index for peak in peaks] == [40]


def test_configured_integration_intersects_requested_window_with_data():
    from bl03u_masstool.core.integration import integrate_by_config

    windows = {
        name: {"Start": left, "End": right}
        for name, left, right in [
            ("partial", -2, 1), ("beyond", 8, 20), ("before", -5, -2),
            ("reversed", 2, 1), ("full", -5, 9),
        ]
    }
    assert integrate_by_config([2, 8, 10], windows, mode="height") == {
        "partial": 8, "beyond": 0, "before": 0, "reversed": 0, "full": 10,
    }
    assert integrate_by_config([2, 8, 10], windows)["partial"] == pytest.approx(0.05)


def test_manual_ranges_allow_structured_extra_metadata(tmp_path):
    path = tmp_path / "peaks.yaml"
    path.write_text(
        "peaks:\n  - mz: 22\n    start: 21\n    end: 23\n"
        "    tags: [a, b]\n    source: {file: source.txt}\n", encoding="utf-8",
    )
    peak, = load_peak_ranges(path)
    assert (peak.mz, peak.left_bound, peak.right_bound) == (22, 21, 23)

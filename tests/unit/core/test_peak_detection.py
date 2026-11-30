
import numpy as np
import pytest

from bl03u_masstool.core.integration import integrate_peak
from bl03u_masstool.core.normalization import extract_light_intensity
from bl03u_masstool.core.peak_detection import (
    GaussianFit,
    Peak,
    fit_gaussian,
)
from bl03u_masstool.core.peak_ranges import load_peak_ranges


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


def test_gaussian_fit_stays_local_on_sloped_baseline():
    x = np.arange(160, dtype=float)
    y = 20.0 + 0.2 * x + 35.0 * np.exp(-0.5 * ((x - 80.0) / 4.0) ** 2)

    fit = fit_gaussian(y, center_idx=80, window_size=25)

    assert fit is not None
    assert abs(fit.mean - 80.0) < 1.0
    assert fit.amplitude > 0
    assert 5.0 < fit.fwhm < 15.0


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

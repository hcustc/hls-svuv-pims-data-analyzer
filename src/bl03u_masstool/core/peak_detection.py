from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, curve_fit

from .calibration import DEFAULT_CALIBRATION, Calibration
from .config import DEFAULT_PEAK_ALGORITHM, normalize_peak_algorithm

_RETIRED_DETECTOR_OPTIONS = frozenset({
    "threshold_end", "min_intensity", "nearby_peak_window", "duplicate_window",
    "weak_tail_early_window", "weak_tail_late_window", "weak_tail_ratio",
    "gaussian_window_max", "gaussian_boundary_scale", "boundary_padding",
    "prominence_ratio", "smoothing_window", "smoothing_poly_order", "baseline_window",
    "baseline_percentile", "min_peak_width", "max_peak_width", "cwt_snr_threshold",
    "cwt_wavelet_max_width", "weak_tail_cutoff_idx", "vote_threshold",
    "min_intensity_for_single_vote", "mz_tolerance",
})


@dataclass
class GaussianFit:
    amplitude: float
    mean: float
    std_dev: float
    fwhm: float
    baseline: float


@dataclass
class Peak:
    index: int
    time: float
    mz: float
    intensity: float
    fwhm: float
    left_bound: int
    right_bound: int
    is_auto: bool = True
    gaussian_params: GaussianFit | None = None
    species: str = "Unknown"

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.gaussian_params is not None:
            data["gaussian_params"] = asdict(self.gaussian_params)
        return data


def gaussian(x, amplitude: float, mean: float, std_dev: float, baseline: float):
    return amplitude * np.exp(-((x - mean) ** 2) / (2 * std_dev**2)) + baseline


def fit_gaussian(
    y_data: Iterable[float],
    center_idx: int,
    window_size: int = 20,
) -> GaussianFit | None:
    """Fit a local Gaussian without allowing the optimizer to leave the peak.

    The old unconstrained fit could return negative amplitudes, extremely wide
    peaks, or centers hundreds of samples away from ``center_idx`` on sloping
    baselines.  Those values then contaminated calibration, clustering, and
    integration.  The bounds below intentionally describe only a *local* peak.
    """
    data = np.asarray(y_data, dtype=float)
    if data.size == 0:
        return None
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    center_idx = max(0, min(int(center_idx), data.size - 1))
    window_size = max(2, int(window_size))
    start_idx = max(0, int(center_idx) - int(window_size))
    end_idx = min(len(data), int(center_idx) + int(window_size) + 1)
    x = np.arange(start_idx, end_idx, dtype=float)
    y = data[start_idx:end_idx]
    if len(x) < 5:
        return None
    edge_count = max(1, min(5, len(y) // 4))
    edge_values = np.concatenate((y[:edge_count], y[-edge_count:]))
    baseline_initial = float(np.median(edge_values))
    amplitude_initial = float(np.max(y) - baseline_initial)
    data_range = float(np.ptp(y))
    if not np.isfinite(amplitude_initial) or amplitude_initial <= max(np.finfo(float).eps, data_range * 1e-6):
        return None
    local_max_pos = int(np.argmax(y))
    support_level = baseline_initial + 0.10 * amplitude_initial
    if (
        0 < local_max_pos < len(y) - 1
        and y[local_max_pos - 1] < support_level
        and y[local_max_pos + 1] < support_level
    ):
        return None

    half_height = baseline_initial + amplitude_initial * 0.5
    above_half = np.flatnonzero(y >= half_height)
    if above_half.size >= 2:
        std_initial = max(0.5, float(above_half[-1] - above_half[0]) / 2.354820045)
    else:
        std_initial = min(3.0, max(0.5, window_size / 3.0))

    max_center_shift = max(1.5, min(float(window_size) * 0.5, 8.0))
    mean_lower = max(float(start_idx), float(center_idx) - max_center_shift)
    mean_upper = min(float(end_idx - 1), float(center_idx) + max_center_shift)
    std_upper = max(1.0, min(float(window_size), float(len(y) - 1) / 2.0))
    baseline_margin = max(data_range, abs(baseline_initial) * 0.5, 1.0)
    try:
        initial = [amplitude_initial, float(center_idx), min(std_initial, std_upper), baseline_initial]
        lower_bounds = [0.0, mean_lower, 0.35, float(np.min(y) - baseline_margin)]
        upper_bounds = [
            max(amplitude_initial * 5.0, data_range * 5.0, 1.0),
            mean_upper,
            std_upper,
            float(np.max(y) + baseline_margin),
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            params, _ = curve_fit(
                gaussian,
                x,
                y,
                p0=initial,
                bounds=(lower_bounds, upper_bounds),
                maxfev=10000,
            )
        amplitude, mean, std_dev, baseline = [float(v) for v in params]
        if amplitude <= 0 or std_dev <= 0 or abs(mean - center_idx) > max_center_shift + 1e-6:
            return None
        fitted = gaussian(x, amplitude, mean, std_dev, baseline)
        residual_error = float(np.sum((y - fitted) ** 2))
        flat_error = float(np.sum((y - np.mean(y)) ** 2))
        if not np.all(np.isfinite(fitted)) or flat_error <= 0 or residual_error >= flat_error * 0.98:
            return None
        fwhm = float(2 * np.sqrt(2 * np.log(2)) * std_dev)
        if fwhm > 2.0 * window_size:
            return None
        return GaussianFit(amplitude=amplitude, mean=mean, std_dev=std_dev, fwhm=fwhm, baseline=baseline)
    except Exception:
        return None


def add_manual_peak(
    y_data: Iterable[float],
    left_idx: int,
    right_idx: int,
    *,
    calibration: Calibration = DEFAULT_CALIBRATION,
    time_offset: float = 0.0,
) -> Peak | None:
    data = np.asarray(list(y_data), dtype=float)
    if data.size == 0:
        return None
    left_idx = max(0, int(left_idx))
    right_idx = min(len(data) - 1, int(right_idx))
    if left_idx >= right_idx:
        return None
    region = data[left_idx : right_idx + 1]
    max_idx = int(np.argmax(region) + left_idx)
    fit = fit_gaussian(data, max_idx)
    return Peak(
        index=max_idx,
        time=float(max_idx + time_offset),
        mz=float(calibration.tof_to_mz(max_idx + time_offset)),
        intensity=float(np.max(region)),
        fwhm=float(fit.fwhm if fit else 0),
        left_bound=left_idx,
        right_bound=right_idx,
        is_auto=False,
        gaussian_params=fit,
    )


def detect_peaks_by_algorithm(
    y_data: Iterable[float],
    *,
    algorithm: str = DEFAULT_PEAK_ALGORITHM,
    calibration: Calibration = DEFAULT_CALIBRATION,
    start_idx: int = 0,
    end_idx: int | None = None,
    detection_min_idx: int = 3000,
    time_offset: float = 0.0,
    tof_min_snr: float = 4.0,
    count_variance: np.ndarray | None = None,
    **deprecated_options: object,
) -> list[Peak]:
    """Detect peaks in array coordinates. Older configuration keys are ignored."""
    from .tof_peak_detection import detect_peaks_tof

    for name in deprecated_options:
        if name not in _RETIRED_DETECTOR_OPTIONS:
            raise TypeError(f"detect_peaks_by_algorithm() got an unexpected keyword argument {name!r}")
    normalize_peak_algorithm(algorithm)
    return detect_peaks_tof(
        y_data, calibration=calibration, start_idx=start_idx, end_idx=end_idx,
        detection_min_idx=detection_min_idx, time_offset=time_offset, tof_min_snr=tof_min_snr,
        count_variance=count_variance,
    )


def peaks_to_dataframe(peaks: Iterable[Peak]) -> pd.DataFrame:
    rows = [
        {
            "Species": peak.species,
            "flight_time": peak.time,
            "mz": peak.mz,
            "intensity": peak.intensity,
            "fwhm": peak.fwhm,
            "left_bound": peak.left_bound,
            "right_bound": peak.right_bound,
            "type": "auto" if peak.is_auto else "manual",
        }
        for peak in peaks
    ]
    return pd.DataFrame(rows)

from __future__ import annotations

import logging
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .calibration import Calibration
from .integration import integrate_peaks_with_method, resolve_integration_method
from .normalization import extract_light_intensity
from .peak_ranges import load_peak_ranges, peak_ranges_to_peaks
from .peak_detection import detect_peaks_by_algorithm
from .spectrum_io import Spectrum, find_filename_replicate_groups, filename_replicate_key, list_spectrum_files, read_spectrum


logger = logging.getLogger(__name__)


TEMPERATURE_CURVE_CLASS_LABELS = {
    "formation": "生成(升高)",
    "consumption": "消耗(减少)",
    "intermediate": "中间体(先升后降低)",
    "unclassified": "暂未区分",
}

PRODUCT_LIKE_TEMPERATURE_CURVE_CLASSES = {"formation", "intermediate"}
TemperatureCurveKey = int | float


def group_energies_by_tolerance(energies: list[float], tolerance: float = 0.01) -> dict[float, list[float]]:
    """按误差容忍度将能量值分组。

    Args:
        energies: 所有能量值列表
        tolerance: 误差容忍度（eV）

    Returns:
        {代表能量: [该组的所有能量值]}
        代表能量为该组的平均值，按升序排列
    """
    if not energies:
        return {}

    sorted_energies = sorted(set(energies))  # 去重并排序
    groups = {}

    for energy in sorted_energies:
        # 检查是否与已有的组匹配
        matched = False
        for group_key in groups:
            if abs(energy - group_key) <= tolerance:
                groups[group_key].append(energy)
                matched = True
                break

        # 如果没有匹配的组，创建新组
        if not matched:
            groups[energy] = [energy]

    # 重新计算每组的平均能量作为key
    result = {}
    for energies_in_group in groups.values():
        avg_energy = float(np.mean(energies_in_group))
        result[avg_energy] = energies_in_group

    return result


class TemperatureMetadataError(ValueError):
    """A source spectrum lacks metadata required for temperature analysis."""


class KrCorrectionError(ValueError):
    """A Kr reference or expansion factor cannot support finite correction."""


def _extract_metadata_number(
    metadata_lines: list[str],
    key_pattern: str,
    field: str,
    unit_pattern: str,
    *,
    positive: bool = False,
    fallback: float | None = None,
) -> float:
    """Read an explicit header scalar, never a number from unrelated text.

    Unit suffixes are optional and do not rescale values. A caller-supplied
    fallback is used only for an absent field, not to hide an invalid value.
    """
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    requirement = "a finite positive value" if positive else "a finite value"
    for line in metadata_lines:
        header = re.fullmatch(
            rf"\s*{key_pattern}(?:\s*[:=]\s*|\s+(?=[+\-.\d]))(.*)", line, re.IGNORECASE,
        )
        if header is None:
            continue
        scalar = re.fullmatch(
            rf"\s*({number})\s*(?:{unit_pattern})?\s*", header.group(1), re.IGNORECASE,
        )
        if scalar is None:
            raise ValueError(f"invalid {field} metadata: expected {requirement} with a supported unit")
        value = float(scalar.group(1))
        if not np.isfinite(value) or (positive and value <= 0):
            raise ValueError(f"invalid {field} metadata: expected {requirement}")
        return value
    if fallback is not None:
        value = float(fallback)
        if np.isfinite(value) and (not positive or value > 0):
            return value
        raise ValueError(f"invalid {field} fallback: expected {requirement}")
    raise ValueError(f"missing {field} metadata")


def extract_temperature(metadata_lines: list[str], fallback: float | None = None) -> float:
    """Read finite Temperature metadata in Celsius, or an explicit fallback.

    Accept colon, equals, or whitespace separators and optional C/°C/℃/degC
    suffixes. Negative and zero Celsius values are valid.
    """
    return _extract_metadata_number(
        metadata_lines, "Temperature", "Temperature", r"°?\s*C|℃|degC", fallback=fallback,
    )


def extract_photon_energy(metadata_lines: list[str], fallback: float | None = None) -> float:
    """Read positive Energy/Photon Energy metadata in eV or an explicit fallback."""
    return _extract_metadata_number(
        metadata_lines, r"(?:Photon\s*)?Energy", "Energy", "eV",
        positive=True, fallback=fallback,
    )


def extract_io_current(metadata_lines: list[str], fallback: float = 1.0) -> float:
    return extract_light_intensity(metadata_lines, "io", fallback)


def _summarize_integration_methods(values) -> str:
    methods = sorted({str(value) for value in values if str(value)})
    if not methods:
        return ""
    if len(methods) == 1:
        return methods[0]
    return "mixed"


def _normalize_integration_method(value: str | None, *, prefer_gaussian: bool | None = None) -> str:
    return resolve_integration_method(
        value,
        prefer_gaussian=bool(prefer_gaussian),
    )


def _empty_temperature_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "temperature",
            "file",
            "io",
            "photon_energy",
            "light_source",
            "reference_temperature",
            "reference_source",
            "mz",
            "mz_rounded",
            "species",
            "raw_area",
            "integration_method",
            "photon_normalized_area",
            "expansion_lambda",
            "normalized_area",
            "area",
            "left_bound",
            "right_bound",
            "curve_class",
            "curve_class_label",
            "curve_class_reason",
        ]
    )


def analyze_temperature_folder(
    folder: str | Path,
    *,
    calibration: Calibration = Calibration(),
    algorithm: str = "legacy",
    threshold_end: float = 2,
    min_intensity: float = 3,
    prefer_gaussian: bool = True,
    integration_method: str | None = None,
    reference_mode: str = "sum",
    detection_min_idx: int = 3000,
    nearby_peak_window: int = 30,
    duplicate_window: int = 20,
    weak_tail_early_window: int = 90,
    weak_tail_late_window: int = 50,
    weak_tail_ratio: float = 5,
    gaussian_window_max: int = 30,
    gaussian_boundary_scale: float = 1.5,
    boundary_padding: int = 2,
    prominence_ratio: float = 0.005,
    smoothing_window: int = 5,
    smoothing_poly_order: int = 2,
    baseline_window: int = 301,
    baseline_percentile: float = 5.0,
    min_peak_width: int = 1,
    max_peak_width: int = 80,
    manual_peak_path: str | Path | None = None,
    photon_normalize: bool = False,
    kr_correct: bool = False,
    kr_mz: int = 84,
    mass_discrimination: float = 1.0,
    light_source: str = "io",
    expansion_factors: dict[float, float] | None = None,
    vote_threshold: float = 0.667,
    min_intensity_for_single_vote: float = 5.0,
    mz_tolerance: float = 0.2,
    cwt_snr_threshold: float = 0.02,
    cwt_wavelet_max_width: int = 30,
    weak_tail_cutoff_idx: int = 15000,
    temp_curve_class_change_threshold: float = 0.25,
    temp_curve_class_peak_fraction: float = 0.65,
    replicate_mode: str = "off",
    cache_curves: bool = False,
) -> pd.DataFrame:
    """Analyze a scan only when every spectrum has the required metadata.

    Raise TemperatureMetadataError with the file and field before integrating
    any spectrum if an axis or requested normalization input is unavailable.
    With photon normalization disabled, unavailable intensity is stored as NaN.
    KrCorrectionError rejects unusable Kr references, expansion factors, or
    corrected values instead of returning a curve with fabricated zero signals.
    """
    files = _iter_temperature_files(folder, (".txt",))
    source = light_source.lower()
    if source not in {"io", "beam_current"}:
        raise ValueError("light source must be 'io' or 'beam_current'")
    intensity_key, intensity_field = (
        ("IO", "IO") if source == "io" else (r"Beam\s*Current", "Beam Current")
    )
    replicate_mode = "sum" if replicate_mode == "sum" else "mean" if replicate_mode == "mean" else "off"
    filename_replicates = find_filename_replicate_groups(files) if replicate_mode != "off" else {}
    spectra = []
    for path in files:
        spectrum = read_spectrum(path, header_lines=10, trim_start=0)
        try:
            temperature = extract_temperature(spectrum.metadata_lines)
            photon_energy = extract_photon_energy(spectrum.metadata_lines)
            try:
                io_current = _extract_metadata_number(
                    spectrum.metadata_lines, intensity_key, intensity_field,
                    r"[numµμ]?A", positive=True,
                )
            except ValueError:
                if photon_normalize:
                    raise
                # A disabled correction does not require intensity, but its
                # absence must not appear as a measured current of one.
                io_current = float("nan")
        except ValueError as exc:
            raise TemperatureMetadataError(f"{path}: {exc}") from exc
        repeat_key = filename_replicate_key(path)
        uses_filename_grouping = repeat_key is not None and repeat_key in filename_replicates
        spectra.append((temperature, path, spectrum, io_current, photon_energy, uses_filename_grouping))
    if not spectra:
        return _empty_temperature_dataframe()

    if manual_peak_path:
        reference_peaks = peak_ranges_to_peaks(load_peak_ranges(manual_peak_path, calibration=calibration))
        ref_temperature = max(item[0] for item in spectra)
        reference_source = Path(manual_peak_path).name
    else:
        ref_temperature, ref_spectrum, reference_source = _build_reference_spectrum(spectra, reference_mode)
        reference_peaks = detect_peaks_by_algorithm(
            ref_spectrum.y,
            algorithm=algorithm,
            calibration=calibration,
            start_idx=0,
            end_idx=len(ref_spectrum.y) - 1,
            detection_min_idx=detection_min_idx,
            threshold_end=threshold_end,
            min_intensity=min_intensity,
            nearby_peak_window=nearby_peak_window,
            duplicate_window=duplicate_window,
            weak_tail_early_window=weak_tail_early_window,
            weak_tail_late_window=weak_tail_late_window,
            weak_tail_ratio=weak_tail_ratio,
            gaussian_window_max=gaussian_window_max,
            gaussian_boundary_scale=gaussian_boundary_scale,
            boundary_padding=boundary_padding,
            prominence_ratio=prominence_ratio,
            smoothing_window=smoothing_window,
            smoothing_poly_order=smoothing_poly_order,
            baseline_window=baseline_window,
            baseline_percentile=baseline_percentile,
            min_peak_width=min_peak_width,
            max_peak_width=max_peak_width,
            vote_threshold=vote_threshold,
            min_intensity_for_single_vote=min_intensity_for_single_vote,
            mz_tolerance=mz_tolerance,
            cwt_snr_threshold=cwt_snr_threshold,
            cwt_wavelet_max_width=cwt_wavelet_max_width,
            weak_tail_cutoff_idx=weak_tail_cutoff_idx,
        )

    configured_integration_method = _normalize_integration_method(
        integration_method,
        prefer_gaussian=prefer_gaussian,
    )
    rows = []
    for temperature, path, spectrum, io_current, photon_energy, uses_filename_grouping in spectra:
        integrated_peaks = integrate_peaks_with_method(
            spectrum.y,
            reference_peaks,
            prefer_gaussian=prefer_gaussian,
            integration_method=configured_integration_method,
        )
        for peak, (raw_area, actual_integration_method) in zip(reference_peaks, integrated_peaks):
            photon_area = raw_area / io_current if photon_normalize else raw_area
            rows.append(
                {
                    "temperature": temperature,
                    "file": path.name,
                    "io": io_current,
                    "photon_energy": photon_energy,
                    "light_source": light_source,
                    "replicate_mode": replicate_mode,
                    "replicate_grouping": "filename" if uses_filename_grouping else "temperature",
                    "replicate_warning": "",
                    "reference_temperature": ref_temperature,
                    "reference_source": reference_source,
                    "mz": peak.mz,
                    "mz_rounded": int(round(peak.mz)),
                    "species": peak.species,
                    "raw_area": raw_area,
                    "integration_method": actual_integration_method,
                    "photon_normalized_area": photon_area,
                    "expansion_lambda": 1.0,
                    "normalized_area": photon_area,
                    "area": photon_area,
                    "left_bound": peak.left_bound,
                    "right_bound": peak.right_bound,
                }
            )
    if not rows:
        return _empty_temperature_dataframe()
    result = pd.DataFrame(rows)
    normalized = _apply_temperature_normalization(
        result,
        kr_correct=kr_correct,
        kr_mz=kr_mz,
        mass_discrimination=mass_discrimination,
        expansion_factors=expansion_factors,
    )
    if not normalized.empty:
        normalized["file_count"] = normalized.groupby(["photon_energy", "temperature"])["file"].transform("nunique")
        fallback_mask = (
            (normalized["replicate_mode"].astype(str) != "off")
            &
            (normalized["file_count"] > 1)
            & (normalized["replicate_grouping"].astype(str) != "filename")
        )
        normalized.loc[fallback_mask, "replicate_warning"] = (
            "未识别到文件名末尾采集序号，已退回按温度分组的旧逻辑处理重复文件。"
        )
    curves = build_temperature_curves(
        normalized,
        relative_change_threshold=temp_curve_class_change_threshold,
        endpoint_peak_fraction=temp_curve_class_peak_fraction,
    )
    annotated = annotate_temperature_curve_groups(
        normalized,
        relative_change_threshold=temp_curve_class_change_threshold,
        endpoint_peak_fraction=temp_curve_class_peak_fraction,
        curves=curves,
    )
    if cache_curves:
        # The PyQt workflow consumes the same curves immediately after analysis.
        # DataFrame attrs keep this transient cache out of exported columns.
        for curve in curves.values():
            curve_rows = curve.get("rows")
            if not isinstance(curve_rows, pd.DataFrame):
                continue
            curve_rows = curve_rows.copy()
            curve_rows["curve_class"] = curve["curve_class"]
            curve_rows["curve_class_label"] = curve["curve_class_label"]
            curve_rows["curve_class_reason"] = curve["curve_class_reason"]
            curve["rows"] = curve_rows
        annotated.attrs["_bl03u_temperature_curves"] = curves
    return annotated


def _iter_temperature_files(folder: str | Path, suffixes: tuple[str, ...]) -> list[Path]:
    direct_files = list_spectrum_files(folder, suffixes)
    if direct_files:
        return direct_files

    root = Path(folder)
    nested_files: list[Path] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        nested_files.extend(
            path
            for path in sorted(child.iterdir())
            if path.is_file() and path.suffix.lower() in suffixes
        )
    return sorted(nested_files)


def _build_reference_spectrum(spectra: list[tuple], reference_mode: str) -> tuple[float, Spectrum, str]:
    if reference_mode == "max_temperature":
        ref_temperature, path, ref_spectrum, *_ = max(spectra, key=lambda item: item[0])
        return ref_temperature, ref_spectrum, path.name

    if reference_mode != "sum":
        raise ValueError("reference_mode must be 'sum' or 'max_temperature'")

    min_len = min(len(item[2].y) for item in spectra)
    if min_len == 0:
        raise ValueError("spectrum files contain no numeric data")
    y_sum = np.sum([item[2].y[:min_len] for item in spectra], axis=0)
    ref_temperature = max(item[0] for item in spectra)
    return (
        ref_temperature,
        Spectrum(
            x=np.arange(1, min_len + 1, dtype=float),
            y=y_sum,
            metadata_lines=[],
            path=None,
        ),
        "sum",
    )


def _validate_kr_column(
    rows: pd.DataFrame,
    column: str,
    *,
    kr_mz: int,
    label: str,
    positive: bool = True,
) -> None:
    """Reject an unusable Kr value before aggregation or division hides it."""
    values = pd.to_numeric(rows[column], errors="coerce").to_numpy(dtype=float)
    invalid = ~np.isfinite(values)
    if positive:
        invalid |= values <= 0
    positions = np.flatnonzero(invalid)
    if not len(positions):
        return
    row = rows.iloc[int(positions[0])]
    location = f"temperature {row['temperature']} C"
    if "photon_energy" in row and pd.notna(row["photon_energy"]):
        location += f", photon energy {row['photon_energy']} eV"
    if "file" in row and pd.notna(row["file"]):
        location += f", file {row['file']}"
    requirement = "finite and positive" if positive else "finite"
    raise KrCorrectionError(
        f"Kr m/z {kr_mz}: invalid {label} at {location}: {row[column]}; "
        f"expected a {requirement} value"
    )


def _apply_temperature_normalization(
    result: pd.DataFrame,
    *,
    kr_correct: bool,
    kr_mz: int,
    mass_discrimination: float,
    expansion_factors: dict | None = None,
) -> pd.DataFrame:
    if result.empty:
        return result
    normalized = result["photon_normalized_area"].astype(float).copy()
    result = result.copy()

    if kr_correct:
        if expansion_factors:
            energies = result["photon_energy"] if "photon_energy" in result.columns else None
            try:
                result["expansion_lambda"] = _map_expansion_factors(
                    result["temperature"],
                    expansion_factors,
                    energies=energies,
                )
            except (TypeError, ValueError) as exc:
                raise KrCorrectionError(f"Kr m/z {kr_mz}: invalid expansion factor table: {exc}") from exc
        else:
            kr_rows = result[result["mz_rounded"].astype(int) == int(kr_mz)]
            if kr_rows.empty:
                raise KrCorrectionError(f"Kr correction requested but m/z {kr_mz} is not present in peak ranges")
            group_keys = ["temperature"]
            multi_energy = "photon_energy" in result and result["photon_energy"].nunique() > 1
            if multi_energy:
                group_keys.insert(0, "photon_energy")
                kr_rows = pd.concat([
                    _select_kr_reference_peak_rows(group, kr_mz=kr_mz)
                    for _, group in kr_rows.groupby("photon_energy")
                ])
            else:
                kr_rows = _select_kr_reference_peak_rows(kr_rows, kr_mz=kr_mz)
            # Validate before taking the mean, which would silently skip a missing replicate.
            _validate_kr_column(kr_rows, "photon_normalized_area", kr_mz=kr_mz, label="reference signal")
            means = kr_rows.groupby(group_keys)["photon_normalized_area"].mean().sort_index()
            _validate_kr_column(means.rename("kr_signal").reset_index(), "kr_signal", kr_mz=kr_mz, label="mean reference signal")
            reference = means.groupby(level="photon_energy").transform("first") if multi_energy else means.iloc[0]
            factors = means / reference
            result["expansion_lambda"] = factors.reindex(result.set_index(group_keys).index).to_numpy()
        _validate_kr_column(result, "expansion_lambda", kr_mz=kr_mz, label="expansion factor")
        normalized = normalized / result["expansion_lambda"]
    else:
        result["expansion_lambda"] = 1.0

    denominator = float(mass_discrimination)
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("mass_discrimination must be positive and finite")
    # Missing or uncomputable signals are not measured zeros.
    result["normalized_area"] = normalized / denominator
    if kr_correct:
        _validate_kr_column(result, "normalized_area", kr_mz=kr_mz, label="corrected signal", positive=False)
    elif not np.isfinite(result["normalized_area"]).all():
        raise ValueError("temperature normalization produced non-finite signals; check input data and correction factors")
    result["area"] = result["normalized_area"]
    return result


_KR_ISOTOPE_EXACT_MASSES = {
    78: 77.92036494,
    80: 79.91637808,
    82: 81.91348273,
    83: 82.91412716,
    84: 83.91149773,
    86: 85.91061063,
}


def _select_kr_reference_peak_rows(
    kr_rows: pd.DataFrame,
    *,
    kr_mz: int,
) -> pd.DataFrame:
    """Select one resolved Kr peak instead of summing a nominal-mass collision."""
    if kr_rows.empty:
        return kr_rows.copy()

    working = kr_rows.copy()
    if (
        "temperature_peak_track" in working
        and working["temperature_peak_track"].notna().all()
    ):
        working["_kr_peak_identity"] = working["temperature_peak_track"].map(
            lambda value: f"track:{int(value)}"
        )
    elif all(
        column in working and working[column].notna().all()
        for column in ("left_bound", "right_bound")
    ):
        working["_kr_peak_identity"] = [
            f"bounds:{int(left)}:{int(right)}"
            for left, right in zip(working["left_bound"], working["right_bound"])
        ]
    else:
        working["_kr_peak_identity"] = pd.to_numeric(
            working["mz"],
            errors="coerce",
        ).map(lambda value: f"mz:{float(value):.9f}")

    identities = (
        working.groupby("_kr_peak_identity", as_index=False)
        .agg(mz=("mz", "mean"))
        .dropna(subset=["mz"])
    )
    if identities.empty:
        raise ValueError(f"Kr m/z {kr_mz} has no valid precise peak identity")
    if len(identities) == 1:
        selected_identity = str(identities.iloc[0]["_kr_peak_identity"])
    else:
        target_exact_mz = _KR_ISOTOPE_EXACT_MASSES.get(int(kr_mz), float(kr_mz))
        identities["_distance"] = (
            pd.to_numeric(identities["mz"], errors="coerce") - target_exact_mz
        ).abs()
        ordered = identities.sort_values(
            ["_distance", "mz", "_kr_peak_identity"],
            kind="stable",
        )
        if (
            len(ordered) > 1
            and abs(float(ordered.iloc[0]["_distance"]) - float(ordered.iloc[1]["_distance"]))
            <= 1e-12
        ):
            candidates = ", ".join(f"{float(value):.9g}" for value in ordered["mz"])
            raise ValueError(
                f"Kr nominal m/z {kr_mz} contains equally close precise peaks: {candidates}"
            )
        selected_identity = str(ordered.iloc[0]["_kr_peak_identity"])

    return working.loc[
        working["_kr_peak_identity"] == selected_identity
    ].drop(columns=["_kr_peak_identity"])


def _map_expansion_factors(
    temperatures: pd.Series,
    expansion_factors: dict,
    *,
    energies: pd.Series | None = None,
) -> pd.Series:
    factors = _coerce_expansion_factor_map(expansion_factors)
    if not factors:
        raise ValueError("Kr expansion factors are empty")

    multi_energy_factors = {
        float(key): value
        for key, value in factors.items()
        if isinstance(value, dict)
    }
    if multi_energy_factors:
        energy_keys = np.array(sorted(float(key) for key in multi_energy_factors), dtype=float)
        energy_values = (
            pd.Series([np.nan] * len(temperatures), index=temperatures.index, dtype=float)
            if energies is None
            else pd.to_numeric(energies, errors="coerce")
        )
        mapped = []
        for index, temperature in temperatures.astype(float).items():
            energy = (
                float(energy_values.loc[index])
                if index in energy_values.index and pd.notna(energy_values.loc[index])
                else np.nan
            )
            if np.isfinite(energy):
                nearest_energy = float(energy_keys[int(np.argmin(np.abs(energy_keys - energy)))])
            else:
                nearest_energy = float(energy_keys[0])
            mapped.append(
                _nearest_temperature_factor(
                    float(temperature),
                    multi_energy_factors.get(nearest_energy, {}),
                )
            )
        return pd.Series(mapped, index=temperatures.index, dtype=float)

    return pd.Series(
        [_nearest_temperature_factor(float(temperature), factors) for temperature in temperatures.astype(float)],
        index=temperatures.index,
        dtype=float,
    )


def _coerce_expansion_factor_map(expansion_factors: dict) -> dict:
    coerced: dict[float, float | dict[float, float]] = {}
    for key, value in (expansion_factors or {}).items():
        float_key = float(key)
        if not np.isfinite(float_key):
            raise ValueError("Kr expansion factor coordinates must be finite")
        if isinstance(value, dict):
            nested = {float(temp): float(lam) for temp, lam in value.items()}
            if not nested or float_key <= 0:
                raise ValueError(
                    f"Kr expansion curve at photon energy {float_key} eV requires "
                    "a positive energy and nonempty temperature data"
                )
            for temperature, factor in nested.items():
                if not np.isfinite(temperature) or not np.isfinite(factor) or factor <= 0:
                    raise ValueError(
                        f"Kr expansion factor at temperature {temperature} C, photon energy {float_key} eV: "
                        f"{factor}; expected a finite temperature and positive finite factor"
                    )
            coerced[float_key] = nested
        else:
            factor = float(value)
            if not np.isfinite(factor) or factor <= 0:
                raise ValueError(
                    f"Kr expansion factor at temperature {float_key} C: {factor}; "
                    "expected a positive finite factor"
                )
            coerced[float_key] = factor
    nested_count = sum(isinstance(value, dict) for value in coerced.values())
    if nested_count not in (0, len(coerced)):
        raise ValueError("Kr expansion factors cannot mix single-energy and multi-energy formats")
    return coerced


def _nearest_temperature_factor(temperature: float, factors: dict[float, float]) -> float:
    if not factors:
        return float("nan")
    factor_temperatures = np.array(sorted(float(key) for key in factors), dtype=float)
    factor_values = np.array([float(factors[temperature]) for temperature in factor_temperatures], dtype=float)
    nearest = int(np.argmin(np.abs(factor_temperatures - float(temperature))))
    return float(factor_values[nearest])


def classify_temperature_curve(
    temperatures,
    areas,
    *,
    min_points: int = 3,
    relative_change_threshold: float = 0.25,
    endpoint_peak_fraction: float = 0.65,
) -> dict:
    """Classify temperature curves by their coarse thermal trend."""
    x_values = np.asarray(temperatures, dtype=float)
    y_values = np.asarray(areas, dtype=float)
    valid = np.isfinite(x_values) & np.isfinite(y_values)
    x_values = x_values[valid]
    y_values = np.maximum(y_values[valid], 0.0)
    if x_values.size < min_points:
        return _curve_class_result("unclassified", "有效温度点不足")

    order = np.argsort(x_values)
    y_values = y_values[order]
    if y_values.size >= 3:
        y_smooth = (
            pd.Series(y_values)
            .rolling(window=3, center=True, min_periods=1)
            .median()
            .to_numpy(dtype=float)
        )
    else:
        y_smooth = y_values

    peak = float(np.max(y_values))
    trough = float(np.min(y_values))
    if peak <= 0:
        return _curve_class_result("unclassified", "曲线无正信号")
    dynamic_range = peak - trough
    if dynamic_range <= max(1e-12, peak * 0.05):
        return _curve_class_result("unclassified", "曲线变化幅度过小")

    edge_count = min(2, y_smooth.size)
    low_temp_signal = float(np.median(y_smooth[:edge_count]))
    high_temp_signal = float(np.median(y_smooth[-edge_count:]))
    peak_index = int(np.argmax(y_values))
    normalized_delta = (high_temp_signal - low_temp_signal) / peak
    first_is_peak_like = low_temp_signal >= endpoint_peak_fraction * peak
    last_is_peak_like = high_temp_signal >= endpoint_peak_fraction * peak
    peak_is_internal = 0 < peak_index < y_smooth.size - 1

    if (
        peak_is_internal
        and (peak - low_temp_signal) / peak >= relative_change_threshold
        and (peak - high_temp_signal) / peak >= relative_change_threshold
    ):
        return _curve_class_result("intermediate", "中间温度信号最高且两端明显降低")
    if normalized_delta >= relative_change_threshold and last_is_peak_like:
        return _curve_class_result("formation", "高温端信号明显高于低温端")
    if normalized_delta <= -relative_change_threshold and first_is_peak_like:
        return _curve_class_result("consumption", "低温端信号明显高于高温端")
    return _curve_class_result("unclassified", "趋势不满足升高、降低或中间体规则")


def _curve_class_result(curve_class: str, reason: str) -> dict:
    return {
        "curve_class": curve_class,
        "curve_class_label": TEMPERATURE_CURVE_CLASS_LABELS[curve_class],
        "curve_class_reason": reason,
    }


def annotate_temperature_curve_groups(
    result_df: pd.DataFrame,
    *,
    relative_change_threshold: float = 0.25,
    endpoint_peak_fraction: float = 0.65,
    curves: dict[TemperatureCurveKey, dict] | None = None,
) -> pd.DataFrame:
    """Add curve classification columns to temperature scan rows."""
    result = result_df.copy()
    if result.empty:
        for column in (
            "temperature_peak_track",
            "temperature_curve_key",
            "curve_class",
            "curve_class_label",
            "curve_class_reason",
        ):
            if column not in result:
                result[column] = []
        return result

    result["mz_rounded"] = result["mz"].round().astype(int)
    result = _assign_temperature_peak_tracks(result)
    if curves is None:
        curves = build_temperature_curves(
            result,
            relative_change_threshold=relative_change_threshold,
            endpoint_peak_fraction=endpoint_peak_fraction,
        )
    class_by_peak = {
        (
            int(curve.get("mz_rounded", curve.get("mz", round(float(curve_key))))),
            int(curve.get("temperature_peak_track", 0)),
        ): (
            curve_key,
            curve["curve_class"],
            curve["curve_class_label"],
            curve["curve_class_reason"],
        )
        for curve_key, curve in curves.items()
    }
    peak_identities = list(
        zip(
            result["mz_rounded"].astype(int),
            result["_temperature_peak_track"].astype(int),
        )
    )
    defaults = (
        np.nan,
        "unclassified",
        TEMPERATURE_CURVE_CLASS_LABELS["unclassified"],
        "",
    )
    annotations = [class_by_peak.get(identity, defaults) for identity in peak_identities]
    result["temperature_peak_track"] = [
        int(track) for track in result["_temperature_peak_track"]
    ]
    result["temperature_curve_key"] = [annotation[0] for annotation in annotations]
    result["curve_class"] = [annotation[1] for annotation in annotations]
    result["curve_class_label"] = [annotation[2] for annotation in annotations]
    result["curve_class_reason"] = [annotation[3] for annotation in annotations]
    result = result.drop(columns=["_temperature_peak_track"], errors="ignore")
    return result


def compute_kr_expansion_factors(
    folder: str | Path,
    *,
    calibration: Calibration = Calibration(),
    kr_mz: int = 84,
    manual_peak_path: str | Path | None = None,
    light_source: str = "io",
    threshold_end: float = 2,
    min_intensity: float = 3,
    prefer_gaussian: bool = True,
    integration_method: str | None = None,
    reference_mode: str = "sum",
    detection_min_idx: int = 3000,
    nearby_peak_window: int = 30,
    duplicate_window: int = 20,
    weak_tail_early_window: int = 90,
    weak_tail_late_window: int = 50,
    weak_tail_ratio: float = 5,
    gaussian_window_max: int = 30,
    gaussian_boundary_scale: float = 1.5,
    boundary_padding: int = 2,
    use_highest_energy: bool = False,
) -> pd.DataFrame:
    """计算Kr膨胀系数，自动处理多能量温度扫描数据。

    Args:
        use_highest_energy: 是否只返回最高能量组数据。默认 False，会按能量分别计算 λ(T)。

    Raises:
        TemperatureMetadataError: 光谱文件缺少必需的温度、光子能量或光强元数据，
            或这些元数据无效。
        KrCorrectionError: 没有可用于生成校准表的数据行，或所选能量组的 Kr 信号、
            生成的膨胀系数不是有限正数。
        ValueError: 未找到所选 Kr 通道、无法确定唯一的精确 Kr 峰，或分析参数、
            光谱数值数据无效。
    """
    result = analyze_temperature_folder(
        folder,
        calibration=calibration,
        threshold_end=threshold_end,
        min_intensity=min_intensity,
        prefer_gaussian=prefer_gaussian,
        integration_method=integration_method,
        reference_mode=reference_mode,
        detection_min_idx=detection_min_idx,
        nearby_peak_window=nearby_peak_window,
        duplicate_window=duplicate_window,
        weak_tail_early_window=weak_tail_early_window,
        weak_tail_late_window=weak_tail_late_window,
        weak_tail_ratio=weak_tail_ratio,
        gaussian_window_max=gaussian_window_max,
        gaussian_boundary_scale=gaussian_boundary_scale,
        boundary_padding=boundary_padding,
        manual_peak_path=manual_peak_path,
        photon_normalize=True,
        kr_correct=False,
        kr_mz=kr_mz,
        light_source=light_source,
    )
    kr_rows = result[result["mz_rounded"].astype(int) == int(kr_mz)].copy()
    if kr_rows.empty:
        raise ValueError(f"Kr m/z {kr_mz} was not found in the calibration folder")
    kr_rows = _select_kr_reference_peak_rows(kr_rows, kr_mz=kr_mz)

    return _build_kr_expansion_factor_table(kr_rows, use_highest_energy=use_highest_energy, kr_mz=kr_mz)


def _build_kr_expansion_factor_table(
    kr_rows: pd.DataFrame, *, use_highest_energy: bool = False, kr_mz: int = 84,
) -> pd.DataFrame:
    kr_rows = kr_rows.copy()
    kr_rows["temperature"] = pd.to_numeric(kr_rows["temperature"], errors="coerce")
    kr_rows["photon_normalized_area"] = pd.to_numeric(kr_rows["photon_normalized_area"], errors="coerce")
    kr_rows = kr_rows.dropna(subset=["temperature"])

    if kr_rows.empty:
        raise KrCorrectionError(f"Kr m/z {kr_mz}: no calibration rows with numeric temperatures")

    if "photon_energy" in kr_rows.columns:
        energy_values = pd.to_numeric(kr_rows["photon_energy"], errors="coerce")
        valid_energy_values = sorted(set(float(value) for value in energy_values.dropna() if float(value) > 0))
    else:
        valid_energy_values = []

    if valid_energy_values:
        energy_groups = group_energies_by_tolerance(valid_energy_values, tolerance=0.01)
        kr_rows["photon_energy"] = [
            _nearest_energy_group(float(value), energy_groups)
            if pd.notna(value) and float(value) > 0
            else np.nan
            for value in pd.to_numeric(kr_rows["photon_energy"], errors="coerce")
        ]
        kr_rows = kr_rows.dropna(subset=["photon_energy"])
        if kr_rows.empty:
            raise KrCorrectionError(f"Kr m/z {kr_mz}: no calibration rows with positive photon energies")
        if use_highest_energy:
            kr_rows = kr_rows[kr_rows["photon_energy"] == float(max(energy_groups.keys()))]

        _validate_kr_column(kr_rows, "photon_normalized_area", kr_mz=kr_mz, label="calibration reference signal")
        grouped = (
            kr_rows.groupby(["photon_energy", "temperature"], as_index=False)["photon_normalized_area"]
            .mean()
            .sort_values(["photon_energy", "temperature"])
        )
        rows = []
        for energy, energy_group in grouped.groupby("photon_energy", sort=True):
            kr_by_temperature = energy_group.set_index("temperature")["photon_normalized_area"].sort_index()
            rows.extend(_kr_expansion_rows_for_signal_series(
                kr_by_temperature, photon_energy=float(energy), kr_mz=kr_mz,
            ))
        return pd.DataFrame(rows)

    _validate_kr_column(kr_rows, "photon_normalized_area", kr_mz=kr_mz, label="calibration reference signal")
    kr_by_temperature = kr_rows.groupby("temperature")["photon_normalized_area"].mean().sort_index()
    return pd.DataFrame(_kr_expansion_rows_for_signal_series(kr_by_temperature, kr_mz=kr_mz))


def _nearest_energy_group(energy: float, energy_groups: dict[float, list[float]]) -> float:
    energy_centers = np.array(sorted(float(key) for key in energy_groups), dtype=float)
    return float(energy_centers[int(np.argmin(np.abs(energy_centers - float(energy))))])


def _kr_expansion_rows_for_signal_series(
    kr_by_temperature: pd.Series,
    *,
    photon_energy: float | None = None,
    kr_mz: int = 84,
) -> list[dict]:
    kr_by_temperature = kr_by_temperature.astype(float).sort_index()
    signals = pd.DataFrame({
        "temperature": kr_by_temperature.index,
        "kr_signal": kr_by_temperature.to_numpy(),
        "photon_energy": photon_energy,
    })
    _validate_kr_column(signals, "kr_signal", kr_mz=kr_mz, label="mean calibration signal")
    reference_temperature = float(kr_by_temperature.index.min())
    reference_signal = float(kr_by_temperature.loc[reference_temperature])
    signals["expansion_lambda"] = signals["kr_signal"] / reference_signal
    _validate_kr_column(signals, "expansion_lambda", kr_mz=kr_mz, label="calibration expansion factor")

    rows = []
    for temperature, signal in kr_by_temperature.items():
        row = {
            "temperature": float(temperature),
            "kr_signal": float(signal),
            "expansion_lambda": float(signal) / reference_signal,
            "reference_temperature": reference_temperature,
        }
        if photon_energy is not None:
            row["photon_energy"] = float(photon_energy)
            row["reference_energy"] = float(photon_energy)
        rows.append(row)
    return rows


def identify_product_energy_intervals(
    energy_curve_rows: pd.DataFrame | list[dict],
    *,
    product_classes: set[str] | None = None,
    max_gap: float | None = None,
) -> dict:
    """Summarize energies where one m/z shows product-like temperature behavior.

    ``energy_curve_rows`` is expected to contain one row per photon energy with
    at least ``energy`` and ``curve_class``. Product-like defaults to formation
    and intermediate temperature curves.
    """
    product_classes = product_classes or PRODUCT_LIKE_TEMPERATURE_CURVE_CLASSES
    rows = pd.DataFrame(energy_curve_rows).copy()
    if rows.empty:
        return {
            "intervals": [],
            "product_energies": [],
            "all_energies": [],
            "rows": pd.DataFrame(columns=["energy", "curve_class", "is_product_like"]),
        }

    if "energy" not in rows.columns:
        return {
            "intervals": [],
            "product_energies": [],
            "all_energies": [],
            "rows": pd.DataFrame(columns=["energy", "curve_class", "is_product_like"]),
        }

    rows["energy"] = pd.to_numeric(rows["energy"], errors="coerce")
    rows = rows.dropna(subset=["energy"]).sort_values("energy").reset_index(drop=True)
    if "curve_class" not in rows.columns:
        rows["curve_class"] = ""
    rows["curve_class"] = rows["curve_class"].astype(str)
    rows["is_product_like"] = rows["curve_class"].isin(product_classes)

    all_energies = [float(value) for value in rows["energy"].tolist()]
    product_energies = [float(value) for value in rows.loc[rows["is_product_like"], "energy"].tolist()]
    if not product_energies:
        return {
            "intervals": [],
            "product_energies": product_energies,
            "all_energies": all_energies,
            "rows": rows,
        }

    if max_gap is None:
        unique_energies = sorted(set(all_energies))
        gaps = [
            float(unique_energies[index + 1] - unique_energies[index])
            for index in range(len(unique_energies) - 1)
            if unique_energies[index + 1] > unique_energies[index]
        ]
        max_gap = max(gaps) * 1.5 if gaps else 0.0

    intervals: list[dict] = []
    start: float | None = None
    end: float | None = None
    interval_points: list[float] = []
    previous_energy: float | None = None
    for row in rows.itertuples(index=False):
        energy = float(row.energy)
        is_product_like = bool(row.is_product_like)
        has_gap = (
            previous_energy is not None
            and max_gap > 0
            and energy - previous_energy > max_gap + 1e-9
        )
        if not is_product_like or has_gap:
            if start is not None and end is not None:
                intervals.append({"start": start, "end": end, "energies": interval_points})
            start = end = None
            interval_points = []
        if is_product_like:
            if start is None:
                start = energy
                interval_points = [energy]
            else:
                interval_points.append(energy)
            end = energy
        previous_energy = energy
    if start is not None and end is not None:
        intervals.append({"start": start, "end": end, "energies": interval_points})

    return {
        "intervals": intervals,
        "product_energies": product_energies,
        "all_energies": all_energies,
        "rows": rows,
    }



def _temperature_peak_track_series(group: pd.DataFrame) -> pd.Series:
    """Assign stable resolved-peak tracks within one nominal-mass group.

    Temperature scans integrate a fixed reference-peak list, so a resolved peak
    keeps its order among neighbouring peaks even if calibrated m/z drifts
    slightly between temperatures. Peak bounds are preferred as the identity;
    ordered exact m/z is the fallback for older cached rows without bounds.
    """
    if group.empty:
        return pd.Series(dtype="int64", index=group.index)

    base = group.reset_index(drop=True).copy()
    base.attrs = {}
    base["_temperature_row_order"] = np.arange(len(base), dtype=int)
    axis_columns = ["temperature"]
    if (
        "scan_folder" in base
        and base["scan_folder"].nunique(dropna=False) > 1
    ):
        axis_columns.insert(0, "scan_folder")
    elif (
        "photon_energy" in base
        and pd.to_numeric(base["photon_energy"], errors="coerce").nunique(dropna=False) > 1
    ):
        axis_columns.insert(0, "photon_energy")

    has_complete_bounds = all(
        column in base.columns and base[column].notna().all()
        for column in ("left_bound", "right_bound")
    )
    identity_columns = (
        ["left_bound", "right_bound"] if has_complete_bounds else ["mz"]
    )
    identity_keys = [*axis_columns, *identity_columns]
    identities = base[identity_keys].drop_duplicates()
    if identity_columns == ["mz"]:
        identities["_peak_sort_mz"] = pd.to_numeric(
            identities["mz"],
            errors="coerce",
        )
    else:
        mz_means = (
            base.groupby(identity_keys, dropna=False, as_index=False)["mz"]
            .mean()
            .rename(columns={"mz": "_peak_sort_mz"})
        )
        identities = identities.merge(
            mz_means,
            on=identity_keys,
            how="left",
        )
    identities = identities.sort_values(
        [*axis_columns, "_peak_sort_mz", *identity_columns],
        kind="stable",
    )
    identities["_temperature_peak_track"] = identities.groupby(
        axis_columns,
        dropna=False,
        sort=False,
    ).cumcount()
    tracked = base.merge(
        identities[identity_keys + ["_temperature_peak_track"]],
        on=identity_keys,
        how="left",
        sort=False,
    ).sort_values("_temperature_row_order", kind="stable")
    return pd.Series(
        tracked["_temperature_peak_track"].to_numpy(dtype="int64"),
        index=group.index,
        dtype="int64",
    )


def _assign_temperature_peak_tracks(result_df: pd.DataFrame) -> pd.DataFrame:
    """Return rows in their original order with a precise-peak track column."""
    working = result_df.copy()
    working.attrs = {}
    if working.empty:
        working["_temperature_peak_track"] = pd.Series(dtype="int64")
        return working
    if "mz_rounded" not in working:
        working["mz_rounded"] = working["mz"].round().astype(int)
    working["_temperature_row_order"] = np.arange(len(working), dtype=int)
    tracked_groups: list[pd.DataFrame] = []
    for _nominal_mz, group in working.groupby("mz_rounded", sort=False):
        group = group.copy()
        group.attrs = {}
        group["_temperature_peak_track"] = _temperature_peak_track_series(group).to_numpy()
        tracked_groups.append(group)
    return (
        pd.concat(tracked_groups, axis=0)
        .sort_values("_temperature_row_order", kind="stable")
        .drop(columns=["_temperature_row_order"])
    )


def build_temperature_curves(
    result_df: pd.DataFrame,
    *,
    relative_change_threshold: float = 0.25,
    endpoint_peak_fraction: float = 0.65,
) -> dict[TemperatureCurveKey, dict]:
    """Convert scan rows into separate curves for every resolved exact peak.

    Each curve uses its mean calibrated m/z as its identity. The nominal integer
    is stored only in ``mz_rounded`` for broad species/database matching.
    """
    curves: dict[TemperatureCurveKey, dict] = {}
    if result_df.empty:
        return curves

    working = result_df.copy()
    working.attrs = {}
    working["mz_rounded"] = working["mz"].round().astype(int)
    if "raw_area" not in working:
        working["raw_area"] = working["area"]
    if "photon_normalized_area" not in working:
        working["photon_normalized_area"] = working["area"]
    if "expansion_lambda" not in working:
        working["expansion_lambda"] = 1.0
    if "species" not in working:
        working["species"] = ""
    if "integration_method" not in working:
        working["integration_method"] = ""
    if "photon_energy" not in working:
        working["photon_energy"] = np.nan
    if "replicate_mode" not in working:
        working["replicate_mode"] = "sum"
    if "replicate_grouping" not in working:
        working["replicate_grouping"] = "temperature"
    if "replicate_warning" not in working:
        working["replicate_warning"] = ""
    if "reference_temperature" not in working:
        working["reference_temperature"] = np.nan
    if "file" not in working:
        working["file"] = [f"row-{index}" for index in range(len(working))]
    working = _assign_temperature_peak_tracks(working)
    replicate_mode = str(
        working["replicate_mode"].dropna().iloc[0]
        if not working["replicate_mode"].dropna().empty
        else "off"
    )
    area_agg = "mean" if replicate_mode != "sum" else "sum"
    group_keys = ["mz_rounded", "_temperature_peak_track", "temperature"]
    multi_energy = working["photon_energy"].nunique() > 1
    if multi_energy:
        group_keys.append("photon_energy")
    working["file_count"] = working.groupby(group_keys, dropna=False)["file"].transform("nunique")
    if replicate_mode != "off":
        fallback_mask = (
            (working["file_count"] > 1)
            & (working["replicate_grouping"].astype(str) != "filename")
        )
        working.loc[fallback_mask, "replicate_warning"] = (
            "未识别到文件名末尾采集序号，已退回按温度分组的旧逻辑处理重复文件。"
        )
        aggregations: dict[str, tuple[str, object]] = {
            "area": ("area", area_agg),
            "raw_area": ("raw_area", area_agg),
            "integration_method": ("integration_method", _summarize_integration_methods),
            "photon_normalized_area": ("photon_normalized_area", area_agg),
            "expansion_lambda": ("expansion_lambda", "first"),
            "species": ("species", "first"),
            "photon_energy": ("photon_energy", "first"),
            "mz": ("mz", "mean"),
            "file_count": ("file", "nunique"),
            "replicate_mode": ("replicate_mode", "first"),
            "replicate_grouping": (
                "replicate_grouping",
                lambda values: "filename"
                if (values.astype(str) == "filename").any()
                else "temperature",
            ),
            "replicate_warning": (
                "replicate_warning",
                lambda values: "; ".join(
                    sorted({str(value) for value in values if str(value)})
                ),
            ),
            "reference_temperature": ("reference_temperature", "first"),
        }
        for column in ("left_bound", "right_bound", "scan_folder"):
            if column in working:
                aggregations[column] = (column, "first")
        prepared = (
            working.groupby(group_keys, as_index=False, dropna=False)
            .agg(**aggregations)
            .sort_values(["mz_rounded", "_temperature_peak_track", "temperature"])
        )
    else:
        prepared = working.sort_values(
            ["mz_rounded", "_temperature_peak_track", "temperature", "file"]
        )

    for nominal_mz, nominal_group in prepared.groupby("mz_rounded", sort=False):
        peak_groups = list(
            nominal_group.groupby(
                "_temperature_peak_track",
                dropna=False,
                sort=False,
            )
        )
        has_nominal_collision = len(peak_groups) > 1
        for peak_track, group in peak_groups:
            ordered = (
                group.drop(columns=["mz_rounded"])
                .sort_values("temperature", kind="stable")
                .reset_index(drop=True)
            )
            classification = classify_temperature_curve(
                ordered["temperature"],
                ordered["area"],
                relative_change_threshold=relative_change_threshold,
                endpoint_peak_fraction=endpoint_peak_fraction,
            )
            exact_mz = float(ordered["mz"].mean())
            curve_key: TemperatureCurveKey = exact_mz
            if curve_key in curves:
                raise ValueError(
                    "Temperature curve identity collision for precise m/z "
                    f"{exact_mz:.12g}; peak bounds must uniquely identify each curve"
                )
            ordered["temperature_peak_track"] = int(peak_track)
            ordered["temperature_curve_key"] = curve_key
            ordered["curve_class"] = classification["curve_class"]
            ordered["curve_class_label"] = classification["curve_class_label"]
            ordered["curve_class_reason"] = classification["curve_class_reason"]
            ordered = ordered.drop(columns=["_temperature_peak_track"], errors="ignore")
            curves[curve_key] = {
                "mz": exact_mz,
                "mz_rounded": int(nominal_mz),
                "mz_exact_mean": exact_mz,
                "curve_key": curve_key,
                "temperature_peak_track": int(peak_track),
                "has_nominal_collision": has_nominal_collision,
                "species": str(ordered["species"].iloc[0]) if "species" in ordered else "",
                "temperatures": ordered["temperature"].astype(float).tolist(),
                "areas": ordered["area"].astype(float).tolist(),
                "curve_class": classification["curve_class"],
                "curve_class_label": classification["curve_class_label"],
                "curve_class_reason": classification["curve_class_reason"],
                "rows": ordered,
            }
            if multi_energy:
                curves[curve_key]["by_energy"] = {
                    float(energy): {
                        "temperatures": rows["temperature"].astype(float).tolist(),
                        "areas": rows["area"].astype(float).tolist(),
                    }
                    for energy, rows in ordered.groupby("photon_energy")
                }
    return curves

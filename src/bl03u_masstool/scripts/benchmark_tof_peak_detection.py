"""Read the BL03U validation scans and print a reproducible Markdown benchmark.

From the analyzer root:
    PYTHONPATH=src .venv/bin/python -m bl03u_masstool.scripts.benchmark_tof_peak_detection
The script opens dataset inputs read-only and writes only to stdout.
"""

from __future__ import annotations

import argparse
import platform
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from bl03u_masstool.core.config import load_calibration_config, load_peak_detection_config
from bl03u_masstool.core.joint_peak_detection import detect_peaks_joint
from bl03u_masstool.scripts.validate_peak_detection_dataset import (
    PROJECT_ROOT,
    cluster_extra_detections,
    detect,
    load_annotations,
    load_spectra,
    match_peaks,
)


def boundary_errors(hit, truth):
    ref = truth.iloc[hit["truth_index"]]
    left, right = hit["detected_left_bound"], hit["detected_right_bound"]
    overlap = max(0.0, min(right, ref.right_bound) - max(left, ref.left_bound) + 1)
    union = (right - left + 1) + (ref.right_bound - ref.left_bound + 1) - overlap
    return overlap / union, abs(left - ref.left_bound), abs(right - ref.right_bound)


def geometry(peaks):
    return [(p.index, p.time, p.left_bound, p.right_bound) for p in peaks]


def check_bounds(peaks, size, time_offset):
    if any(a.right_bound >= b.left_bound for a, b in pairwise(peaks)):
        raise AssertionError("Overlapping inclusive TOF windows")
    for p in peaks:
        if not (
            0 <= p.left_bound <= p.index <= p.right_bound < size
            and p.left_bound <= round(p.time - time_offset) <= p.right_bound
        ):
            raise AssertionError(f"Peak outside TOF grid or integration window at {p.time}")


def print_row(profile, method, matches, extras, truth, seconds):
    count = len(matches)
    recall = count / len(truth)
    precision = count / (count + extras) if count + extras else 0
    f1 = 2 * count / (len(truth) + count + extras)
    errors = [hit["center_error_samples"] for hit in matches]
    center = np.percentile(errors, [50, 95]) if errors else [np.nan] * 2
    means = np.mean([boundary_errors(hit, truth) for hit in matches], axis=0) if count else [np.nan] * 3
    print(
        f"| {profile} | {method} | {count} | {len(truth) - count} | {extras} | {recall:.4f} | {precision:.4f} | "
        f"{f1:.4f} | {center[0]:.3f} | {center[1]:.3f} | {means[0]:.3f} | {means[1]:.3f} | {means[2]:.3f} | {seconds:.3f} |"
    )


def audit(matrix, truth, start):
    y = matrix.sum(axis=0)
    smoothed = gaussian_filter1d(y, 1.0)
    idx, props = find_peaks(smoothed, prominence=0, width=0)
    mask = np.arange(len(y)) >= start
    widths = []
    for ref in truth.itertuples():
        lo, hi = int(ref.left_bound) - 1, int(ref.right_bound)
        mask[lo:hi] = False
        loc = np.flatnonzero((idx >= lo) & (idx < hi))
        if loc.size:
            k = loc[np.argmax(smoothed[idx[loc]])]
            if y[idx[k]] >= 20:
                widths.append((idx[k] + 1, props["widths"][k]))
    print("\nMedian FWHM after a 1-bin Gaussian pilot, for annotated local apices of at least 20 summed counts:")
    for lo, hi in ((0, 12000), (12000, 18000), (18000, 24000), (24000, 30001)):
        group = [w for t, w in widths if lo <= t < hi]
        if group:
            print(f"- TOF [{lo}, {hi}): {np.median(group):.2f} bins (n={len(group)}).")
    print(
        f"\nOutside annotated intervals above the search start, summed count percentiles (50/95/99) "
        f"are {np.percentile(y[mask], [50, 95, 99]).round(2).tolist()}. "
        f"{(matrix[:, mask] == 0).mean():.1%} of individual bins are zero."
    )


def run(data_root):
    config = load_peak_detection_config(PROJECT_ROOT / "config/peak_detection.yaml")
    calibration = load_calibration_config(PROJECT_ROOT / "config/calibration.yaml")
    print("# TOF peak detection benchmark\n")
    print(
        f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
        f"{platform.system()} {platform.machine()}. Detector wall time excludes input and scoring. "
        f"Search starts at array index {config.detection_min_idx}, TOF offset 1, matched SNR {config.tof_min_snr:g}."
    )
    print(
        "\nAll methods use the existing greedy one-to-one TOF interval matcher. Center errors and "
        "inclusive-bin boundary metrics use matched pairs only. IoU is the mean per-peak intersection over union. "
        "MAEs use the original annotated boundaries, including the single inconsistent interval in the 11 eV table. "
        "Union coverage counts annotations matched in any row; the highest-intensity matched row supplies its geometry. "
        "Unmatched union candidates are clustered at the historical 20-bin tolerance. The union is a diagnostic upper bound on annotation coverage."
    )
    print(
        "\nThe DHMC table lists 47 channels ending at TOF 16669.86. Its point intensities do not reproduce the PIE sum. "
        "All candidates over the full acquisition range are counted, including channels outside this list. "
        "DHMC precision is agreement with the supplied list; the experiment supplies no independent negative labels."
    )
    for dataset, scan, filename in [
        ("peak_detection_validation_11eV", "11.0eV", "peak_ranges.csv"),
        ("顺-13-二甲基环己烷 30 torr", "8.0-11.5eV", "peak_ranges-DHMC.csv"),
        ("顺-13-二甲基环己烷 30 torr", "温度扫描/11eV", "peak_ranges-DHMC.csv"),
    ]:
        folder = data_root / dataset
        records, matrix = load_spectra(folder / scan)
        truth = load_annotations(folder / filename)
        summed = matrix.sum(axis=0)
        validation = filename == "peak_ranges.csv"
        print(f"\n## {dataset} / {scan}\n\n{len(records)} × {matrix.shape[1]} bins, {len(truth)} annotated channels.")
        audit(matrix, truth, config.detection_min_idx)
        print(
            "\n| Profile | Method | TP | Miss | Extra | Recall | Precision | F1 | Center median | Center p95 | IoU | Left MAE | Right MAE | Seconds |"
        )
        print("|---|---|" + "---:|" * 12)
        algo = config.algorithm
        factors = (
            {"sum": 1.0, "mean": 1 / len(matrix), "sum × 0.1": 0.1, "sum × 10": 10.0}
            if validation
            else {"sum": 1.0}
        )
        for profile, factor in factors.items():
            y = matrix.mean(axis=0) if profile == "mean" else summed * factor
            peaks, elapsed = detect(y, calibration, config.to_peak_kwargs())
            matches, missed, extras = match_peaks(peaks, truth)
            print_row(profile, algo, matches, len(extras), truth, elapsed)
            check_bounds(peaks, len(y), 1)
            measured = geometry(peaks)
            intensities = np.array([p.intensity for p in peaks])
            if profile == "sum":
                reference, heights = measured, intensities
            elif measured != reference or not np.allclose(intensities, heights * factor, rtol=1e-13, atol=0):
                raise AssertionError(f"TOF peak geometry or intensity changed on {profile}")
        if validation:
            best, unmatched = {}, []
            elapsed = 0
            for record, trace in zip(records, matrix, strict=True):
                peaks, duration = detect(trace, calibration, config.to_peak_kwargs())
                elapsed += duration
                matches, _, extras = match_peaks(peaks, truth)
                for hit in matches:
                    j = hit["truth_index"]
                    if j not in best or hit["detected_intensity"] > best[j]["detected_intensity"]:
                        best[j] = hit
                unmatched.extend(
                    {
                        "detected_time": peaks[i].time,
                        "temperature": record["temperature"],
                        "file": record["file"],
                    }
                    for i in extras
                )
            clusters = cluster_extra_detections(unmatched, tolerance=20)
            print_row("per-row union", algo, best.values(), len(clusters), truth, elapsed)
        started = perf_counter()
        joint = detect_peaks_joint(matrix, time_offset=1, calibration=calibration, peak_config=config)
        elapsed = perf_counter() - started
        check_bounds(joint.peaks, matrix.shape[1], 1)
        matches, missed, extras = match_peaks(joint.peaks, truth)
        print_row("matrix", "joint", matches, len(extras), truth, elapsed)
        localized = {i for i, e in enumerate(joint.evidence) if e.source == "localized"}
        print(
            f"\n{len(localized)} localized-only candidates, {sum(m['detected_index'] in localized for m in matches)} "
            f"matched. Joint width model: σ(t) = max(1, {joint.width_model.intercept:.3f} "
            f"+ {joint.width_model.slope:.8f} t), {joint.width_model.calibrants} calibrants."
        )
        if validation:
            for factor in (1 / len(matrix), 0.1, 10):
                scaled = detect_peaks_joint(matrix * factor, time_offset=1, calibration=calibration, peak_config=config)
                if geometry(scaled.peaks) != geometry(joint.peaks):
                    raise AssertionError(f"Joint peak positions or bounds changed at scale {factor}")
                np.testing.assert_allclose(
                    [p.intensity for p in scaled.peaks], [p.intensity * factor for p in joint.peaks], rtol=1e-13, atol=0
                )
            print("\nSingle and joint centers and bounds agreed at all four scales. Intensities scaled proportionally.")
            print("Remaining joint misses at file TOF " + ", ".join(f"{truth.iloc[i].tof:g}" for i in missed) + ".")
        else:
            for integer in (False, True):
                group = [h for h in matches if float(truth.iloc[h["truth_index"]].tof).is_integer() == integer]
                if group:
                    iou = np.mean([boundary_errors(h, truth)[0] for h in group])
                    precision = "integer" if integer else "sub-sample"
                    print(f"Matched {precision} annotations (n={len(group)}) had mean joint boundary IoU {iou:.3f}.")
            above = sum(joint.peaks[i].time > truth.right_bound.max() for i in extras)
            print(
                f"Of the {len(extras)} unmatched joint candidates, {above} lie beyond the last annotated right bound."
            )
    print("\nAll three scans had zero overlapping default-detector windows and zero peaks outside their bounds.")
    print(
        "\nReproduce with `PYTHONPATH=src .venv/bin/python -m bl03u_masstool.scripts.benchmark_tof_peak_detection` from the analyzer root."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT.parent / "datasets/bl03u_sample")
    run(parser.parse_args().data_root)

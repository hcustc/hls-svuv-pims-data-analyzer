"""Joint peak proposals for aligned temperature or photon-energy scans."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from math import log

import numpy as np
from scipy.stats import theilslopes

from .calibration import Calibration
from .config import PeakDetectionConfig
from .peak_detection import Peak
from .tof_peak_detection import Candidate, WidthModel, profile_candidates, split_bounds, validated_count_variance


@dataclass
class JointEvidence:
    """Rows are zero-based in the input matrix; TOF is in file coordinates."""

    time: float
    source: str
    source_row: int | None
    sum_snr: float | None
    max_row_snr: float
    conditional_snr: float | None
    recurrence: int
    supporting_rows: list[int]
    center_rms_samples: float | None


@dataclass
class JointResult:
    peaks: list[Peak]
    evidence: list[JointEvidence]
    width_model: WidthModel
    spectra_count: int
    row_drift: list[tuple[float, float]]

    def metadata(self):
        """JSON/YAML-ready evidence in the same order as peaks."""
        return {
            "algorithm": "joint",
            "profile_algorithm": "tof_physics",
            "spectra_count": self.spectra_count,
            "row_drift_intercept_slope": [list(pair) for pair in self.row_drift],
            "width_model": asdict(self.width_model),
            "peaks": [asdict(entry) for entry in self.evidence],
        }


@dataclass
class _Track:
    anchor: Candidate
    summed: bool
    members: dict[int, Candidate] = field(default_factory=dict)


def _row_drift(candidates, summed, model):
    """Fit row TOF minus sum TOF on unique, bright shared landmarks.

    The correction only associates candidates. Original sample coordinates
    still determine integration bounds and the reported source-row geometry.
    """
    anchors = np.array([c.peak.time for c in summed if c.snr >= 16])
    if len(anchors) < 6:
        return 0.0, 0.0
    pairs = []
    for c in candidates:
        if c.snr < 12:
            continue
        t = c.peak.time
        delta = t - anchors
        close = np.flatnonzero(np.abs(delta) <= 6 * model.sigma(t))
        if len(close) == 1:
            pairs.append((t, delta[close[0]]))
    if len(pairs) < 6:
        return 0.0, 0.0
    t, delta = np.array(pairs).T
    # Even coverage bounds the cost on spectra with thousands of bright ions.
    step = max(1, len(t) // 96)
    slope = float(theilslopes(delta[::step], t[::step]).slope)
    return float(np.median(delta - slope * t)), slope


def _tracks(summed, members, n_points, model, drift):
    """Associate resolved row peaks to fixed TOF anchors, without chaining."""
    tracks = []
    owners = np.full(n_points, -1, dtype=int)
    distances = np.full(n_points, np.inf)

    def add_anchor(item, summed, center):
        radius = max(1, int(np.ceil(1.8 * model.sigma(item.peak.time))))
        bins = np.arange(max(0, center - radius), min(n_points, center + radius + 1))
        delta = np.abs(bins - center)
        closer = delta < distances[bins]
        owners[bins[closer]] = len(tracks)
        distances[bins[closer]] = delta[closer]
        tracks.append(_Track(item, summed))
        return len(tracks) - 1

    # A localized maximum on a summed flank is often the same ion, particularly
    # for unresolved mixtures. Count it as distinct only if its own row also
    # resolves the summed apex, or it lies outside the measured summed foot.
    feet = np.full(n_points, -1, dtype=int)
    distance_to_foot_center = np.full(n_points, np.inf)
    row_centers = defaultdict(list)
    for row, candidate in members:
        row_centers[row].append(candidate.peak.index)
    row_centers = {row: np.sort(values) for row, values in row_centers.items()}
    for index, item in enumerate(summed):
        p = item.peak
        margin = int(np.ceil(model.sigma(p.time)))
        bins = np.arange(max(0, p.left_bound - margin), min(n_points, p.right_bound + margin + 1))
        delta = np.abs(bins - p.index)
        closest = delta < distance_to_foot_center[bins]
        feet[bins[closest]] = index
        distance_to_foot_center[bins[closest]] = delta[closest]
        add_anchor(item, True, item.peak.index)
    for row, item in sorted(members, key=lambda pair: -pair[1].snr):
        intercept, slope = drift[row]
        center = int(np.clip(round(item.peak.index - (intercept + slope * item.peak.time)), 0, n_points - 1))
        owner = owners[center]
        if owner == -1 and feet[center] >= 0:
            parent = feet[center]
            anchor = summed[parent].peak
            positions = row_centers[row]
            expected = anchor.index + intercept + slope * anchor.time
            radius = 1.5 * model.sigma(anchor.time)
            pos = np.searchsorted(positions, expected - radius)
            if pos == len(positions) or positions[pos] > expected + radius:
                owner = parent
        if owner == -1:
            owner = add_anchor(item, False, center)
        tracks[owner].members.setdefault(row, item)
    return tracks


def _conditional_snr(trace, peak, model, neighbors, start, end, count_variance=None):
    """Test an extra line against a local slope and the flanks of known ions.

    Derivatives of each neighboring template absorb small changes in apex and width.
    Studentizing against the local residual penalizes ripples and unresolved
    shoulders whose raw matched-filter score can otherwise be large.
    """
    expected = model.sigma(peak.time)
    sigma = np.clip(peak.fwhm / 2.355, 0.8 * expected, 2 * expected)
    radius = int(np.ceil(6 * sigma))
    lo, hi = max(start, peak.index - radius), min(end, peak.index + radius + 1)
    x = (np.arange(lo, hi) - peak.index) / sigma
    nuisance = [np.ones(len(x)), x]
    for idx in neighbors[np.abs(neighbors - peak.index) <= radius]:
        dx = x - (idx - peak.index) / sigma
        shape = np.exp(-0.5 * dx**2)
        nuisance.extend([shape, dx * shape, (dx**2 - 1) * shape])
    design = np.column_stack(nuisance)
    target = np.exp(-0.5 * x**2)
    independent = target - design @ np.linalg.lstsq(design, target, rcond=None)[0]
    norm = np.linalg.norm(independent)
    dof = len(x) - design.shape[1] - 1
    if norm < 0.1 or dof < 2:
        return 0.0
    y = trace[lo:hi]
    scale = np.max(np.abs(y))
    if not scale:
        return 0.0
    y = y / scale
    residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    direction = independent / norm
    amplitude = residual @ direction
    se = np.linalg.norm(residual - amplitude * direction) / np.sqrt(dof)
    if count_variance is not None:
        se = max(se, np.sqrt(count_variance[lo:hi] @ (direction**2)) / scale)
    return float(amplitude / max(se, np.finfo(float).eps))


def detect_peaks_joint(
    spectra,
    *,
    time_offset=0.0,
    calibration: Calibration | None = None,
    peak_config: PeakDetectionConfig | None = None,
    start_idx=0,
    end_idx=None,
    count_variance=None,
    sum_count_variance=None,
    check_cancelled: Callable[[], None] | None = None,
) -> JointResult:
    """Detect persistent and transient ions on a common, unit-spaced TOF grid.

    The sum estimates a shared resolution curve. Row SNRs use each row's own
    continuum and noise. Only width- and shape-supported maxima can contribute
    localized evidence. Sum-only peaks need no single-row threshold crossing.
    Intensities are always in summed detector units, including row-only peaks.
    Independent row variances add. Supply the summed variance explicitly when
    rows share a blank acquisition. An optional cancellation callback may raise
    between row fits and peak tracks to stop without returning partial peaks.
    """
    if calibration is None:
        calibration = Calibration()
    matrix = np.asarray(spectra, dtype=float)
    if matrix.ndim != 2 or not matrix.shape[0] or not np.isfinite(matrix).all():
        raise ValueError("spectra must be a finite (n_spectra, n_points) matrix with at least one row")
    config = peak_config or PeakDetectionConfig()
    start = max(0, int(start_idx), config.detection_min_idx)
    end = matrix.shape[1] if end_idx is None else max(0, min(matrix.shape[1], int(end_idx)))
    summed = matrix[:, start:end].sum(axis=0)
    variances = validated_count_variance(count_variance, matrix.shape)
    sum_variance = validated_count_variance(sum_count_variance, (matrix.shape[1],))
    if sum_variance is None and variances is not None:
        sum_variance = variances.sum(axis=0)
    kwargs = dict(start=start, offset=time_offset, calibration=calibration)
    total, model = profile_candidates(
        summed, count_variance=None if sum_variance is None else sum_variance[start:end],
        min_snr=config.tof_min_snr, **kwargs,
    )
    n = len(matrix)
    members = []
    drift = []
    for row, trace in enumerate(matrix):
        if check_cancelled is not None:
            check_cancelled()
        candidates = (
            total
            if n == 1
            else profile_candidates(
                trace[start:end], model=model, min_snr=config.tof_min_snr / 1.6, refine=False,
                count_variance=None if variances is None else variances[row, start:end], **kwargs,
            )[0]
        )
        drift.append(_row_drift(candidates, total, model) if n > 1 else (0.0, 0.0))
        members.extend((row, item) for item in candidates)

    neighbors = np.array([c.peak.time - time_offset for c in total])
    row_neighbors = [neighbors + intercept + slope * (neighbors + time_offset) for intercept, slope in drift]
    refined_rows = {}
    peaks = []
    evidence = []
    if check_cancelled is not None:
        check_cancelled()
    for track in sorted(_tracks(total, members, matrix.shape[1], model, drift), key=lambda t: t.anchor.peak.index):
        if check_cancelled is not None:
            check_cancelled()
        peak = track.anchor.peak
        by_strength = sorted(track.members.items(), key=lambda pair: -pair[1].snr)
        conditional = None
        source_row = None
        if not track.summed:
            tested = sorted(
                (
                    (
                        min(item.snr, _conditional_snr(
                            matrix[row], item.peak, model, row_neighbors[row], start, end,
                            None if variances is None else variances[row],
                        )),
                        row,
                    )
                    for row, item in by_strength
                ),
                reverse=True,
            )
            scores = np.array([score for score, _ in tested])
            conditional, source_row = tested[0]
            peak = track.members[source_row].peak
            # Bonferroni-style log trial penalty for scanning n rows, and
            # n*(n-1)/2 row pairs. Pair evidence is standardized by sqrt(2).
            single = scores[0] >= np.sqrt(config.tof_min_snr**2 + 2 * log(n))
            pairs = n * (n - 1) // 2
            pair = len(scores) >= 2 and scores[:2].sum() / np.sqrt(2) >= np.sqrt(
                config.tof_min_snr**2 + 2 * log(max(1, pairs))
            )
            if not (single or pair):
                continue
            # Only rows supplying an accepted transient need full raw-profile fits.
            if source_row not in refined_rows:
                fitted, _ = profile_candidates(
                    matrix[source_row, start:end], model=model, min_snr=config.tof_min_snr / 1.6,
                    count_variance=None if variances is None else variances[source_row, start:end], **kwargs,
                )
                refined_rows[source_row] = {item.peak.index: item.peak for item in fitted}
            peak = refined_rows[source_row][peak.index]
            r = int(np.ceil(model.sigma(peak.time)))
            c = peak.index - start
            peak.intensity = float(
                summed[max(peak.left_bound - start, c - r) : min(peak.right_bound - start, c + r) + 1].max()
            )
        rows = sorted(track.members)
        rms = (
            float(np.sqrt(np.mean([(track.members[row].peak.time - peak.time) ** 2 for row in rows]))) if rows else None
        )
        evidence.append(
            JointEvidence(
                peak.time,
                "sum" if track.summed else "localized",
                source_row,
                track.anchor.snr if track.summed else None,
                by_strength[0][1].snr if rows else 0.0,
                conditional,
                len(rows),
                rows,
                rms,
            )
        )
        peaks.append(peak)
    # Two aligned tracks can map back to the same raw bin after choosing their
    # source rows. A fixed integration table can only represent it once.
    unique = {}
    for peak, entry in zip(peaks, evidence, strict=True):
        priority = (entry.source == "sum", entry.conditional_snr or 0)
        if peak.index not in unique or priority > unique[peak.index][0]:
            unique[peak.index] = (priority, peak, entry)
    ordered = [unique[index] for index in sorted(unique)]
    peaks = [record[1] for record in ordered]
    evidence = [record[2] for record in ordered]
    if len(peaks) >= 2:
        # The support row determines a transient's feet; only a shared interval
        # is partitioned using the common accumulated valley.
        split_bounds(peaks, summed, model, start)
    return JointResult(peaks, evidence, model, n, drift)

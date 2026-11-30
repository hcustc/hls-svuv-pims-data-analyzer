"""Peak detection on a uniformly sampled flight-time axis.

Detection and raw-profile fitting use dimensionless intensities. A fitted
TOF width sets the filter scales, resolution and local fitting windows.
Reported apex intensities retain the original signal units.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter1d, grey_opening
from scipy.signal import find_peaks, peak_prominences
from scipy.stats import theilslopes

from .calibration import Calibration
from .peak_detection import Peak

FWHM = np.sqrt(8 * np.log(2))


@dataclass(frozen=True)
class WidthModel:
    """Gaussian-equivalent sigma in samples as a function of file TOF."""

    intercept: float = 0.65
    slope: float = 0.00010
    calibrants: int = 0

    def sigma(self, tof):
        return np.maximum(1.0 if self.calibrants else 1.5, self.intercept + self.slope * np.asarray(tof))


@dataclass
class Candidate:
    peak: Peak
    snr: float


def _normalized(y):
    scale = np.max(np.abs(y), initial=0.0)
    if scale == 0:
        return np.zeros_like(y)
    # Discard rounding differences introduced by a change of intensity unit.
    # Keep significant digits, so weak ions survive a large dynamic range.
    mantissa, exponent = np.frexp(y / scale)
    return np.ldexp(np.round(mantissa, 11), exponent)


def _quantum(y):
    """Recognize a count lattice, including after averaging or rescaling."""
    levels = np.unique(y)
    steps = np.diff(levels)
    if not steps.size:
        return 0.0
    # A step must be resolvable above the roundoff of the normalized trace.
    steps = steps[steps > 32 * np.finfo(float).eps * np.max(np.abs(levels))]
    if not steps.size:
        return 0.0
    span = levels[-1] - levels[0]
    # The full span estimates the same spacing without amplifying the
    # cancellation error of subtracting two adjacent high count levels.
    unit = span / np.rint(span / steps.min())
    counts = (levels - levels[0]) / unit
    return unit if np.allclose(counts, np.rint(counts), rtol=0, atol=1e-4) else 0.0


def _local_noise(y, radius):
    """Interpolated block MAD of third differences (variance = 20 times white-noise variance).

    Overlapping windows are evaluated in one NumPy operation. Differencing
    removes slow background variation without counting a high baseline as noise.
    """
    radius = min(len(y) - 1, max(4, int(np.ceil(radius))))
    step = max(1, radius // 3)
    diff = np.diff(y, n=3, prepend=np.full(3, y[0]))
    windows = sliding_window_view(np.pad(diff, radius, mode="edge"), 2 * radius + 1)[::step]
    med = np.median(windows, axis=1, keepdims=True)
    sigma = np.median(np.abs(windows - med), axis=1) / (0.67449 * np.sqrt(20))
    return np.interp(np.arange(len(y)), np.arange(len(sigma)) * step, sigma)


def _estimate_normalized(y, offset, noise, quantum):
    prior = WidthModel()
    if len(y) < 5:
        return prior
    pilot_sigma = 0.7
    pilot = gaussian_filter1d(y, pilot_sigma)
    radius = int(np.ceil(12 * prior.sigma(offset + len(y))))
    idx, props = find_peaks(pilot, prominence=0, width=0, wlen=2 * radius + 1)
    width = props["widths"] / FWHM
    prominence = props["prominences"]
    half_left = idx - props["left_ips"]
    half_right = props["right_ips"] - idx
    # A blended doublet can have a plausible half-width. Both flanks of an
    # isolated calibrant should return toward its own prominence baseline.
    reach = np.ceil(3 * width).astype(int)
    flanks = np.maximum(pilot[np.maximum(0, idx - reach)], pilot[np.minimum(len(y) - 1, idx + reach)])
    isolated = flanks < pilot[idx] - 0.75 * prominence
    plausible = (
        isolated
        & (width > 1.0)
        & (width < 6 * prior.sigma(idx + offset))
        & (np.minimum(half_left, half_right) > 0.35 * np.maximum(half_left, half_right))
        & (prominence > 8 * np.maximum(noise[idx], quantum))
        & (prominence > np.finfo(float).eps * 64)
    )
    # A long right tail measures detector response as well as resolving
    # width. The rising half of an isolated asymmetric calibrant estimates
    # the resolving core without broadening every subsequent filter.
    width = np.where(half_right > 1.5 * half_left, 2 * half_left / FWHM, width)
    plausible &= width > 1.0
    idx, width, prominence = idx[plausible], width[plausible], prominence[plausible]
    if not len(idx):
        return prior
    # A bounded set of the clearest resolved apices keeps the pairwise robust
    # slope fit inexpensive even on a dense or noisy acquisition.
    best = np.argsort(prominence)[-96:]
    t = idx[best] + offset
    sigma = np.sqrt(width[best] ** 2 - pilot_sigma**2)
    if len(t) >= 5 and np.ptp(t) > 0.2 * len(y):
        slope = max(0.0, float(theilslopes(sigma, t).slope))
    else:
        slope = prior.slope
    return WidthModel(float(np.median(sigma - slope * t)), slope, len(t))


def estimate_width_model(y_data, *, time_offset=0.0) -> WidthModel:
    """Estimate sigma(t) from resolved, high-contrast peaks, or use the BL03U prior."""
    y = _normalized(_as_trace(y_data))
    if len(y) < 5:
        return WidthModel()
    noise = _local_noise(y, 24 * WidthModel().sigma(time_offset + len(y)))
    return _estimate_normalized(y, time_offset, noise, _quantum(y))


def _adaptive_profiles(y, sigma, variance=None):
    """Interpolate adjacent filter scales in log-width space, without segment seams."""
    scales = np.geomspace(sigma.min(), sigma.max(), max(1, 1 + int(np.ceil(np.log2(sigma.max() / sigma.min()) * 3))))
    matched, fine, background = np.zeros((3, len(y)))
    variance_floor = np.zeros_like(y)
    position = np.log(sigma / scales[0]) / np.log(scales[1] / scales[0]) if len(scales) > 1 else 0.0
    for i, s in enumerate(scales):
        weight = np.clip(1 - np.abs(position - i), 0, 1)
        smooth = gaussian_filter1d(y, 0.75 * s, mode="nearest")
        # Opening tracks broad humps and monotone tails. Smoothing the opening
        # estimates the local continuum on both sides of a narrow peak.
        base = grey_opening(smooth, size=2 * int(np.ceil(5 * s)) + 1, mode="nearest")
        background += weight * gaussian_filter1d(base, s, mode="nearest")
        matched += weight * smooth
        fine += weight * gaussian_filter1d(y, (1 / 3) * s, mode="nearest")
        if variance is not None:
            # Squaring Gaussian filter weights narrows their width by sqrt(2).
            # Use the larger local variance for the matched and fine profiles;
            # their respective effective bin counts are applied when scoring.
            wide = gaussian_filter1d(variance, 0.75 * s / np.sqrt(2), mode="nearest")
            narrow = gaussian_filter1d(variance, s / (3 * np.sqrt(2)), mode="nearest")
            variance_floor += weight * np.maximum(wide, narrow)
    return matched, fine, background, variance_floor


def split_bounds(peaks, raw, model, start=0):
    """Assign each shared valley bin to exactly one of two adjacent peaks."""
    profile = _normalized(raw)
    for left, right in pairwise(peaks):
        if left.right_bound >= right.left_bound:
            lo = max(left.index, right.left_bound - 1)
            hi = min(right.index - 1, left.right_bound)
            sigma = model.sigma((left.time + right.time) / 2) / 3
            # Keep four kernel sigmas beyond the search interval so its
            # artificial crop edges cannot attract the valley.
            pad = int(np.ceil(4 * sigma))
            origin = max(0, lo - start - pad)
            local = gaussian_filter1d(profile[origin : hi - start + pad + 1], sigma)
            split = int(lo + np.argmin(local[lo - start - origin : hi - start - origin + 1]))
            left.right_bound = min(left.right_bound, split)
            right.left_bound = max(right.left_bound, split + 1)


def _ringing_mask(idx, heights, sigma, fine, noise):
    """Identify damped, periodic echoes with undershoot below the local continuum.

    Timing or an intensity ratio alone would remove real isotope neighbors.
    Require two successively weaker lobes and a negative excursion between them.
    """
    keep = np.ones(len(idx), dtype=bool)
    for j in range(2, len(idx)):
        a, b, c = idx[j - 2 : j + 1]
        if (
            c - b > 10 * sigma[c]
            or abs((b - a) - (c - b)) > sigma[c]
            or heights[j - 1] >= 0.35 * heights[j - 2]
            or heights[j] >= 0.85 * heights[j - 1]
        ):
            continue
        if np.min(fine[b:c]) < -max(noise[c] * 2, 0.15 * heights[j]):
            keep[j - 1 : j + 1] = False
    return keep


def _echo_mask(idx, height, sigma, snr, fine):
    """Learn recurrent delayed lobes from other bright ions of similar width.

    Electronic echoes recur at a fixed sampling delay. A median stack rejects
    unrelated neighbors. Veto a delayed maximum only if the empirical template
    itself has a lobe there with sufficient relative amplitude.
    """
    keep = np.ones(len(idx), dtype=bool)
    bright = np.flatnonzero(snr >= 20)
    if len(bright) < 5:
        return keep
    for j in range(1, len(idx)):
        parent = j - 1
        delay = idx[j] - idx[parent]
        radius = int(np.ceil(14 * sigma[idx[parent]]))
        ratio = height[j] / height[parent]
        if delay > radius or ratio > 0.05:
            continue
        others = bright[(bright != parent) & (idx[bright] + radius < len(fine))]
        if len(others) < 4:
            continue
        nearest = others[np.argsort(np.abs(idx[others] - idx[parent]))[:12]]
        rows = fine[idx[nearest, None] + np.arange(radius + 1)] / fine[idx[nearest], None]
        template = np.median(rows, axis=0)
        lobes, _ = find_peaks(template)
        for lobe in lobes[np.abs(lobes - delay) <= sigma[idx[parent]]]:
            prom = peak_prominences(template, [lobe])[0][0]
            if prom > 0 and ratio <= 3 * prom:
                keep[j] = False
                break
    return keep


def _as_trace(y_data):
    y = np.asarray(y_data if hasattr(y_data, "__len__") else list(y_data), dtype=float)
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("spectrum must be a finite one-dimensional array")
    return y


def _matched_snr(contrast, noise, effective, quantum):
    # Rationalized square-root count contrast, with a 3/8 Anscombe offset.
    # When the signal is continuous this reduces to a matched-filter SNR.
    se = np.maximum(np.sqrt(noise**2 / effective + 0.375 * (quantum / effective) ** 2), 32 * np.finfo(float).eps)
    return 2 * contrast / (se + np.sqrt(se**2 + quantum * np.maximum(contrast, 0) / effective))


def _series_support(tof, sigma, snr, relative_width, threshold, calibration):
    """Give a weak maximum a second test in a locally established singly charged series.

    Six neighboring landmarks must agree on nominal-mass spacing, including
    two on each side. No prior is applied to peaks passing the ordinary test.
    """
    mass = np.asarray(calibration.tof_to_mz(tof))
    strong = (snr >= 8) & (relative_width >= 0.65) & (relative_width <= 3)
    references = mass[strong]
    anchors = mass[snr >= threshold]
    supported = np.zeros(len(mass), dtype=bool)
    if len(references) < 10 or not anchors.size or np.any(np.diff(mass) <= 0):
        return supported

    # Only try the strongest subthreshold maximum in an unoccupied nominal channel.
    weak = np.flatnonzero((snr >= 0.7 * threshold) & (snr < threshold))
    centers = mass[weak]
    nearest = np.searchsorted(anchors, centers)
    vacant = (np.abs(anchors[np.clip(nearest, 0, len(anchors) - 1)] - centers) > 0.5) & (
        np.abs(anchors[np.clip(nearest - 1, 0, len(anchors) - 1)] - centers) > 0.5
    )
    weak = weak[vacant]
    centers = mass[weak]
    slots = np.searchsorted(references, centers)[:, None] + np.arange(-6, 6)
    delta = centers[:, None] - references[slots.clip(0, len(references) - 1)]
    valid = (slots >= 0) & (slots < len(references)) & (np.abs(delta) > 0.5) & (np.abs(delta) < 15)
    # Use the carbon isotope spacing as a nominal series period. The mass
    # tolerance includes the local TOF resolution and variation in mass defect.
    period = 1.003355
    steps = delta / period
    mz_sigma = sigma[weak] * (2 * calibration.a * tof[weak] + calibration.b)
    votes = valid & (np.abs(delta - period * np.rint(steps)) <= 2.5 * np.hypot(mz_sigma, 0.018)[:, None])
    bracketed = (
        (votes.sum(axis=1) >= 6)
        & (2 * votes.sum(axis=1) >= valid.sum(axis=1))
        & ((votes & (steps < 0)).sum(axis=1) >= 2)
        & ((votes & (steps > 0)).sum(axis=1) >= 2)
        & (votes & (steps < 0) & (steps > -3.5)).any(axis=1)
        & (votes & (steps > 0) & (steps < 3.5)).any(axis=1)
    )
    for i in weak[bracketed]:
        lo, hi = np.searchsorted(mass, [mass[i] - 0.5, mass[i] + 0.5])
        supported[i] = snr[i] >= snr[lo:hi].max()
    return supported


def _peak_locations(matched, fine, base, sigma, noise, n_eff, quantum, min_snr, tof, series_calibration):
    """Return resolved maxima, their scores and which filter resolved each apex."""
    signal = matched - base
    idx, props = find_peaks(signal, prominence=0, width=0)
    height = np.minimum(signal[idx], props["prominences"])
    # Effective independent bins of a unit-sum Gaussian kernel: 1 / sum(w**2).
    snr = _matched_snr(height, noise[idx], n_eff[idx], quantum)
    observed = props["widths"] / FWHM
    relative_width = observed / sigma[idx]
    significant = snr >= min_snr
    if series_calibration is not None:
        significant |= _series_support(tof[idx], sigma[idx], snr, relative_width, min_snr, series_calibration)
    primary = significant & (relative_width >= 0.64) & (relative_width <= 4.0)
    idx, height, snr = idx[primary], height[primary], snr[primary]
    # A shoulder can have little half-prominence width despite a resolved
    # second apex. A narrower filter must see a significant valley in the
    # neighborhood of a primary candidate before it can add a second center.
    residual = fine - base
    fine_idx, fine_props = find_peaks(residual, prominence=0)
    contrast = np.minimum(residual[fine_idx], fine_props["prominences"])
    fine_snr = _matched_snr(contrast, noise[fine_idx], n_eff[fine_idx] * ((1 / 3) / 0.75), quantum)
    near_primary = np.zeros(len(fine), bool)
    for c in idx:
        radius = int(np.ceil(5 * sigma[c]))
        near_primary[max(0, c - radius) : c + radius + 1] = True
    shoulder = (
        near_primary[fine_idx]
        & (fine_snr >= 1.5 * min_snr)
        & ((contrast >= 0.025 * residual[fine_idx]) | (fine_snr >= 2 * min_snr))
    )
    # Use the fine profile to identify ringing before any single-lobe width
    # cut can hide an intermediate echo.
    continuum = grey_opening(-base, size=2 * int(np.ceil(8 * sigma.max())) + 1)
    strong = fine_snr >= min_snr
    family = fine_idx[strong]
    keep_family = _ringing_mask(family, residual[family], sigma, fine + continuum, noise)
    echo = np.zeros(len(fine), bool)
    for c in family[~keep_family]:
        radius = int(np.ceil(sigma[c]))
        echo[max(0, c - radius) : c + radius + 1] = True

    # A fine-scale apex within one resolution element refines neither the
    # location nor significance of a primary peak; prefer the matched filter.
    resolved = np.ones(len(fine), bool)
    for c in idx:
        radius = max(1, int(1.65 * sigma[c]))
        resolved[max(0, c - radius) : c + radius + 1] = False
    shoulder &= resolved[fine_idx]
    secondary = np.r_[np.zeros(len(idx), bool), np.ones(np.count_nonzero(shoulder), bool)]
    idx = np.r_[idx, fine_idx[shoulder]]
    height = np.r_[height, contrast[shoulder]]
    snr = np.r_[snr, fine_snr[shoulder]]
    order = np.argsort(idx, kind="stable")
    idx, height, snr, secondary = idx[order], height[order], snr[order], secondary[order]
    keep = ~echo[idx] & _echo_mask(idx, height, sigma, snr, residual)
    # A morphological opening leaves narrow caps even on a broad ripple.
    # Compare curvature on the original trace at one and four predicted sigmas.
    step = np.maximum(1, np.rint(sigma[idx]).astype(int))

    def relief(profile, distance):
        return (
            profile[idx]
            - (profile[np.maximum(0, idx - distance)] + profile[np.minimum(len(profile) - 1, idx + distance)]) / 2
        )

    sharp = relief(fine, step) + noise[idx] > 0.095 * np.maximum(relief(fine, 4 * step), 0)
    # Shot noise can flatten the fine-scale curvature at a highly significant
    # matched apex. Test that apex at the scale on which it was detected.
    sharp |= (snr >= 2 * min_snr) & (
        relief(matched, step) + noise[idx] > 0.095 * np.maximum(relief(matched, 4 * step), 0)
    )
    keep &= np.where(secondary, relief(fine, 1) > 0, sharp)
    # Suppress multiple extrema within one resolution element, strongest first.
    occupied = np.zeros(len(fine), bool)
    for j in np.argsort(-height, kind="stable"):
        c = idx[j]
        if not keep[j] or occupied[c]:
            keep[j] = False
            continue
        radius = max(1, int(1.65 * sigma[c]))
        occupied[max(0, c - radius) : c + radius + 1] = True

    # For overlapping lobes the relevant contrast is against the common
    # saddle. Include count noise at both the apex and the saddle.
    remaining = np.flatnonzero(keep)
    for left, right in pairwise(remaining):
        a, b = idx[left], idx[right]
        if b - a > 3 * (sigma[a] + sigma[b]):
            continue
        weak = left if matched[a] < matched[b] else right
        i = idx[weak]
        profile = fine if secondary[weak] else matched
        effective = n_eff[i] * (4 / 9 if secondary[weak] else 1)
        saddle = profile[a : b + 1].min()
        variance = 2 * noise[i] ** 2 + quantum * max(0, profile[i] + saddle - 2 * base[i])
        if profile[i] - saddle < 2.5 * np.sqrt(variance / effective):
            keep[weak] = False
    return idx[keep], snr[keep], secondary[keep]


def _measure_peak(raw, c, s, r, apex, residual, noise, quantum, effective, offset, start, calibration):
    """Measure a sub-bin center, asymmetric baseline feet and half-height width."""
    # Quadratic interpolation is confined to the sampled apex's own bin.
    curvature = apex[c - 1] - 2 * apex[c] + apex[c + 1]
    shift = np.clip((apex[c - 1] - apex[c + 1]) / (2 * curvature), -0.5, 0.5) if curvature < 0 else 0.0
    time = round(float(offset + start + c + shift), 8)
    # Trace each flank separately to baseline return, allowing a longer
    # right foot for a tailed peak. Never extrapolate a Gaussian integral.
    radius = int(np.ceil(8 * s))
    lo, hi = max(0, c - radius), min(len(raw) - 1, c + radius)
    foot = max(0.012 * residual[c], 0.8 * noise, quantum / effective)
    left = np.flatnonzero(residual[lo:c] <= foot)
    right = np.flatnonzero(residual[c + 1 : hi + 1] <= foot)
    left_foot = lo + int(left[-1]) if left.size else lo
    right_foot = c + 1 + int(right[0]) if right.size else hi
    # Interpolate the two half-height crossings of the lightly filtered
    # profile. A merged flank can lack a crossing before the integration
    # limit; use the resolved flank twice for that local width estimate.
    half = residual[c] * 0.5
    halfwidths = []
    for side in (residual[left_foot : c + 1][::-1], residual[c : right_foot + 1]):
        crossings = np.flatnonzero(side <= half)
        if len(crossings) and crossings[0] > 0:
            k = crossings[0]
            halfwidths.append(k - 1 + (side[k - 1] - half) / (side[k - 1] - side[k]))
        else:
            halfwidths.append(np.nan)
    fwhm = 2 * np.nanmean(halfwidths) if np.isfinite(halfwidths).any() else FWHM * s
    # At low SNR a single trough inside the peak can mimic baseline return.
    # Include the central three sigmas of its measured shape; true shared
    # valleys are assigned once after all candidates have been measured.
    flank_widths = np.nan_to_num(halfwidths, nan=fwhm / 2)
    left_radius, right_radius = np.ceil(3 * np.clip(2 * flank_widths / FWHM, 0.75 * s, 1.7 * s)).astype(int)
    left_foot = min(left_foot, max(lo, c - left_radius))
    right_foot = max(right_foot, min(hi, c + right_radius))
    return Peak(
        index=int(start + c),
        time=time,
        mz=float(calibration.tof_to_mz(time)),
        intensity=float(np.max(raw[max(left_foot, c - r) : min(right_foot, c + r) + 1])),
        fwhm=float(fwhm),
        left_bound=int(start + left_foot),
        right_bound=int(start + right_foot),
    )


def _lobe_shape(params, distance):
    """Profile and analytic Jacobian for a symmetric or two-sided Gaussian."""
    height, center = params[:, :2].T
    widths = params[:, 2:-1]
    left = distance < center[:, None]
    width = np.where(left, widths[:, :1], widths[:, -1:])
    u = (distance - center[:, None]) / width
    gaussian = np.exp(-0.5 * u**2)
    lobe = height[:, None] * gaussian
    d_width = lobe * u**2 / width
    derivatives = [gaussian, lobe * u / width]
    if widths.shape[1] == 1:
        derivatives.append(d_width)
    else:
        derivatives.extend((d_width * left, d_width * ~left))
    derivatives.append(np.ones_like(u))
    return lobe + params[:, -1:], np.stack(derivatives, axis=-1)


def _fit_lobes(values, distance, mask, sigma, params, *, split):
    """Constrained batched Gauss–Newton in local, dimensionless coordinates."""
    damping = 1e-5 * np.eye(params.shape[1])
    for _ in range(8 if split else 10):
        predicted, jacobian = _lobe_shape(params, distance)
        jacobian *= mask[:, :, None]
        transpose = jacobian.transpose(0, 2, 1)
        residual = ((values - predicted) * mask)[:, :, None]
        update = np.linalg.solve(transpose @ jacobian + damping, transpose @ residual)[:, :, 0]
        caps = params.copy()
        caps[:, 1] = (0.5 if split else 0.6) * sigma
        caps[:, 2:-1] *= 0.35 if split else 0.4
        caps[:, -1] = params[:, 0]
        params += np.clip(update, -caps, caps)
        params[:, 0] = np.clip(params[:, 0], 0.03, 3)
        params[:, 1] = np.clip(params[:, 1], -1.5 * sigma, 1.5 * sigma)
        params[:, 2:-1] = np.clip(params[:, 2:-1], 0.4, 3 * sigma[:, None])
    return _lobe_shape(params, distance)


def _regularized_width(sigma, width, calibrants, jacobian, mask, variance):
    """Shrink noisy widths in log space using scatter measured on isolated lines."""
    log_ratio = np.log(width / sigma)
    location, scatter = 0.0, 0.35
    if calibrants.sum() >= 6:
        location = np.median(log_ratio[calibrants])
        deviation = np.abs(log_ratio[calibrants] - location)
        scatter = max(0.04, np.quantile(deviation, 0.9) / 1.64485)
    # Jacobian for log(width). The diagonal of the inverse information gives
    # its variance after accounting for amplitude, center and continuum.
    jacobian[:, :, 2] *= width[:, None]
    jacobian *= mask[:, :, None]
    information = jacobian.transpose(0, 2, 1) @ jacobian + np.eye(4) * 1e-5
    uncertainty = np.maximum(0, np.linalg.inv(information)[:, 2, 2] * variance)
    prior_variance = scatter**2 + (log_ratio - location) ** 2
    return np.exp(
        (prior_variance * np.log(width) + uncertainty * (np.log(sigma) + location)) / (prior_variance + uncertainty)
    )


def _refine_peak_shapes(candidates, y, model, quantum, offset, start, calibration):
    """Measure centers and inclusive feet on the normalized, unsmoothed profile.

    Keep the measured flanks of close blends. Isolated peaks use a symmetric
    fitted center and independent foot widths if a split-normal fit materially
    improves the residual. All returned indices refer to the original trace.
    """
    if not candidates:
        return
    peaks = [candidate.peak for candidate in candidates]
    centers = np.array([peak.index - start for peak in peaks])
    sigma = model.sigma(centers + start + offset)
    radii = np.minimum(len(y) - 1, np.ceil(np.maximum(8 * sigma, 3 * np.array([p.fwhm for p in peaks])))).astype(int)
    distance = np.arange(-radii.max(), radii.max() + 1)[None, :]
    bins = centers[:, None] + distance
    separation = np.r_[np.inf, np.diff(centers), np.inf]
    mask = (
        (np.abs(distance) <= radii[:, None])
        & (bins >= 0)
        & (bins < len(y))
        & (distance >= -0.55 * separation[:-1, None])
        & (distance <= 0.55 * separation[1:, None])
    )
    samples = y[bins.clip(0, len(y) - 1)]
    edge = mask & (np.abs(distance) >= 2.5 * sigma[:, None])
    baseline = np.ma.median(np.ma.array(samples, mask=~edge), axis=1).filled(samples.min(axis=1))
    core = mask & (np.abs(distance) <= sigma[:, None])
    amplitude = np.maximum(np.max(np.where(core, samples, -np.inf), axis=1) - baseline, 1e-15)
    values = (samples - baseline[:, None]) / amplitude[:, None]
    zeros = np.zeros(len(peaks))
    symmetric = np.column_stack((np.ones(len(peaks)), zeros, sigma, zeros))
    profile, jacobian = _fit_lobes(values, distance, mask, sigma, symmetric, split=False)
    height, shift, width, background = symmetric.T
    asymmetric = np.column_stack((height, shift, width, width, background))
    split_profile, _ = _fit_lobes(values, distance, mask, sigma, asymmetric, split=True)

    def squared_error(curve):
        return np.sum(mask * (values - curve) ** 2, axis=1)

    count_floor = quantum * (np.maximum(baseline, 0) + amplitude / 2) / amplitude**2
    symmetric_error, split_error = squared_error(profile), squared_error(split_profile)
    n = mask.sum(axis=1)
    split_variance = np.maximum(split_error / np.maximum(1, n - 5), count_floor)
    left_width, right_width = asymmetric[:, 2:4].T
    ratio = np.maximum(left_width, right_width) / np.minimum(left_width, right_width)
    significant_skew = (symmetric_error - split_error > 9 * np.maximum(split_variance, 1e-16)) & (ratio > 1.4)
    nearest = np.minimum(separation[:-1], separation[1:])
    calibrants = (np.array([c.snr for c in candidates]) >= 12) & (nearest > 6 * sigma) & ~significant_skew
    variance = np.maximum(symmetric_error / np.maximum(1, n - 4), count_floor)
    regular_width = _regularized_width(sigma, width, calibrants, jacobian, mask, variance)

    use_split = significant_skew & (ratio > 1.8)
    left_width = np.where(use_split, left_width, regular_width)
    right_width = np.where(use_split, right_width, regular_width)
    foot_center = centers + np.where(use_split, asymmetric[:, 1], shift)
    # Retain the BL03U integration convention of 1.5 FWHM with two guard
    # bins. Adjacent inclusive windows are partitioned at their common valley.
    left = np.maximum(0, np.floor(foot_center - 1.5 * FWHM * left_width).astype(int) - 2)
    right = np.minimum(len(y) - 1, np.floor(foot_center + 1.5 * FWHM * right_width).astype(int) + 2)
    for i in np.flatnonzero((nearest >= 4 * sigma) & (n >= 5)):
        peak = peaks[i]
        peak.left_bound = int(start + min(centers[i], left[i]))
        peak.right_bound = int(start + max(centers[i], right[i]))
        center = np.clip(peak.index + shift[i], peak.left_bound, peak.right_bound)
        peak.time = round(float(offset + center), 8)
        peak.mz = float(calibration.tof_to_mz(peak.time))
        peak.fwhm = float(FWHM * (left_width[i] + right_width[i]) / 2)


def validated_count_variance(values, shape):
    """Validate optional per-bin variance in squared input intensity units."""
    if values is None:
        return None
    values = np.asarray(values, dtype=float)
    if values.shape != shape or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("count variance must be finite, non-negative and match the spectrum shape")
    return values


def profile_candidates(raw, *, offset, start, calibration, min_snr, model=None, refine=True, count_variance=None):
    """Score one already-cropped trace. Peak bounds refer to the full input array."""
    if not np.isfinite(min_snr) or min_snr <= 0:
        raise ValueError("tof_min_snr must be positive and finite")
    if not np.isfinite(offset):
        raise ValueError("time_offset must be finite")
    if len(raw) < 3 or raw.max() == raw.min():
        return [], model or WidthModel()
    y = _normalized(raw)
    tof = offset + start + np.arange(len(y))
    noise = _local_noise(y, 24 * WidthModel().sigma(tof[-1]))
    # Subtraction can leave an accidental lattice unrelated to either gross
    # acquisition. Use its propagated variance whenever the counts are known.
    quantum = _quantum(y) if count_variance is None else 0.0
    variance = None
    if count_variance is not None:
        scale = np.max(np.abs(raw))
        variance = count_variance / scale / scale
    series_calibration = calibration if model is None else None
    if model is None:
        pilot_noise = noise if variance is None else np.maximum(noise, np.sqrt(variance))
        model = _estimate_normalized(y, tof[0], pilot_noise, quantum)
    sigma = model.sigma(tof)
    matched, fine, base, variance_floor = _adaptive_profiles(y, sigma, variance)
    if not quantum:
        # In continuous background an opening follows downward excursions.
        # A local median removes this bias in the matched-filter statistic.
        radius = min(len(y) - 1, int(np.ceil(20 * sigma.max())))
        step = max(1, radius // 4)
        windows = sliding_window_view(np.pad(matched, radius, mode="reflect"), 2 * radius + 1)[::step]
        levels = np.median(windows, axis=1)
        base = np.maximum(base, np.interp(np.arange(len(y)), np.arange(len(levels)) * step, levels))
    n_eff = 2 * np.sqrt(np.pi) * 0.75 * sigma
    noise = np.maximum(noise, np.sqrt(np.maximum(variance_floor, quantum * np.maximum(base, 0))))

    idx, snr, secondary = _peak_locations(
        matched, fine, base, sigma, noise, n_eff, quantum, min_snr, tof, series_calibration
    )
    result = []
    residual = fine - base
    for c, score, use_fine in zip(idx, snr, secondary, strict=True):
        s = sigma[c]
        r = max(1, int(np.ceil(s)))
        # A width test alone cannot reject an impulse after smoothing.
        core = y[max(0, c - r) : c + r + 1] - base[c]
        two = np.partition(core, -2)[-2:]
        if two.min() < 0.16 * two.max():
            continue
        peak = _measure_peak(
            raw,
            c,
            s,
            r,
            fine if use_fine else matched,
            residual,
            noise[c],
            quantum,
            n_eff[c],
            offset,
            start,
            calibration,
        )
        result.append(Candidate(peak, float(score)))
    if refine:
        _refine_peak_shapes(result, y, model, quantum, offset, start, calibration)
    return result, model


def detect_peaks_tof(
    y_data: Iterable[float],
    *,
    calibration: Calibration | None = None,
    start_idx=0,
    end_idx=None,
    detection_min_idx=3000,
    time_offset=0.0,
    tof_min_snr=4.0,
    count_variance=None,
) -> list[Peak]:
    """Detect TOF peaks in [start_idx, end_idx), reporting inclusive array bounds."""
    if calibration is None:
        calibration = Calibration()
    raw = _as_trace(y_data)
    variance = validated_count_variance(count_variance, raw.shape)
    start = max(0, int(start_idx), int(detection_min_idx))
    end = len(raw) if end_idx is None else min(len(raw), max(0, int(end_idx)))
    candidates, model = profile_candidates(
        raw[start:end], start=start, offset=time_offset, calibration=calibration, min_snr=tof_min_snr,
        count_variance=None if variance is None else variance[start:end],
    )
    peaks = [item.peak for item in candidates]
    if len(peaks) > 1:
        split_bounds(peaks, raw[start:end], model, start)
    return peaks

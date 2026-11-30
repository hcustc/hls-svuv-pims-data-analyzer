# TOF peak detection benchmark

## Effect of the detector revision

The table compares the preceding TOF implementation with this revision using the same input files and one-to-one matcher. Both 11 eV detectors recover 296 of 299 annotated peaks. The summed detector gains five matches with the same number of extras. The joint detector gains three matches and removes nine extras.

| Scan | Detector | Matches | Extra | F1 | Center p95 | Mean IoU | Left / right MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| 11 eV | tof_physics | 291 → 296 | 33 → 33 | 0.9342 → 0.9427 | 2.785 → 1.111 | 0.755 → 0.903 | 4.024 / 3.027 → 1.608 / 1.321 |
| 11 eV | joint | 293 → 296 | 43 → 34 | 0.9228 → 0.9412 | 2.780 → 1.111 | 0.749 → 0.903 | 4.119 / 3.051 → 1.611 / 1.321 |
| DHMC PIE | tof_physics | 46 → 46 | 138 → 142 | 0.3983 → 0.3915 | 1.038 → 1.141 | 0.775 → 0.867 | 2.761 / 1.804 → 1.587 / 1.239 |
| DHMC PIE | joint | 46 → 46 | 138 → 142 | 0.3983 → 0.3915 | 1.038 → 1.141 | 0.775 → 0.867 | 2.761 / 1.804 → 1.587 / 1.239 |
| DHMC temperature | tof_physics | 45 → 45 | 76 → 78 | 0.5357 → 0.5294 | 0.906 → 0.912 | 0.779 → 0.857 | 2.667 / 1.844 → 1.778 / 1.178 |
| DHMC temperature | joint | 45 → 45 | 76 → 78 | 0.5357 → 0.5294 | 0.906 → 0.912 | 0.779 → 0.857 | 2.667 / 1.844 → 1.778 / 1.178 |

### Detection and integration

Four weak 11 eV maxima at file TOF 12828.41, 16196.42, 26500.56 and 27768.85 scored between 2.84 and 3.62 in the previous summed detector. A locally corroborated near-unit mass series now permits a second test of a weak candidate in a vacant channel. TOF 25333.52 scored 16.54 and failed the fine-scale curvature check. Its negative curvature is resolved at the detection scale. The remaining misses include the annotation at TOF 27183.39 with recorded bounds [27176, 27182].

The detector fits a local Gaussian to dimensionless raw samples for sub-bin centers and regularizes uncertain widths using isolated lines. A significant split-normal fit can supply different widths for the two flanks. Resolved neighbors share a valley with each bin assigned once. Joint detection tests localized candidates against the nearby summed peaks in each source row’s drift-corrected coordinates. Detailed row fits are needed only for accepted localized candidates.

DHMC recall is stable. With the revision, the PIE and temperature sums return four and two more unlisted candidates, respectively. The fitted windows improve agreement with the supplied ranges, with the largest remaining errors among annotations whose centers are recorded at integer TOF. The stratified results below describe annotation agreement and do not establish how the ranges were produced.

## Maintained detectors

Python 3.12.7, NumPy 2.5.1, SciPy 1.18.0, Darwin arm64. Detector wall time excludes input and scoring. Search starts at array index 3000, TOF offset 1, matched SNR 4.

All methods use the existing greedy one-to-one TOF interval matcher. Center errors and inclusive-bin boundary metrics use matched pairs only. IoU is the mean per-peak intersection over union. MAEs use the original annotated boundaries, including the single inconsistent interval in the 11 eV table. Union coverage counts annotations matched in any row; the highest-intensity matched row supplies its geometry. Unmatched union candidates are clustered at the historical 20-bin tolerance. The union is a diagnostic upper bound on annotation coverage.

The DHMC table lists 47 channels ending at TOF 16669.86. Its point intensities do not reproduce the PIE sum. All candidates over the full acquisition range are counted, including channels outside this list. DHMC precision is agreement with the supplied list; the experiment supplies no independent negative labels.

## peak_detection_validation_11eV / 11.0eV

12 × 29984 bins, 299 annotated channels.

Median FWHM after a 1-bin Gaussian pilot, for annotated local apices of at least 20 summed counts:
- TOF [0, 12000): 3.67 bins (n=20).
- TOF [12000, 18000): 4.95 bins (n=59).
- TOF [18000, 24000): 6.40 bins (n=71).
- TOF [24000, 30001): 7.38 bins (n=44).

Outside annotated intervals above the search start, summed count percentiles (50/95/99) are [1.0, 16.0, 361.0]. 85.7% of individual bins are zero.

| Profile | Method | TP | Miss | Extra | Recall | Precision | F1 | Center median | Center p95 | IoU | Left MAE | Right MAE | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sum | tof_physics | 296 | 3 | 33 | 0.9900 | 0.8997 | 0.9427 | 0.007 | 1.111 | 0.903 | 1.608 | 1.321 | 0.042 |
| mean | tof_physics | 296 | 3 | 33 | 0.9900 | 0.8997 | 0.9427 | 0.007 | 1.111 | 0.903 | 1.608 | 1.321 | 0.042 |
| sum × 0.1 | tof_physics | 296 | 3 | 33 | 0.9900 | 0.8997 | 0.9427 | 0.007 | 1.111 | 0.903 | 1.608 | 1.321 | 0.042 |
| sum × 10 | tof_physics | 296 | 3 | 33 | 0.9900 | 0.8997 | 0.9427 | 0.007 | 1.111 | 0.903 | 1.608 | 1.321 | 0.042 |
| per-row union | tof_physics | 257 | 42 | 29 | 0.8595 | 0.8986 | 0.8786 | 0.351 | 3.376 | 0.781 | 3.381 | 3.354 | 0.257 |
| matrix | joint | 296 | 3 | 34 | 0.9900 | 0.8970 | 0.9412 | 0.007 | 1.111 | 0.903 | 1.611 | 1.321 | 0.284 |

1 localized-only candidates, 0 matched. Joint width model: σ(t) = max(1, 0.074 + 0.00010531 t), 96 calibrants.

Single and joint centers and bounds agreed at all four scales. Intensities scaled proportionally.
Remaining joint misses at file TOF 26439.5, 27183.4, 28696.

## 顺-13-二甲基环己烷 30 torr / 8.0-11.5eV

71 × 29984 bins, 47 annotated channels.

Median FWHM after a 1-bin Gaussian pilot, for annotated local apices of at least 20 summed counts:
- TOF [0, 12000): 5.23 bins (n=20).
- TOF [12000, 18000): 6.22 bins (n=24).

Outside annotated intervals above the search start, summed count percentiles (50/95/99) are [1.0, 41.0, 101.22]. 93.7% of individual bins are zero.

| Profile | Method | TP | Miss | Extra | Recall | Precision | F1 | Center median | Center p95 | IoU | Left MAE | Right MAE | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sum | tof_physics | 46 | 1 | 142 | 0.9787 | 0.2447 | 0.3915 | 0.132 | 1.141 | 0.867 | 1.587 | 1.239 | 0.029 |
| matrix | joint | 46 | 1 | 142 | 0.9787 | 0.2447 | 0.3915 | 0.132 | 1.141 | 0.867 | 1.587 | 1.239 | 0.700 |

0 localized-only candidates, 0 matched. Joint width model: σ(t) = max(1, 0.535 + 0.00013188 t), 84 calibrants.
Matched sub-sample annotations (n=26) had mean joint boundary IoU 0.973.
Matched integer annotations (n=20) had mean joint boundary IoU 0.728.
Of the 142 unmatched joint candidates, 112 lie beyond the last annotated right bound.

## 顺-13-二甲基环己烷 30 torr / 温度扫描/11eV

10 × 29984 bins, 47 annotated channels.

Median FWHM after a 1-bin Gaussian pilot, for annotated local apices of at least 20 summed counts:
- TOF [0, 12000): 5.07 bins (n=20).
- TOF [12000, 18000): 6.33 bins (n=23).

Outside annotated intervals above the search start, summed count percentiles (50/95/99) are [0.0, 14.0, 103.22]. 87.5% of individual bins are zero.

| Profile | Method | TP | Miss | Extra | Recall | Precision | F1 | Center median | Center p95 | IoU | Left MAE | Right MAE | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sum | tof_physics | 45 | 2 | 78 | 0.9574 | 0.3659 | 0.5294 | 0.092 | 0.912 | 0.857 | 1.778 | 1.178 | 0.021 |
| matrix | joint | 45 | 2 | 78 | 0.9574 | 0.3659 | 0.5294 | 0.092 | 0.912 | 0.857 | 1.778 | 1.178 | 0.141 |

0 localized-only candidates, 0 matched. Joint width model: σ(t) = max(1, 0.604 + 0.00012727 t), 61 calibrants.
Matched sub-sample annotations (n=25) had mean joint boundary IoU 0.982.
Matched integer annotations (n=20) had mean joint boundary IoU 0.701.
Of the 78 unmatched joint candidates, 59 lie beyond the last annotated right bound.

All three scans had zero overlapping default-detector windows and zero peaks outside their bounds.

Reproduce with `PYTHONPATH=src .venv/bin/python -m bl03u_masstool.scripts.benchmark_tof_peak_detection` from the analyzer root.

## Historical comparison before detector retirement

The tables below were recorded before removal of the five older implementations. The current benchmark above runs the two supported detectors.

## peak_detection_validation_11eV / 11.0eV

12 × 29984 bins, 299 annotated channels.

Median FWHM after a 1-bin Gaussian pilot, for annotated local apices of at least 20 summed counts:
- TOF [0, 12000): 3.67 bins (n=20).
- TOF [12000, 18000): 4.95 bins (n=59).
- TOF [18000, 24000): 6.40 bins (n=71).
- TOF [24000, 30001): 7.38 bins (n=44).

Outside annotated intervals above the search start, summed count percentiles (50/95/99) are [1.0, 16.0, 361.0]. 85.7% of individual bins are zero.

| Profile | Method | TP | Miss | Extra | Recall | Precision | F1 | Center median | Center p95 | IoU | Left MAE | Right MAE | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sum | legacy | 294 | 5 | 53 | 0.9833 | 0.8473 | 0.9102 | 0.008 | 0.759 | 0.962 | 0.531 | 0.446 | 0.157 |
| mean | legacy | 150 | 149 | 9 | 0.5017 | 0.9434 | 0.6550 | 0.005 | 0.143 | 0.964 | 0.493 | 0.280 | 0.040 |
| sum × 0.1 | legacy | 162 | 137 | 10 | 0.5418 | 0.9419 | 0.6879 | 0.005 | 0.156 | 0.964 | 0.531 | 0.302 | 0.046 |
| sum × 10 | legacy | 293 | 6 | 235 | 0.9799 | 0.5549 | 0.7086 | 0.009 | 0.858 | 0.948 | 0.829 | 0.713 | 0.412 |
| per-row union | legacy | 238 | 61 | 55 | 0.7960 | 0.8123 | 0.8041 | 0.347 | 3.487 | 0.729 | 3.979 | 3.950 | 0.725 |
| sum | prominence | 296 | 3 | 128 | 0.9900 | 0.6981 | 0.8188 | 0.006 | 0.631 | 0.938 | 1.176 | 1.041 | 0.538 |
| mean | prominence | 148 | 151 | 11 | 0.4950 | 0.9308 | 0.6463 | 0.004 | 0.134 | 0.960 | 0.574 | 0.405 | 0.147 |
| sum × 0.1 | prominence | 158 | 141 | 12 | 0.5284 | 0.9294 | 0.6738 | 0.004 | 0.109 | 0.962 | 0.551 | 0.399 | 0.160 |
| sum × 10 | prominence | 296 | 3 | 128 | 0.9900 | 0.6981 | 0.8188 | 0.006 | 0.631 | 0.941 | 1.135 | 1.030 | 0.548 |
| per-row union | prominence | 220 | 79 | 95 | 0.7358 | 0.6984 | 0.7166 | 0.286 | 2.853 | 0.781 | 3.168 | 3.082 | 2.327 |
| sum | ensemble | 298 | 1 | 46 | 0.9967 | 0.8663 | 0.9269 | 0.003 | 0.005 | 0.964 | 0.567 | 0.503 | 1.138 |
| mean | ensemble | 147 | 152 | 8 | 0.4916 | 0.9484 | 0.6476 | 0.004 | 0.042 | 0.977 | 0.306 | 0.286 | 0.607 |
| sum × 0.1 | ensemble | 158 | 141 | 9 | 0.5284 | 0.9461 | 0.6781 | 0.004 | 0.035 | 0.982 | 0.209 | 0.215 | 0.618 |
| sum × 10 | ensemble | 297 | 2 | 64 | 0.9933 | 0.8227 | 0.9000 | 0.003 | 0.065 | 0.958 | 0.690 | 0.680 | 1.392 |
| per-row union | ensemble | 217 | 82 | 58 | 0.7258 | 0.7891 | 0.7561 | 0.285 | 2.863 | 0.770 | 3.290 | 3.046 | 7.958 |
| sum | adaptive | 298 | 1 | 46 | 0.9967 | 0.8663 | 0.9269 | 0.003 | 0.007 | 0.959 | 0.648 | 0.510 | 0.714 |
| mean | adaptive | 298 | 1 | 46 | 0.9967 | 0.8663 | 0.9269 | 0.003 | 0.007 | 0.958 | 0.601 | 0.527 | 0.706 |
| sum × 0.1 | adaptive | 298 | 1 | 46 | 0.9967 | 0.8663 | 0.9269 | 0.003 | 0.007 | 0.955 | 0.631 | 0.654 | 0.742 |
| sum × 10 | adaptive | 298 | 1 | 46 | 0.9967 | 0.8663 | 0.9269 | 0.003 | 0.007 | 0.959 | 0.648 | 0.510 | 0.720 |
| per-row union | adaptive | 217 | 82 | 58 | 0.7258 | 0.7891 | 0.7561 | 0.285 | 2.863 | 0.783 | 3.083 | 3.018 | 3.120 |
| sum | tof_physics | 296 | 3 | 33 | 0.9900 | 0.8997 | 0.9427 | 0.007 | 1.111 | 0.903 | 1.608 | 1.321 | 0.043 |
| mean | tof_physics | 296 | 3 | 33 | 0.9900 | 0.8997 | 0.9427 | 0.007 | 1.111 | 0.903 | 1.608 | 1.321 | 0.044 |
| sum × 0.1 | tof_physics | 296 | 3 | 33 | 0.9900 | 0.8997 | 0.9427 | 0.007 | 1.111 | 0.903 | 1.608 | 1.321 | 0.042 |
| sum × 10 | tof_physics | 296 | 3 | 33 | 0.9900 | 0.8997 | 0.9427 | 0.007 | 1.111 | 0.903 | 1.608 | 1.321 | 0.042 |
| per-row union | tof_physics | 257 | 42 | 29 | 0.8595 | 0.8986 | 0.8786 | 0.351 | 3.376 | 0.781 | 3.381 | 3.354 | 0.269 |
| matrix | joint | 296 | 3 | 34 | 0.9900 | 0.8970 | 0.9412 | 0.007 | 1.111 | 0.903 | 1.611 | 1.321 | 0.294 |

1 localized-only candidates, 0 matched. Joint width model: σ(t) = max(1, 0.074 + 0.00010531 t), 96 calibrants.

Single and joint centers and bounds agreed at all four scales. Intensities scaled proportionally.
Remaining joint misses at file TOF 26439.5, 27183.4, 28696.

### Inspection of the 11 eV controls

- ensemble: 46 unmatched. 27 have at most 10 counts anywhere within ±3 bins; 8 lie on a local median of at least 40 counts (±25 bins).
- Missed reference at TOF 28696, interval [28693, 28698]. Raw counts from −3 to +8 bins: [2, 3, 1, 5, 1, 1, 0, 0, 2, 2, 5, 1].
- adaptive: 46 unmatched. 27 have at most 10 counts anywhere within ±3 bins; 8 lie on a local median of at least 40 counts (±25 bins).
- Missed reference at TOF 28696, interval [28693, 28698]. Raw counts from −3 to +8 bins: [2, 3, 1, 5, 1, 1, 0, 0, 2, 2, 5, 1].

All unmatched ensemble positions; columns give raw local measurements. The high pedestal after the strong ion group and low-count local maxima are observable. Assigning individual candidates to electronic ringing or to a chemical species requires additional evidence.

| TOF (rounded) | Local apex (±3) | Median background (±25) | Offset from nearest listed center |
|---:|---:|---:|---:|
| 9598 | 5 | 1 | +36.7 |
| 10439 | 4 | 0 | +121.0 |
| 12492 | 21 | 13 | -40.1 |
| 12785 | 14 | 6 | -43.4 |
| 12858 | 9 | 4 | +29.6 |
| 12904 | 8 | 3 | -31.6 |
| 13918 | 9 | 5 | +34.2 |
| 14122 | 8 | 3 | -40.6 |
| 14194 | 5 | 2 | +31.4 |
| 14923 | 6 | 3 | -28.9 |
| 15092 | 12 | 5 | -32.4 |
| 15151 | 15 | 10 | +26.6 |
| 15172 | 15 | 10 | -40.8 |
| 15253 | 16 | 9 | +40.2 |
| 15328 | 11 | 6 | +33.1 |
| 15357 | 8 | 6 | -25.0 |
| 15422 | 7 | 4 | -38.8 |
| 16087 | 14 | 7 | -29.6 |
| 16239 | 6 | 4 | -34.0 |
| 16955 | 5 | 3 | -21.7 |
| 17316 | 4 | 1 | -34.7 |
| 17389 | 5 | 2 | +38.3 |
| 17465 | 8 | 3 | +33.8 |
| 17613 | 7 | 5 | +32.3 |
| 18121 | 460 | 401 | +37.8 |
| 18152 | 406 | 375 | +68.8 |
| 18202 | 319 | 278 | +118.8 |
| 18222 | 297 | 257 | +138.8 |
| 18261 | 195 | 169 | -106.2 |
| 18288 | 154 | 136 | -79.2 |
| 18318 | 110 | 99 | -49.2 |
| 18409 | 52 | 45 | +41.8 |
| 18438 | 64 | 38 | +70.8 |
| 18629 | 23 | 12 | -23.0 |
| 20362 | 6 | 3 | -24.5 |
| 20489 | 9 | 4 | -31.1 |
| 20673 | 6 | 2 | +25.4 |
| 20836 | 5 | 1 | -56.0 |
| 20957 | 4 | 1 | -61.8 |
| 21717 | 5 | 1 | +19.9 |
| 24906 | 6 | 1 | +46.5 |
| 24962 | 5 | 1 | -56.8 |
| 26847 | 16 | 6 | +20.3 |
| 28426 | 4 | 1 | -46.9 |
| 28518 | 5 | 0 | +45.1 |
| 28699 | 5 | 1 | +3.0 |

## 顺-13-二甲基环己烷 30 torr / 8.0-11.5eV

71 × 29984 bins, 47 annotated channels.

Median FWHM after a 1-bin Gaussian pilot, for annotated local apices of at least 20 summed counts:
- TOF [0, 12000): 5.23 bins (n=20).
- TOF [12000, 18000): 6.22 bins (n=24).

Outside annotated intervals above the search start, summed count percentiles (50/95/99) are [1.0, 41.0, 101.22]. 93.7% of individual bins are zero.

| Profile | Method | TP | Miss | Extra | Recall | Precision | F1 | Center median | Center p95 | IoU | Left MAE | Right MAE | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sum | legacy | 46 | 1 | 301 | 0.9787 | 0.1326 | 0.2335 | 0.144 | 1.141 | 0.870 | 1.543 | 1.217 | 0.193 |
| sum | prominence | 47 | 0 | 335 | 1.0000 | 0.1230 | 0.2191 | 0.135 | 1.227 | 0.863 | 1.681 | 1.213 | 0.556 |
| sum | ensemble | 46 | 1 | 238 | 0.9787 | 0.1620 | 0.2779 | 0.135 | 1.118 | 0.857 | 1.674 | 1.283 | 1.179 |
| sum | adaptive | 46 | 1 | 238 | 0.9787 | 0.1620 | 0.2779 | 0.135 | 1.117 | 0.867 | 1.543 | 1.261 | 0.734 |
| sum | tof_physics | 46 | 1 | 142 | 0.9787 | 0.2447 | 0.3915 | 0.132 | 1.141 | 0.867 | 1.587 | 1.239 | 0.028 |
| matrix | joint | 46 | 1 | 142 | 0.9787 | 0.2447 | 0.3915 | 0.132 | 1.141 | 0.867 | 1.587 | 1.239 | 0.709 |

0 localized-only candidates, 0 matched. Joint width model: σ(t) = max(1, 0.535 + 0.00013188 t), 84 calibrants.
Matched sub-sample annotations (n=26) had mean joint boundary IoU 0.973.
Matched integer annotations (n=20) had mean joint boundary IoU 0.728.
Of the 142 unmatched joint candidates, 112 lie beyond the last annotated right bound.

## 顺-13-二甲基环己烷 30 torr / 温度扫描/11eV

10 × 29984 bins, 47 annotated channels.

Median FWHM after a 1-bin Gaussian pilot, for annotated local apices of at least 20 summed counts:
- TOF [0, 12000): 5.07 bins (n=20).
- TOF [12000, 18000): 6.33 bins (n=23).

Outside annotated intervals above the search start, summed count percentiles (50/95/99) are [0.0, 14.0, 103.22]. 87.5% of individual bins are zero.

| Profile | Method | TP | Miss | Extra | Recall | Precision | F1 | Center median | Center p95 | IoU | Left MAE | Right MAE | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sum | legacy | 45 | 2 | 136 | 0.9574 | 0.2486 | 0.3947 | 0.093 | 0.912 | 0.854 | 1.800 | 1.267 | 0.108 |
| sum | prominence | 45 | 2 | 192 | 0.9574 | 0.1899 | 0.3169 | 0.091 | 0.907 | 0.868 | 1.711 | 1.089 | 0.332 |
| sum | ensemble | 45 | 2 | 115 | 0.9574 | 0.2812 | 0.4348 | 0.092 | 0.910 | 0.851 | 1.956 | 1.178 | 0.862 |
| sum | adaptive | 45 | 2 | 115 | 0.9574 | 0.2812 | 0.4348 | 0.092 | 0.910 | 0.863 | 1.756 | 1.156 | 0.438 |
| sum | tof_physics | 45 | 2 | 78 | 0.9574 | 0.3659 | 0.5294 | 0.092 | 0.912 | 0.857 | 1.778 | 1.178 | 0.020 |
| matrix | joint | 45 | 2 | 78 | 0.9574 | 0.3659 | 0.5294 | 0.092 | 0.912 | 0.857 | 1.778 | 1.178 | 0.135 |

0 localized-only candidates, 0 matched. Joint width model: σ(t) = max(1, 0.604 + 0.00012727 t), 61 calibrants.
Matched sub-sample annotations (n=25) had mean joint boundary IoU 0.982.
Matched integer annotations (n=20) had mean joint boundary IoU 0.701.
Of the 78 unmatched joint candidates, 59 lie beyond the last annotated right bound.

All three scans had zero overlapping default-detector windows and zero peaks outside their bounds.

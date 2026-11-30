"""Peak detection on a snapshot of the displayed workbench spectrum."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from bl03u_masstool.core.calibration import Calibration
from bl03u_masstool.core.config import PeakDetectionConfig
from bl03u_masstool.core.joint_peak_detection import detect_peaks_joint
from bl03u_masstool.core.peak_detection import Peak, detect_peaks_by_algorithm
from bl03u_masstool.core.spectrum_io import aligned_spectrum_matrix, list_spectrum_files, read_bl03u_txt

ProgressCallback = Callable[[int, str], None]


@dataclass(frozen=True, eq=False)
class PeakSearchRequest:
    """Owned TOF/intensity arrays and detector settings captured on the GUI thread."""

    generation: int
    source: tuple[str, str] | None
    trim_start: int
    x: np.ndarray
    y: np.ndarray
    time_offset: float
    calibration: Calibration
    peak_kwargs: Mapping[str, Any]
    preset_label: str

    def detect(
        self,
        report_progress: ProgressCallback | None = None,
        check_cancelled: Callable[[], None] | None = None,
    ) -> list[Peak]:
        """Detect peaks using only the displayed trace and its captured settings."""
        if self.source is not None and self.source[0] == "sum":
            matrix = self._read_matrix(self.source[1], report_progress, check_cancelled)
            if len(matrix) > 1:
                if report_progress is not None:
                    report_progress(60, "正在联合寻峰")
                return detect_peaks_joint(
                    matrix,
                    time_offset=self.time_offset,
                    calibration=self.calibration,
                    peak_config=PeakDetectionConfig(**self.peak_kwargs),
                    check_cancelled=check_cancelled,
                ).peaks

        if report_progress is not None:
            report_progress(60, "正在分析单谱")
        return detect_peaks_by_algorithm(
            self.y,
            calibration=self.calibration,
            time_offset=self.time_offset,
            start_idx=0,
            end_idx=len(self.y),
            **self.peak_kwargs,
        )

    def _read_matrix(
        self, folder: str, report_progress: ProgressCallback | None, check_cancelled: Callable[[], None] | None,
    ) -> np.ndarray:
        """Verify the common axis and sum before releasing the individual file arrays."""
        files = list_spectrum_files(folder, suffixes=(".txt",))
        spectra = []
        last_percent = -1
        for index, path in enumerate(files):
            if check_cancelled is not None:
                check_cancelled()
            # Check every file, but bound queued UI updates for large folders.
            percent = 50 * index // len(files)
            if report_progress is not None and percent != last_percent:
                report_progress(percent, f"正在读取累计谱 {index + 1}/{len(files)}")
                last_percent = percent
            spectra.append(read_bl03u_txt(path, trim_start=self.trim_start))
        if report_progress is not None:
            report_progress(50, "正在对齐累计谱")
        offset, matrix = aligned_spectrum_matrix(spectra)
        if (
            offset != self.time_offset
            or not np.array_equal(spectra[0].x[:matrix.shape[1]], self.x)
            or not np.array_equal(matrix.sum(axis=0), self.y)
        ):
            raise ValueError("累计谱源数据已更改，请重新加载谱图后寻峰。")
        return matrix

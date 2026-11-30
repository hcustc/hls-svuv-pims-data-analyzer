from __future__ import annotations

import hashlib
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .joint_peak_detection import detect_peaks_joint
from .peak_detection import detect_peaks_by_algorithm
from .peak_sets import PeakSet, create_peak_set, verify_peak_set
from .project_lifecycle import project_root
from .project_settings import ProjectSettings
from .spectrum_io import aligned_spectrum_matrix, common_tof_axis, list_spectrum_files, read_bl03u_txt

ProgressCallback = Callable[[int, str], None]


def _report(callback: ProgressCallback | None, value: int, message: str) -> None:
    if callback is not None:
        callback(value, message)


def spectrum_folder_fingerprint(folder: Path, files: list[Path]) -> dict[str, Any]:
    """Fingerprint the sorted TXT listing used to generate or reopen a project peak set."""
    digest = hashlib.sha256()
    total_size = 0
    latest_mtime_ns = 0
    for path in files:
        stat = path.stat()
        relative = path.relative_to(folder).as_posix()
        total_size += stat.st_size
        latest_mtime_ns = max(latest_mtime_ns, stat.st_mtime_ns)
        digest.update(relative.encode("utf-8"))
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
    return {
        "exists": True,
        "kind": "folder",
        "file_count": len(files),
        "total_size": total_size,
        "latest_mtime_ns": latest_mtime_ns,
        "listing_sha256": digest.hexdigest(),
    }


def generate_project_peak_set(
    project_settings: ProjectSettings,
    *,
    progress_callback: ProgressCallback | None = None,
) -> PeakSet:
    """Generate a project-owned peak set using single or joint detection.

    This function deliberately stops after creating and verifying the immutable
    peak-set record. Activating it in ``ProjectSettings`` remains a UI-thread
    transaction so a failed project-config save cannot start curve analysis.
    """
    project_dir = project_root(project_settings).resolve()
    if not str(project_settings.sum_spectrum_folder or "").strip():
        raise FileNotFoundError("项目尚未登记累计谱目录。")
    source_folder = Path(project_settings.sum_spectrum_folder).expanduser()
    if not source_folder.is_absolute():
        source_folder = project_dir / source_folder
    source_folder = source_folder.resolve()
    if not source_folder.is_dir():
        raise FileNotFoundError(
            "项目累计谱目录不存在。请先在质谱工作台登记累计谱，或在项目管理中导入卡峰文件。"
        )

    files = list_spectrum_files(source_folder, suffixes=(".txt",))
    if not files:
        raise ValueError("项目累计谱目录中没有 .txt 质谱文件。请检查项目数据源后重试。")

    _report(progress_callback, 10, f"正在读取 {len(files)} 个累计谱文件…")
    peak_config = project_settings.to_peak_detection_config()
    calibration = project_settings.to_calibration()
    joint = None
    _report(progress_callback, 55, "正在分析项目质谱…")
    if len(files) > 1:
        time_offset, matrix = aligned_spectrum_matrix([read_bl03u_txt(path, trim_start=0) for path in files])
        joint = detect_peaks_joint(
            matrix, time_offset=time_offset, calibration=calibration, peak_config=peak_config
        )
        peaks = joint.peaks
    else:
        spectrum = read_bl03u_txt(files[0], trim_start=0)
        if not len(spectrum.y):
            raise ValueError("项目累计谱没有可用于寻峰的数值数据。")
        time_offset = float(common_tof_axis([spectrum])[0])
        peaks = detect_peaks_by_algorithm(
            spectrum.y,
            calibration=calibration,
            time_offset=time_offset,
            **peak_config.to_peak_kwargs(),
        )
    if not peaks:
        raise ValueError("项目累计谱未检出有效峰，未创建卡峰文件。" "请检查累计谱、定标和项目寻峰参数。")

    rows = [
        {
            "label": peak.species or "Unknown",
            "peak_index": int(round(float(peak.time))),
            "mz": float(peak.mz),
            "left_bound": int(round(float(peak.left_bound) + time_offset)),
            "right_bound": int(round(float(peak.right_bound) + time_offset)),
        }
        for peak in sorted(peaks, key=lambda item: (float(item.mz), float(item.time)))
    ]
    frame = pd.DataFrame(
        rows,
        columns=["label", "peak_index", "mz", "left_bound", "right_bound"],
    )
    csv_content = frame.to_csv(index=False).encode("utf-8-sig")
    source = {
        "scope": "project",
        "mode": "sum",
        "path": str(source_folder),
        "x_axis_mode": "mz",
        "time_offset": time_offset,
        "trim_start": 0,
        "calibration": {
            "a": float(project_settings.cal_a),
            "b": float(project_settings.cal_b),
            "c": float(project_settings.cal_c),
        },
        "fingerprint": spectrum_folder_fingerprint(source_folder, files),
    }
    manifest = {
        "version": 2,
        "peak_coordinates": "file_tof",
        "source": source,
        "created_from": {
            "tool": "project_analysis_preflight",
            "state": "automatic",
        },
        "peak_detection": peak_config.to_peak_kwargs(),
    }
    if joint is not None:
        manifest["peak_detection"] = {
            **peak_config.to_peak_kwargs(),
            "profile_algorithm": peak_config.algorithm,
            "algorithm": "joint",
        }
        manifest["joint"] = {
            **joint.metadata(),
            "row_files": [file.name for file in files],
            "n_points": matrix.shape[1],
            "tof_min_snr": peak_config.tof_min_snr,
            "detection_min_idx": peak_config.detection_min_idx,
        }
    _report(progress_callback, 85, "正在写入并登记项目卡峰集…")
    record = create_peak_set(
        project_dir,
        content=csv_content,
        extension=".csv",
        label=(
            f"自动生成 · {len(rows)} 个峰 · "
            f"{datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S')} UTC"
        ),
        origin="auto_generated",
        manifest=manifest,
        metadata={
            "peak_count": len(rows),
            "source_mode": "sum",
            "source_path": str(source_folder),
        },
    )
    verify_peak_set(project_dir, record)
    _report(progress_callback, 100, "项目卡峰集已生成并校验")
    return record

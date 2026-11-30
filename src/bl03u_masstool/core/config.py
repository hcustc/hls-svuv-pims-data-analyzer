from __future__ import annotations

import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from .calibration import Calibration
from .runtime_paths import ensure_user_copy, resource_path, runtime_read_path, writable_path

PROJECT_ROOT = resource_path(".")
CONFIG_ROOT = Path("config")
DEFAULT_APP_CONFIG = CONFIG_ROOT / "app.yaml"


PeakAlgorithm = Literal["tof_physics"]
DEFAULT_PEAK_ALGORITHM: PeakAlgorithm = "tof_physics"
_RETIRED_PEAK_ALGORITHMS = {"legacy", "prominence", "cwt", "ensemble", "adaptive"}


def normalize_peak_algorithm(value: str) -> PeakAlgorithm:
    """Migrate saved detector names at the input boundary."""
    name = value.strip().lower() if isinstance(value, str) else None
    if name == DEFAULT_PEAK_ALGORITHM or name in _RETIRED_PEAK_ALGORITHMS:
        return DEFAULT_PEAK_ALGORITHM
    raise ValueError(f"Unknown peak detection algorithm: {value!r}")


@dataclass
class PeakDetectionConfig:
    algorithm: PeakAlgorithm = DEFAULT_PEAK_ALGORITHM
    detection_min_idx: int = 3000
    tof_min_snr: float = 4.0

    def __post_init__(self) -> None:
        self.algorithm = normalize_peak_algorithm(self.algorithm)

    def to_peak_kwargs(self) -> dict[str, Any]:
        """Convert to kwargs dict for detect_peaks_by_algorithm()."""
        return asdict(self)


def project_path(path: str | Path) -> Path:
    return runtime_read_path(path)


def writable_project_path(path: str | Path) -> Path:
    return writable_path(path)


def readable_config_path(path: str | Path) -> Path:
    return runtime_read_path(path)


def writable_config_path(path: str | Path) -> Path:
    return writable_path(path)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with readable_config_path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def write_yaml_atomic(config_path: Path, data: dict[str, Any]) -> Path:
    """Replace a configuration only after the complete YAML has been flushed."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=config_path.parent,
            prefix=f".{config_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, config_path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
    return config_path


def load_app_config(path: str | Path = DEFAULT_APP_CONFIG) -> dict[str, Any]:
    return load_yaml(path)


def app_path(section: str, key: str, fallback: str) -> Path:
    config = load_app_config()
    value = config.get(section, {}).get(key, fallback)
    return project_path(value)


def species_database_path() -> Path:
    app = load_app_config()
    value = app.get("database", {}).get("pics", "database/species_database.sqlite")
    path = ensure_user_copy(value)
    from .db_migration import ensure_database_up_to_date

    ensure_database_up_to_date(path)
    return path


def resolve_species_database_path(configured_path: str | Path | None = None) -> Path:
    """Return an existing project PICS database, or the maintained default database."""
    value = str(configured_path or "").strip()
    if value:
        candidate = Path(value).expanduser()
        if candidate.is_file():
            return candidate
    return species_database_path()


def load_calibration_config(path: str | Path | None = None) -> Calibration:
    app = load_app_config()
    config_path = path or app.get("config", {}).get("calibration", "config/calibration.yaml")
    data = load_yaml(config_path)
    coefficients = data.get("calibration", {}).get("coefficients", {})
    return Calibration(
        a=float(coefficients["a"]),
        b=float(coefficients["b"]),
        c=float(coefficients["c"]),
    )


def save_calibration_config(calibration: Calibration, path: str | Path | None = None) -> Path:
    app = load_app_config()
    config_path = writable_config_path(path or app.get("config", {}).get("calibration", "config/calibration.yaml"))
    data = {
        "calibration": {
            "equation": "mz = c + b * tof + a * tof^2",
            "coefficients": {
                "a": float(calibration.a),
                "b": float(calibration.b),
                "c": float(calibration.c),
            },
        }
    }
    return write_yaml_atomic(config_path, data)


def load_calibration_points(path: str | Path | None = None) -> list[tuple[float, float]]:
    app = load_app_config()
    config_path = path or app.get("config", {}).get("calibration_points", "config/calibration_points.yaml")
    path_to_load = readable_config_path(config_path)
    if not path_to_load.exists():
        return []
    data = load_yaml(config_path)
    points = data.get("calibration_points", [])
    return [(float(item["tof"]), float(item["mz"])) for item in points]


def save_calibration_points(points: list[tuple[float, float]], path: str | Path | None = None) -> Path:
    app = load_app_config()
    config_path = writable_config_path(path or app.get("config", {}).get("calibration_points", "config/calibration_points.yaml"))
    data = {
        "calibration_points": [
            {"tof": float(tof), "mz": float(mz)}
            for tof, mz in points
        ]
    }
    return write_yaml_atomic(config_path, data)


def load_peak_detection_config(path: str | Path | None = None) -> PeakDetectionConfig:
    app = load_app_config()
    path_to_load = readable_config_path(path or app.get("config", {}).get("peak_detection", "config/peak_detection.yaml"))
    if not path_to_load.exists():
        return PeakDetectionConfig()
    data = load_yaml(path_to_load)
    values = data.get("peak_detection", {})
    defaults = asdict(PeakDetectionConfig())
    defaults.update({key: values[key] for key in defaults if key in values})
    return PeakDetectionConfig(
        algorithm=str(defaults["algorithm"]),
        detection_min_idx=int(defaults["detection_min_idx"]),
        tof_min_snr=float(defaults["tof_min_snr"]),
    )


def save_peak_detection_config(config: PeakDetectionConfig, path: str | Path | None = None) -> Path:
    app = load_app_config()
    config_path = writable_config_path(path or app.get("config", {}).get("peak_detection", "config/peak_detection.yaml"))
    return write_yaml_atomic(config_path, {"peak_detection": asdict(config)})


def load_peak_integration_config(path: str | Path | None = None) -> list[dict[str, Any]]:
    app = load_app_config()
    config_path = path or app.get("config", {}).get("peak_integration", "config/peak_integration.yaml")
    data = load_yaml(config_path)
    return list(data.get("peak_integration", {}).get("peaks", []))

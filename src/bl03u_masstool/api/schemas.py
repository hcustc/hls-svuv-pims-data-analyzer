"""Request payload schemas for the BL03U API."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, BeforeValidator, Field

from bl03u_masstool.core.config import PeakAlgorithm, normalize_peak_algorithm

# Accept saved client requests while advertising only the current algorithm.
CompatiblePeakAlgorithm = Annotated[PeakAlgorithm, BeforeValidator(normalize_peak_algorithm)]


class IsotopePayload(BaseModel):
    formula: str
    min_percent: float = 0.01


class PieStartPayload(BaseModel):
    folder: str
    database: str | None = None
    library_id: str | None = None
    algorithm: CompatiblePeakAlgorithm | None = None
    tof_min_snr: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    detection_min_idx: int | None = Field(default=None, ge=0)
    peak_source: str = "auto"
    manual_peak_path: str | None = None
    target_mz: str | None = None
    recursive: bool = True
    energy_decimals: int = 1
    gaussian: bool = False
    integration_method: str = "sum_counts"
    photon_mode: str | None = None
    normalize_by_time: bool | None = None
    light_source: str | None = None
    mass_discrimination: float | None = None
    replicate_mode: str = "off"


class PieFitPayload(BaseModel):
    species_ids: list[int] | None = None
    coefficient_mode: str = "fit"
    coefficients: dict[int, float] | None = None
    locked_species_ids: list[int] | None = None


__all__ = ["IsotopePayload", "PieFitPayload", "PieStartPayload"]

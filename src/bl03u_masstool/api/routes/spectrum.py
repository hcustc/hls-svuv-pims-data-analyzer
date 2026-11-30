"""Spectrum file and peak-detection routes."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request

from bl03u_masstool.api.schemas import CompatiblePeakAlgorithm
from bl03u_masstool.core.calibration import Calibration

_ALLOWED_SUFFIXES = {
    ".txt": ".txt",
    ".asc": ".asc",
    ".csv": ".csv",
    ".dat": ".dat",
    ".tsv": ".tsv",
}


def create_router(deps) -> APIRouter:
    router = APIRouter()

    async def read_uploaded_spectrum(request: Request, filename: str, *, full_trace: bool = False):
        content = await request.body()
        deps._check_upload_size(content)
        suffix = _ALLOWED_SUFFIXES.get(Path(filename).suffix.lower(), ".txt")
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete_on_close=False) as handle:
                handle.write(content)
                handle.close()
                if full_trace:
                    return deps.read_bl03u_txt(handle.name, trim_start=0)
                return deps.read_bl03u_txt(handle.name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/spectrum/read")
    async def read_spectrum(request: Request, filename: str = "spectrum.txt"):
        spectrum = await read_uploaded_spectrum(request, filename)
        return {"x": spectrum.x.tolist(), "y": spectrum.y.tolist()}

    @router.post("/spectrum/peaks")
    async def detect_peaks(
        request: Request,
        filename: str = "spectrum.txt",
        algorithm: Annotated[CompatiblePeakAlgorithm | None, Query(include_in_schema=False)] = None,
        tof_min_snr: Annotated[float | None, Query(gt=0, allow_inf_nan=False)] = None,
        detection_min_idx: Annotated[int | None, Query(ge=0)] = None,
        a: float = 3.66334e-7,
        b: float = 0.000637719,
        c: float = 0.272489072,
    ):
        try:
            config = deps.load_peak_detection_config()
            spectrum = await read_uploaded_spectrum(request, filename, full_trace=True)
            offset = float(spectrum.x[0]) if len(spectrum.x) else 0.0
            kwargs = config.to_peak_kwargs()
            if tof_min_snr is not None:
                kwargs["tof_min_snr"] = tof_min_snr
            if detection_min_idx is not None:
                kwargs["detection_min_idx"] = detection_min_idx
            peaks = deps.detect_peaks_by_algorithm(
                spectrum.y,
                calibration=Calibration(a, b, c),
                **kwargs,
                time_offset=offset,
            )
            return {"peaks": [peak.to_dict() for peak in peaks]}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/spectrum/sum")
    def sum_folder(folder: str):
        try:
            folder_path = deps._resolve_path(folder)
            spectrum = deps.sum_spectra(folder_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, NotADirectoryError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"x": spectrum.x.tolist(), "y": spectrum.y.tolist()}

    return router

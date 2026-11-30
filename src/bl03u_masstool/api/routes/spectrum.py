"""Spectrum file and peak-detection routes."""

from __future__ import annotations

from pathlib import Path
import tempfile

from fastapi import APIRouter, HTTPException, Request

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

    async def read_uploaded_spectrum(request: Request, filename: str):
        content = await request.body()
        deps._check_upload_size(content)
        suffix = _ALLOWED_SUFFIXES.get(Path(filename).suffix.lower(), ".txt")
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete_on_close=False) as handle:
                handle.write(content)
                handle.close()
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
        a: float = 3.66334e-7,
        b: float = 0.000637719,
        c: float = 0.272489072,
    ):
        spectrum = await read_uploaded_spectrum(request, filename)
        try:
            offset = float(spectrum.x[0]) if len(spectrum.x) else 0.0
            peaks = deps.detect_peaks_in_range(
                spectrum.y,
                calibration=Calibration(a, b, c),
                detection_min_idx=0,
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

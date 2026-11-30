"""Isotope calculation routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from bl03u_masstool.api.schemas import IsotopePayload


def create_router(deps) -> APIRouter:
    router = APIRouter()

    @router.post("/isotope")
    def isotope(payload: IsotopePayload):
        try:
            distribution = deps.calculate_isotope_distribution(
                payload.formula,
                min_percent=payload.min_percent,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"distribution": distribution}

    return router

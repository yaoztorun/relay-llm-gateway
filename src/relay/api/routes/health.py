"""Liveness endpoint."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from relay import __version__

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str


@router.get("/healthz", summary="Liveness probe")
async def healthz() -> HealthResponse:
    """Report that the process is running. Checks no external dependencies."""
    return HealthResponse(version=__version__)

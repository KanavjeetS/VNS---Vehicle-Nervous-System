"""Read-only local dashboard; no browser dependencies, telemetry collectors, or control API."""

from __future__ import annotations

from importlib.resources import files

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, Response

router = APIRouter()
_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'self'; script-src 'self'; connect-src 'self'; "
        "img-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


def _text(name: str) -> str:
    return files("vns").joinpath("twin_ui", name).read_text(encoding="utf-8")


@router.get("/dashboard", include_in_schema=False, response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    return HTMLResponse(_text("index.html"), headers=_HEADERS)


@router.get("/dashboard.css", include_in_schema=False)
def dashboard_css() -> Response:
    return Response(_text("dashboard.css"), media_type="text/css", headers=_HEADERS)


@router.get("/dashboard.js", include_in_schema=False)
def dashboard_js() -> Response:
    return Response(_text("dashboard.js"), media_type="text/javascript", headers=_HEADERS)

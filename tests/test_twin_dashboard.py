"""The local telemetry view is a read-only client, including its assets."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from vns.twin_dashboard import router


def test_dashboard_serves_local_assets_and_explicit_scope() -> None:
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        for path, mime in (
            ("/dashboard", "text/html"),
            ("/dashboard.js", "text/javascript"),
            ("/dashboard.css", "text/css"),
        ):
            result = client.get(path)
            assert result.status_code == 200
            assert result.headers["content-type"].startswith(mime)
            assert "connect-src 'self'" in result.headers["content-security-policy"]
            assert result.headers["cache-control"] == "no-store"
            assert client.post(path).status_code == 405
        assert "No physical vehicle is connected" in client.get("/dashboard").text

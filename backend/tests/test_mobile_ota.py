"""Tests for Mobile Companion OTA Self-Update endpoints (/api/mobile/version and /api/mobile/apk)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_mobile_version_and_apk_download(tmp_path: Path) -> None:
    storage_dir = tmp_path / "storage"
    mobile_dir = storage_dir / "mobile"
    mobile_dir.mkdir(parents=True, exist_ok=True)
    fake_apk = mobile_dir / "pipe-latest.apk"
    fake_apk.write_bytes(b"PK\x03\x04fake-apk-payload-bytes")

    settings = Settings(
        storage_dir=storage_dir,
        db_path=tmp_path / "pipe.db",
        auto_start_worker=False,
    )
    app = create_app(settings=settings)
    client = TestClient(app)

    res = client.get("/api/mobile/version")
    assert res.status_code == 200
    data = res.json()
    assert data["version"] == "2.0.0"
    assert data["build_number"] == 2
    assert data["apk_available"] is True
    assert data["apk_size_bytes"] > 0
    assert data["sha256"] is not None
    assert data["download_url"] == "/api/mobile/apk"

    dl = client.get("/api/mobile/apk")
    assert dl.status_code == 200
    assert dl.headers["content-type"] == "application/vnd.android.package-archive"
    assert dl.content.startswith(b"PK\x03\x04")

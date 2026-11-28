"""Unit tests for Instagram, Facebook Pages, and X (Twitter) publishers and REST API."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.adapters.publishers.base import mask_credentials, mask_secret
from app.adapters.publishers.facebook import FacebookPublisher, should_use_facebook_reel
from app.adapters.publishers.instagram import InstagramPublisher
from app.adapters.publishers.x_twitter import XTwitterPublisher, build_oauth1_header
from app.config import Settings
from app.main import create_app


def _mock_client_factory(handler):
    transport = httpx.MockTransport(handler)
    return lambda **kwargs: httpx.Client(transport=transport, **{k: v for k, v in kwargs.items() if k != "transport"})


def test_mask_secret_and_credentials():
    assert mask_secret("EAA1234567890XYZ") == "EAA1...0XYZ"
    assert mask_secret("short") == "*****"
    masked = mask_credentials({"ig_user_id": "1784140000", "access_token": "EAA1234567890XYZ"})
    assert masked["ig_user_id"] == "1784140000"
    assert masked["access_token"] == "EAA1...0XYZ"


def test_instagram_resumable_upload_uses_oauth_header(tmp_path: Path):
    mp4 = tmp_path / "clip.mp4"
    mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"A" * 1024)

    calls: list[tuple[str, str, dict[str, str]]] = []
    poll_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append((request.method, url, dict(request.headers)))
        if request.method == "POST" and url.endswith("/17841/media"):
            return httpx.Response(
                200,
                json={"id": "cont_99", "uri": "https://rupload.facebook.com/ig-api-upload/cont_99"},
            )
        if request.method == "POST" and "rupload.facebook.com/ig-api-upload/cont_99" in url:
            assert request.headers.get("authorization") == "OAuth IG_SECRET_TOKEN"
            assert request.headers.get("offset") == "0"
            assert int(request.headers.get("file_size", "0")) == mp4.stat().st_size
            return httpx.Response(200, json={"success": True})
        if request.method == "GET" and "/cont_99" in url:
            poll_count["n"] += 1
            code = "IN_PROGRESS" if poll_count["n"] == 1 else "FINISHED"
            return httpx.Response(200, json={"status_code": code})
        if request.method == "POST" and url.endswith("/17841/media_publish"):
            return httpx.Response(200, json={"id": "media_777"})
        if request.method == "GET" and "/media_777" in url:
            return httpx.Response(200, json={"permalink": "https://www.instagram.com/reel/ABC123/"})
        return httpx.Response(404, json={"error": {"message": f"Unexpected {url}"}})

    pub = InstagramPublisher(client_factory=_mock_client_factory(handler), poll_interval_sec=0.01)
    res = pub.publish_video(
        video_path=mp4,
        caption="Test reel #wuwa",
        credentials={"ig_user_id": "17841", "access_token": "IG_SECRET_TOKEN"},
    )
    assert res.post_id == "media_777"
    assert res.post_url == "https://www.instagram.com/reel/ABC123/"
    assert poll_count["n"] == 2


def test_facebook_auto_routes_landscape_to_feed_video_and_vertical_to_reel(tmp_path: Path):
    assert should_use_facebook_reel(width=1920, height=1080, duration_sec=45.0, fb_format="auto") is False
    assert should_use_facebook_reel(width=1080, height=1920, duration_sec=45.0, fb_format="auto") is True
    assert should_use_facebook_reel(width=1080, height=1920, duration_sec=180.0, fb_format="auto") is False
    assert should_use_facebook_reel(width=1920, height=1080, duration_sec=180.0, fb_format="reel") is True

    mp4 = tmp_path / "landscape.mp4"
    mp4.write_bytes(b"B" * 2048)

    phases: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        body = request.content.decode("latin1")
        if "graph-video.facebook.com" in url:
            if "upload_phase=start" in body or 'name="upload_phase"\r\n\r\nstart' in body:
                phases.append("start")
                return httpx.Response(
                    200,
                    json={
                        "upload_session_id": "sess_1",
                        "video_id": "vid_555",
                        "start_offset": "0",
                        "end_offset": "1024",
                    },
                )
            if "transfer" in body:
                phases.append("transfer")
                if 'name="start_offset"\r\n\r\n0' in body:
                    return httpx.Response(200, json={"start_offset": "1024", "end_offset": "2048"})
                return httpx.Response(200, json={"start_offset": "2048", "end_offset": "2048"})
            if "upload_phase=finish" in body:
                phases.append("finish")
                return httpx.Response(200, json={"success": True})
        return httpx.Response(404, text=f"Unexpected {url}")

    pub = FacebookPublisher(client_factory=_mock_client_factory(handler), direct_upload_max_bytes=0)
    res = pub.publish_video(
        video_path=mp4,
        caption="Episode 1",
        title="Episode 1",
        credentials={"page_id": "999888", "access_token": "FB_PAGE_TOKEN"},
        video_width=1920,
        video_height=1080,
        duration_sec=260.0,
        fb_format="auto",
    )
    assert res.post_id == "vid_555"
    assert res.post_url == "https://www.facebook.com/reel/vid_555/"
    assert phases == ["start", "transfer", "transfer", "finish"]


def test_x_v2_chunked_upload_and_oauth1_header(tmp_path: Path):
    header = build_oauth1_header(
        method="POST",
        url="https://api.x.com/2/tweets",
        api_key="ck",
        api_secret="cs",
        access_token="at",
        access_token_secret="ats",
    )
    assert header.startswith("OAuth ")
    assert 'oauth_signature_method="HMAC-SHA1"' in header
    assert 'oauth_consumer_key="ck"' in header

    mp4 = tmp_path / "xclip.mp4"
    mp4.write_bytes(b"X" * 1500)
    appended_chunks: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        assert request.headers.get("authorization", "").startswith("OAuth ")
        if request.method == "POST" and url.endswith("/2/media/upload/initialize"):
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["total_bytes"] == 1500
            assert payload["media_category"] == "tweet_video"
            return httpx.Response(200, json={"data": {"id": "media_x_1"}})
        if request.method == "POST" and url.endswith("/2/media/upload/media_x_1/append"):
            appended_chunks.append(len(request.content))
            return httpx.Response(204)
        if request.method == "POST" and url.endswith("/2/media/upload/media_x_1/finalize"):
            return httpx.Response(
                200,
                json={"data": {"id": "media_x_1", "processing_info": {"state": "succeeded"}}},
            )
        if request.method == "POST" and url.endswith("/2/tweets"):
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["media"]["media_ids"] == ["media_x_1"]
            return httpx.Response(201, json={"data": {"id": "189999999999"}})
        return httpx.Response(404, text=f"Unexpected {url}")

    pub = XTwitterPublisher(client_factory=_mock_client_factory(handler), chunk_size=1000)
    res = pub.publish_video(
        video_path=mp4,
        caption="Hello X",
        credentials={
            "api_key": "ck",
            "api_secret": "cs",
            "access_token": "at",
            "access_token_secret": "ats",
        },
    )
    assert res.post_id == "189999999999"
    assert res.post_url == "https://x.com/i/status/189999999999"
    assert len(appended_chunks) == 2


def test_publish_accounts_api_masks_tokens(tmp_path: Path):
    settings = Settings(
        storage_dir=tmp_path / "storage",
        db_path=tmp_path / "storage" / "test.db",
        auto_start_worker=False,
    )
    app = create_app(settings)
    client = TestClient(app)

    create_res = client.post(
        "/api/publish/accounts",
        json={
            "platform": "instagram",
            "label": "My IG",
            "credentials": {
                "ig_user_id": "178414001",
                "access_token": "EAAGm0PX4ZCpsBA_SUPER_SECRET_TOKEN_9876",
            },
        },
    )
    assert create_res.status_code == 200
    acc = create_res.json()["account"]
    assert acc["label"] == "My IG"
    assert acc["credentials"]["ig_user_id"] == "178414001"
    assert "SUPER_SECRET" not in acc["credentials"]["access_token"]
    assert acc["credentials"]["access_token"] == "EAAG...9876"

    list_res = client.get("/api/publish/accounts")
    assert list_res.status_code == 200
    assert len(list_res.json()["accounts"]) == 1

    del_res = client.delete(f"/api/publish/accounts/{acc['id']}")
    assert del_res.status_code == 200
    assert client.get("/api/publish/accounts").json()["accounts"] == []


def test_compute_part_plan_for_8m_1h_12h_and_large_files():
    from app.adapters.publishers.splitter import compute_part_plan

    # 8-minute (480s) video: Facebook skips splitting below 2 hours (both video and reel)
    fb_vid_8m = compute_part_plan(
        platform="facebook", fb_format="video", duration_sec=480.0, file_size_bytes=200_000_000
    )
    assert len(fb_vid_8m) == 1

    fb_reel_8m = compute_part_plan(
        platform="facebook", fb_format="reel", duration_sec=480.0, file_size_bytes=200_000_000
    )
    assert len(fb_reel_8m) == 1

    ig_reel_8m = compute_part_plan(
        platform="instagram", fb_format="auto", duration_sec=480.0, file_size_bytes=200_000_000
    )
    assert len(ig_reel_8m) == 1

    # 1h 59m (7140s) Facebook Page Video -> 1 part (skip splitting below 2 hours)
    fb_vid_under_2h = compute_part_plan(
        platform="facebook", fb_format="video", duration_sec=7140.0, file_size_bytes=2_500_000_000
    )
    assert len(fb_vid_under_2h) == 1

    # 2h 30m (9000s) Facebook Page Video -> 2 parts (auto-split > 2h)
    fb_vid_over_2h = compute_part_plan(
        platform="facebook", fb_format="video", duration_sec=9000.0, file_size_bytes=3_000_000_000
    )
    assert len(fb_vid_over_2h) == 2
    assert all((e - s) <= 7200.01 for s, e in fb_vid_over_2h)

    # 12-hour (43200s) Facebook Page Video -> 6 parts (each <= 2h)
    fb_vid_12h = compute_part_plan(
        platform="facebook", fb_format="video", duration_sec=43200.0, file_size_bytes=8_000_000_000
    )
    assert len(fb_vid_12h) == 6
    assert all((e - s) <= 7200.01 for s, e in fb_vid_12h)

    # 15 GB file (1 hour) -> splits into 2 parts under 9.2 GB each
    fb_vid_15gb = compute_part_plan(
        platform="facebook", fb_format="video", duration_sec=3600.0, file_size_bytes=15 * 1024**3
    )
    assert len(fb_vid_15gb) == 2


def test_prepare_publish_parts_vertical_reframe_ffmpeg(tmp_path: Path):
    import subprocess
    from app.adapters.publishers.splitter import prepare_publish_parts
    from app.config import Settings
    from app.pipeline.stages.audio_extraction import probe_media

    cfg = Settings()
    ffmpeg_bin = cfg.resolved_ffmpeg()
    ffprobe_bin = cfg.resolved_ffprobe()
    src = tmp_path / "landscape.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=640x360:d=2.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2.0",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(src),
        ],
        check=True,
    )
    parts = prepare_publish_parts(
        ffmpeg_bin=ffmpeg_bin,
        video_path=src,
        work_dir=tmp_path / "parts",
        platform="facebook",
        fb_format="reel",
        video_width=640,
        video_height=360,
        duration_sec=2.0,
        auto_split=True,
        reel_vertical_pad=True,
    )
    assert len(parts) == 1
    assert parts[0].width == 1080 and parts[0].height == 1920
    assert parts[0].video_path.exists()
    meta = probe_media(ffprobe_bin, parts[0].video_path)
    assert int(meta["width"]) == 1080 and int(meta["height"]) == 1920

"""Instagram Graph API v22.0 direct resumable Reels video publisher."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import httpx

from app.adapters.publishers.base import (
    BasePublisher,
    ConnectionTestResult,
    PublishError,
    PublishResult,
)

GRAPH_BASE = "https://graph.facebook.com/v22.0"


def _extract_meta_error(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        err = data.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or str(err)
            code = err.get("code")
            sub = err.get("error_subcode")
            parts = [msg]
            if code is not None:
                parts.append(f"(code {code}{f'/{sub}' if sub else ''})")
            return " ".join(parts)
    except Exception:
        pass
    return f"HTTP {resp.status_code}: {resp.text[:300]}"


class InstagramPublisher(BasePublisher):
    """
    Publishes local MP4 videos as Instagram Reels using Meta's resumable upload protocol
    (`rupload.facebook.com/ig-api-upload/`) so no public S3/URL hosting is required.
    """

    platform = "instagram"

    def __init__(
        self,
        *,
        client_factory: Callable[..., httpx.Client] = httpx.Client,
        poll_interval_sec: float = 4.0,
        max_poll_attempts: int = 90,
    ):
        self._client_factory = client_factory
        self._poll_interval_sec = poll_interval_sec
        self._max_poll_attempts = max_poll_attempts

    def test_connection(self, credentials: dict[str, Any]) -> ConnectionTestResult:
        ig_user_id = str(credentials.get("ig_user_id") or "").strip()
        access_token = str(credentials.get("access_token") or "").strip()
        if not ig_user_id or not access_token:
            return ConnectionTestResult(ok=False, message="Missing Instagram User ID or Access Token.")

        with self._client_factory(timeout=30.0) as client:
            resp = client.get(
                f"{GRAPH_BASE}/{ig_user_id}",
                params={"fields": "id,username,name", "access_token": access_token},
            )
            if resp.status_code != 200:
                return ConnectionTestResult(ok=False, message=_extract_meta_error(resp))
            data = resp.json()
            username = data.get("username") or data.get("name") or ig_user_id
            return ConnectionTestResult(
                ok=True,
                message=f"Connected to Instagram @{username}",
                account_handle=f"@{username}",
            )

    def publish_video(
        self,
        *,
        video_path: Path,
        caption: str,
        credentials: dict[str, Any],
        title: str | None = None,
        video_width: int = 1920,
        video_height: int = 1080,
        duration_sec: float = 0.0,
        fb_format: str = "auto",
        on_progress: Callable[[str], None] | None = None,
    ) -> PublishResult:
        ig_user_id = str(credentials.get("ig_user_id") or "").strip()
        access_token = str(credentials.get("access_token") or "").strip()
        if not ig_user_id or not access_token:
            raise PublishError("Instagram User ID and Access Token are required.")
        if not video_path.exists():
            raise PublishError(f"Video file not found: {video_path}")

        file_size = video_path.stat().st_size

        with self._client_factory(timeout=httpx.Timeout(300.0, connect=30.0)) as client:
            # Step 1: Create resumable Reels container
            if on_progress:
                on_progress("Creating Instagram Reels upload container...")
            init_resp = client.post(
                f"{GRAPH_BASE}/{ig_user_id}/media",
                data={
                    "media_type": "REELS",
                    "upload_type": "resumable",
                    "caption": caption[:2200],
                    "access_token": access_token,
                },
            )
            if init_resp.status_code != 200:
                raise PublishError(f"Instagram container init failed: {_extract_meta_error(init_resp)}")
            init_data = init_resp.json()
            container_id = str(init_data.get("id") or "")
            upload_uri = str(init_data.get("uri") or f"https://rupload.facebook.com/ig-api-upload/{container_id}")
            if not container_id:
                raise PublishError(f"Instagram did not return a container id: {init_data}")

            # Step 2: Upload raw binary MP4 via rupload.facebook.com (Authorization MUST be OAuth)
            if on_progress:
                on_progress(f"Uploading {file_size / (1024 * 1024):.1f} MB to Instagram...")
            video_bytes = video_path.read_bytes()
            up_resp = client.post(
                upload_uri,
                headers={
                    "Authorization": f"OAuth {access_token}",
                    "offset": "0",
                    "file_size": str(file_size),
                    "Content-Type": "application/octet-stream",
                },
                content=video_bytes,
            )
            if up_resp.status_code not in (200, 201):
                raise PublishError(f"Instagram binary upload failed: {_extract_meta_error(up_resp)}")

            # Step 3: Poll container processing status
            if on_progress:
                on_progress("Waiting for Instagram video processing...")
            for _ in range(self._max_poll_attempts):
                st_resp = client.get(
                    f"{GRAPH_BASE}/{container_id}",
                    params={"fields": "status_code,status", "access_token": access_token},
                )
                if st_resp.status_code != 200:
                    raise PublishError(f"Instagram status check failed: {_extract_meta_error(st_resp)}")
                st_data = st_resp.json()
                code = str(st_data.get("status_code") or "").upper()
                if code == "FINISHED":
                    break
                if code in ("ERROR", "EXPIRED"):
                    raise PublishError(f"Instagram processing failed ({code}): {st_data.get('status') or st_data}")
                time.sleep(self._poll_interval_sec)
            else:
                raise PublishError("Timed out waiting for Instagram to process the video container.")

            # Step 4: Publish container
            if on_progress:
                on_progress("Publishing Reel to Instagram...")
            pub_resp = client.post(
                f"{GRAPH_BASE}/{ig_user_id}/media_publish",
                data={
                    "creation_id": container_id,
                    "access_token": access_token,
                },
            )
            if pub_resp.status_code != 200:
                raise PublishError(f"Instagram publish failed: {_extract_meta_error(pub_resp)}")
            media_id = str(pub_resp.json().get("id") or "")

            # Best-effort permalink lookup
            permalink: str | None = None
            try:
                p_resp = client.get(
                    f"{GRAPH_BASE}/{media_id}",
                    params={"fields": "permalink", "access_token": access_token},
                )
                if p_resp.status_code == 200:
                    permalink = p_resp.json().get("permalink")
            except Exception:
                pass

            return PublishResult(
                platform=self.platform,
                post_id=media_id,
                post_url=permalink,
                extra={"container_id": container_id},
            )

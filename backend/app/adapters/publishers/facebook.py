"""Facebook Pages Graph API v22.0 video & Reels publisher."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import httpx

from app.adapters.publishers.base import (
    BasePublisher,
    ConnectionTestResult,
    PublishError,
    PublishResult,
)
from app.adapters.publishers.instagram import _extract_meta_error

GRAPH_BASE = "https://graph.facebook.com/v22.0"
GRAPH_VIDEO_BASE = "https://graph-video.facebook.com/v22.0"


def _truncate_utf8_title(title: str, max_bytes: int = 240) -> str:
    """Truncate a Facebook video title strictly by UTF-8 byte length (Meta cap is 255 UTF-8 bytes)."""
    cleaned = " ".join(title.split()).strip()
    if len(cleaned.encode("utf-8")) <= max_bytes:
        return cleaned
    # Preserve trailing " (Part X/Y)" suffix if present so multi-part titles stay distinguishable
    import re

    m = re.search(r"\s*\(Part\s+\d+/\d+\)$", cleaned)
    suffix = m.group(0) if m else ""
    base = cleaned[: m.start()].rstrip() if m else cleaned
    budget = max(16, max_bytes - len(suffix.encode("utf-8")) - 3)
    encoded = base.encode("utf-8")[:budget]
    trimmed = encoded.decode("utf-8", errors="ignore").rstrip(" ,;:-—")
    return f"{trimmed}...{suffix}".strip()


def should_use_facebook_reel(*, width: int, height: int, duration_sec: float, fb_format: str = "auto") -> bool:
    """
    Choose between Facebook Page Reels vs standard Page Feed Video:
    - 'reel' forces Reels
    - 'video' forces Page Feed Video
    - 'auto' uses Reels only for vertical (height > width) clips between 3s and 90s;
      landscape 16:9 or >90s clips go to Page Feed Video.
    """
    fmt = (fb_format or "auto").lower().strip()
    if fmt == "reel":
        return True
    if fmt == "video":
        return False
    is_vertical = height > width and width > 0
    return is_vertical and 3.0 <= duration_sec <= 90.0


class FacebookPublisher(BasePublisher):
    """Publishes local MP4 videos to a Facebook Page (auto-routing Reels vs Feed Video)."""

    platform = "facebook"

    def __init__(
        self,
        *,
        client_factory: Callable[..., httpx.Client] = httpx.Client,
        direct_upload_max_bytes: int = 48 * 1024 * 1024,  # <= 48 MB direct; > 48 MB uses chunked session (avoids HTTP 413)
    ):
        self._client_factory = client_factory
        self._direct_upload_max_bytes = direct_upload_max_bytes

    def _resolve_page_id(self, client: httpx.Client, page_id: str, access_token: str) -> tuple[str, str]:
        """
        Resolve the real Graph API Page ID.
        If `page_id` is blank or is a New Pages Experience profile URL ID (615...) that returns
        code 100/33, fall back to `GET /me?fields=id,name` which returns the token's true Page ID.
        """
        pid = page_id.strip()
        if pid:
            resp = client.get(
                f"{GRAPH_BASE}/{pid}",
                params={"fields": "id,name", "access_token": access_token},
            )
            if resp.status_code == 200:
                data = resp.json()
                return str(data.get("id") or pid), str(data.get("name") or pid)

        # Fallback: query /me directly (works for any Facebook Page Access Token)
        me_resp = client.get(
            f"{GRAPH_BASE}/me",
            params={"fields": "id,name,category", "access_token": access_token},
        )
        if me_resp.status_code == 200:
            me_data = me_resp.json()
            if me_data.get("id"):
                return str(me_data["id"]), str(me_data.get("name") or me_data["id"])
        raise PublishError(_extract_meta_error(me_resp))

    def test_connection(self, credentials: dict[str, Any]) -> ConnectionTestResult:
        page_id = str(credentials.get("page_id") or "").strip()
        access_token = str(credentials.get("access_token") or "").strip()
        if not access_token:
            return ConnectionTestResult(ok=False, message="Missing Facebook Page Access Token.")

        with self._client_factory(timeout=30.0) as client:
            try:
                resolved_id, name = self._resolve_page_id(client, page_id, access_token)
            except PublishError as exc:
                return ConnectionTestResult(ok=False, message=str(exc))
            note = f" (Graph ID: {resolved_id})" if page_id and resolved_id != page_id else ""
            return ConnectionTestResult(
                ok=True,
                message=f"Connected to Facebook Page '{name}'{note}",
                account_handle=str(name),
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
        page_id = str(credentials.get("page_id") or "").strip()
        access_token = str(credentials.get("access_token") or "").strip()
        if not access_token:
            raise PublishError("Facebook Page Access Token is required.")
        if not video_path.exists():
            raise PublishError(f"Video file not found: {video_path}")

        # Auto-resolve Graph API Page ID if blank or if a 615... profile URL ID was entered
        if not page_id or page_id.startswith("615"):
            with self._client_factory(timeout=30.0) as client:
                page_id, _ = self._resolve_page_id(client, page_id, access_token)

        use_reel = should_use_facebook_reel(
            width=video_width,
            height=video_height,
            duration_sec=duration_sec,
            fb_format=fb_format,
        )
        if use_reel:
            return self._publish_reel(
                page_id=page_id,
                access_token=access_token,
                video_path=video_path,
                caption=caption,
                on_progress=on_progress,
            )
        return self._publish_feed_video(
            page_id=page_id,
            access_token=access_token,
            video_path=video_path,
            caption=caption,
            title=title,
            on_progress=on_progress,
        )

    def _publish_reel(
        self,
        *,
        page_id: str,
        access_token: str,
        video_path: Path,
        caption: str,
        on_progress: Callable[[str], None] | None = None,
    ) -> PublishResult:
        file_size = video_path.stat().st_size
        with self._client_factory(timeout=httpx.Timeout(300.0, connect=30.0)) as client:
            if on_progress:
                on_progress("Initializing Facebook Page Reel upload...")
            start_resp = client.post(
                f"{GRAPH_BASE}/{page_id}/video_reels",
                data={"upload_phase": "start", "access_token": access_token},
            )
            if start_resp.status_code != 200:
                raise PublishError(f"Facebook Reel start failed: {_extract_meta_error(start_resp)}")
            start_data = start_resp.json()
            video_id = str(start_data.get("video_id") or "")
            upload_url = str(start_data.get("upload_url") or f"https://rupload.facebook.com/video-upload/{video_id}")
            if not video_id:
                raise PublishError(f"Facebook did not return video_id: {start_data}")

            if on_progress:
                on_progress(f"Uploading {file_size / (1024 * 1024):.1f} MB Reel to Facebook...")
            def _stream_file(path: Path, chunk_size: int = 1024 * 1024):
                with path.open("rb") as fh:
                    while True:
                        buf = fh.read(chunk_size)
                        if not buf:
                            break
                        yield buf

            up_resp = client.post(
                upload_url,
                headers={
                    "Authorization": f"OAuth {access_token}",
                    "offset": "0",
                    "file_size": str(file_size),
                    "Content-Type": "application/octet-stream",
                },
                content=_stream_file(video_path),
            )
            if up_resp.status_code not in (200, 201):
                raise PublishError(f"Facebook Reel binary upload failed: {_extract_meta_error(up_resp)}")

            if on_progress:
                on_progress("Publishing Facebook Page Reel...")
            fin_resp = client.post(
                f"{GRAPH_BASE}/{page_id}/video_reels",
                data={
                    "upload_phase": "finish",
                    "video_id": video_id,
                    "video_state": "PUBLISHED",
                    "description": caption,
                    "access_token": access_token,
                },
            )
            if fin_resp.status_code != 200:
                raise PublishError(f"Facebook Reel finish failed: {_extract_meta_error(fin_resp)}")

            return PublishResult(
                platform=self.platform,
                post_id=video_id,
                post_url=f"https://www.facebook.com/reel/{video_id}",
                extra={"format": "reel"},
            )

    def _publish_feed_video(
        self,
        *,
        page_id: str,
        access_token: str,
        video_path: Path,
        caption: str,
        title: str | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> PublishResult:
        import time

        file_size = video_path.stat().st_size
        size_mb = file_size / (1024 * 1024)
        with self._client_factory(timeout=httpx.Timeout(600.0, connect=30.0)) as client:
            # Fast single-stream upload for videos <= 950 MB (avoids 30-100 serial stop-and-wait
            # chunk round-trips over high-RTT routes, saturating TCP window cleanly)
            if 0 < file_size <= self._direct_upload_max_bytes:
                if on_progress:
                    on_progress(f"Streaming {size_mb:.1f} MB video directly to Facebook...")
                t0 = time.monotonic()
                form_data: dict[str, str] = {
                    "description": caption,
                    "published": "true",
                    "access_token": access_token,
                }
                if title:
                    form_data["title"] = _truncate_utf8_title(title, max_bytes=240)
                with video_path.open("rb") as fh:
                    up_resp = client.post(
                        f"{GRAPH_VIDEO_BASE}/{page_id}/videos",
                        data=form_data,
                        files={"source": (video_path.name, fh, "video/mp4")},
                    )
                if up_resp.status_code == 200:
                    video_id = str(up_resp.json().get("id") or "")
                    if not video_id:
                        raise PublishError(f"Facebook did not return video id: {up_resp.text[:200]}")
                    if on_progress:
                        dt = max(0.1, time.monotonic() - t0)
                        on_progress(f"Uploaded {size_mb:.1f} MB in {dt:.1f}s ({size_mb / dt:.1f} MB/s)")
                    return self._finalize_video_result(client, video_id, access_token)
                if up_resp.status_code != 413:
                    raise PublishError(f"Facebook direct video upload failed: {_extract_meta_error(up_resp)}")
                if on_progress:
                    on_progress("File exceeded direct upload cap (HTTP 413); switching to chunked session...")

            if on_progress:
                on_progress("Initializing chunked Facebook Page video upload session...")
            start_resp = client.post(
                f"{GRAPH_VIDEO_BASE}/{page_id}/videos",
                data={
                    "upload_phase": "start",
                    "file_size": str(file_size),
                    "access_token": access_token,
                },
            )
            if start_resp.status_code != 200:
                raise PublishError(f"Facebook video start failed: {_extract_meta_error(start_resp)}")
            start_data = start_resp.json()
            session_id = str(start_data.get("upload_session_id") or "")
            video_id = str(start_data.get("video_id") or "")
            start_offset = int(start_data.get("start_offset", 0))
            end_offset = int(start_data.get("end_offset", file_size))
            if not session_id or not video_id:
                raise PublishError(f"Facebook did not return upload_session_id/video_id: {start_data}")

            def _is_transient_meta_resp(resp: httpx.Response) -> bool:
                if resp.status_code >= 500 or resp.status_code in (408, 429):
                    return True
                try:
                    err = resp.json().get("error") or {}
                    if err.get("is_transient") is True:
                        return True
                    code = int(err.get("code") or 0)
                    subcode = int(err.get("error_subcode") or 0)
                    if code in (1, 2, 4, 17, 368, 6000) or subcode in (1363030, 1363037, 1363041):
                        return True
                except Exception:
                    pass
                return False

            t_start = time.monotonic()
            with video_path.open("rb") as fh:
                chunk_idx = 0
                while start_offset < end_offset:
                    chunk_idx += 1
                    fh.seek(start_offset)
                    chunk = fh.read(end_offset - start_offset)
                    if not chunk:
                        break
                    if on_progress:
                        pct = min(99, int((start_offset / max(1, file_size)) * 100))
                        dt = max(0.1, time.monotonic() - t_start)
                        mbps = (start_offset / (1024 * 1024)) / dt
                        spd = f" · {mbps:.1f} MB/s" if start_offset > 0 else ""
                        on_progress(f"Uploading Facebook Page video chunk {chunk_idx} ({pct}%{spd})...")

                    tr_resp: httpx.Response | None = None
                    last_exc: Exception | None = None
                    for attempt in range(1, 5):
                        try:
                            tr_resp = client.post(
                                f"{GRAPH_VIDEO_BASE}/{page_id}/videos",
                                data={
                                    "upload_phase": "transfer",
                                    "upload_session_id": session_id,
                                    "start_offset": str(start_offset),
                                    "access_token": access_token,
                                },
                                files={"video_file_chunk": ("chunk.mp4", chunk, "application/octet-stream")},
                            )
                            last_exc = None
                            if tr_resp.status_code == 200:
                                break
                            if not _is_transient_meta_resp(tr_resp) or attempt == 4:
                                break
                            wait_s = 2 ** attempt
                            if on_progress:
                                on_progress(
                                    f"Transient Facebook error on chunk {chunk_idx} (attempt {attempt}/4): "
                                    f"{_extract_meta_error(tr_resp)} — retrying in {wait_s}s..."
                                )
                            time.sleep(wait_s)
                        except (httpx.TimeoutException, httpx.TransportError) as exc:
                            last_exc = exc
                            if attempt == 4:
                                break
                            wait_s = 2 ** attempt
                            if on_progress:
                                on_progress(
                                    f"Network hiccup on chunk {chunk_idx} (attempt {attempt}/4): {exc} — retrying in {wait_s}s..."
                                )
                            time.sleep(wait_s)

                    if last_exc is not None:
                        raise PublishError(f"Facebook video chunk transfer failed after retries: {last_exc}") from last_exc
                    if tr_resp is None or tr_resp.status_code != 200:
                        detail = _extract_meta_error(tr_resp) if tr_resp is not None else "no response"
                        raise PublishError(f"Facebook video chunk transfer failed: {detail}")
                    tr_data = tr_resp.json()
                    next_start = int(tr_data.get("start_offset", end_offset))
                    next_end = int(tr_data.get("end_offset", end_offset))
                    if next_start <= start_offset and next_start < next_end:
                        raise PublishError("Facebook chunked upload offset did not advance.")
                    start_offset, end_offset = next_start, next_end

            if on_progress:
                on_progress("Finalizing Facebook Page video...")
            finish_data: dict[str, str] = {
                "upload_phase": "finish",
                "upload_session_id": session_id,
                "description": caption,
                "published": "true",
                "access_token": access_token,
            }
            if title:
                finish_data["title"] = _truncate_utf8_title(title, max_bytes=240)
            fin_resp: httpx.Response | None = None
            for attempt in range(1, 4):
                fin_resp = client.post(f"{GRAPH_VIDEO_BASE}/{page_id}/videos", data=finish_data)
                if fin_resp.status_code == 200:
                    break
                # Subcode 1363143 = title rejected by Meta; drop title and keep full text in description
                try:
                    err_sub = int((fin_resp.json().get("error") or {}).get("error_subcode") or 0)
                except Exception:
                    err_sub = 0
                if err_sub == 1363143 and "title" in finish_data:
                    finish_data.pop("title", None)
                    if on_progress:
                        on_progress("Facebook rejected video title (1363143); retrying finish with description only...")
                    continue
                if not _is_transient_meta_resp(fin_resp) or attempt == 3:
                    break
                time.sleep(2 ** attempt)
            if fin_resp is None or fin_resp.status_code != 200:
                detail = _extract_meta_error(fin_resp) if fin_resp is not None else "no response"
                raise PublishError(f"Facebook video finish failed: {detail}")

            return self._finalize_video_result(client, video_id, access_token)

    def _finalize_video_result(self, client: httpx.Client, video_id: str, access_token: str) -> PublishResult:
        # Fetch Meta's canonical permalink_url (Meta unified all FB videos into /reel/{id}/)
        post_url = f"https://www.facebook.com/reel/{video_id}/"
        try:
            meta_resp = client.get(
                f"{GRAPH_BASE}/{video_id}",
                params={"fields": "permalink_url", "access_token": access_token},
            )
            if meta_resp.status_code == 200:
                perm = str(meta_resp.json().get("permalink_url") or "").strip()
                if perm.startswith("http"):
                    post_url = perm
                elif perm.startswith("/"):
                    post_url = f"https://www.facebook.com{perm}"
        except Exception:
            pass

        return PublishResult(
            platform=self.platform,
            post_id=video_id,
            post_url=post_url,
            extra={"format": "video"},
        )

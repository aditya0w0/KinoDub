"""X (Twitter) API v2 chunked video upload + tweet creation publisher."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qsl, quote, urlsplit

import httpx

from app.adapters.publishers.base import (
    BasePublisher,
    ConnectionTestResult,
    PublishError,
    PublishResult,
)

X_API_BASE = "https://api.x.com/2"
CHUNK_SIZE_BYTES = 4 * 1024 * 1024  # 4 MB per APPEND chunk


def _pct(value: str) -> str:
    return quote(str(value), safe="~-._")


def build_oauth1_header(
    *,
    method: str,
    url: str,
    api_key: str,
    api_secret: str,
    access_token: str,
    access_token_secret: str,
    query_params: dict[str, str] | None = None,
) -> str:
    """Build an RFC 5849 OAuth 1.0a HMAC-SHA1 Authorization header (pure Python)."""
    parts = urlsplit(url)
    base_url = f"{parts.scheme.lower()}://{parts.netloc.lower()}{parts.path}"

    oauth_params = {
        "oauth_consumer_key": api_key,
        "oauth_nonce": secrets.token_hex(16),
        "oauth_signature_method": "HMAC-SHA1",
        "oauth_timestamp": str(int(time.time())),
        "oauth_token": access_token,
        "oauth_version": "1.0",
    }

    sig_params: list[tuple[str, str]] = []
    for k, v in parse_qsl(parts.query, keep_blank_values=True):
        sig_params.append((_pct(k), _pct(v)))
    if query_params:
        for k, v in query_params.items():
            sig_params.append((_pct(k), _pct(v)))
    for k, v in oauth_params.items():
        sig_params.append((_pct(k), _pct(v)))

    sig_params.sort()
    param_str = "&".join(f"{k}={v}" for k, v in sig_params)
    base_string = "&".join([method.upper(), _pct(base_url), _pct(param_str)])
    signing_key = f"{_pct(api_secret)}&{_pct(access_token_secret)}"

    digest = hmac.new(signing_key.encode("utf-8"), base_string.encode("utf-8"), hashlib.sha1).digest()
    oauth_params["oauth_signature"] = base64.b64encode(digest).decode("ascii")

    header_pairs = ", ".join(f'{_pct(k)}="{_pct(v)}"' for k, v in sorted(oauth_params.items()))
    return f"OAuth {header_pairs}"


def _extract_x_error(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict):
            if data.get("detail"):
                return f"{data.get('title') or 'X API Error'}: {data['detail']}"
            if isinstance(data.get("errors"), list) and data["errors"]:
                first = data["errors"][0]
                return str(first.get("message") or first.get("detail") or first)
    except Exception:
        pass
    return f"HTTP {resp.status_code}: {resp.text[:300]}"


class XTwitterPublisher(BasePublisher):
    """
    Publishes local MP4 videos to X using X API v2 chunked media upload:
      1. POST /2/media/upload/initialize
      2. POST /2/media/upload/{id}/append (4 MB chunks)
      3. POST /2/media/upload/{id}/finalize
      4. GET  /2/media/upload?media_id={id} (poll processing_info)
      5. POST /2/tweets

    Supports either OAuth 2.0 User Access Token (`bearer_token`) OR
    OAuth 1.0a User Context (`api_key`, `api_secret`, `access_token`, `access_token_secret`).
    """

    platform = "x"

    def __init__(
        self,
        *,
        client_factory: Callable[..., httpx.Client] = httpx.Client,
        chunk_size: int = CHUNK_SIZE_BYTES,
        max_poll_attempts: int = 90,
    ):
        self._client_factory = client_factory
        self._chunk_size = chunk_size
        self._max_poll_attempts = max_poll_attempts

    def _auth_headers(
        self,
        *,
        method: str,
        url: str,
        credentials: dict[str, Any],
        query_params: dict[str, str] | None = None,
    ) -> dict[str, str]:
        bearer = str(credentials.get("bearer_token") or "").strip()
        api_key = str(credentials.get("api_key") or "").strip()
        api_secret = str(credentials.get("api_secret") or "").strip()
        access_token = str(credentials.get("access_token") or "").strip()
        access_token_secret = str(credentials.get("access_token_secret") or "").strip()

        if api_key and api_secret and access_token and access_token_secret:
            auth = build_oauth1_header(
                method=method,
                url=url,
                api_key=api_key,
                api_secret=api_secret,
                access_token=access_token,
                access_token_secret=access_token_secret,
                query_params=query_params,
            )
            return {"Authorization": auth}
        if bearer:
            return {"Authorization": f"Bearer {bearer}"}
        raise PublishError(
            "X credentials missing. Provide either an OAuth 2.0 User Access Token or all four OAuth 1.0a keys."
        )

    def test_connection(self, credentials: dict[str, Any]) -> ConnectionTestResult:
        url = f"{X_API_BASE}/users/me"
        try:
            headers = self._auth_headers(method="GET", url=url, credentials=credentials)
        except PublishError as exc:
            return ConnectionTestResult(ok=False, message=str(exc))

        with self._client_factory(timeout=30.0) as client:
            resp = client.get(url, headers=headers)
            if resp.status_code != 200:
                return ConnectionTestResult(ok=False, message=_extract_x_error(resp))
            user = resp.json().get("data") or {}
            username = user.get("username") or user.get("name") or user.get("id") or "unknown"
            return ConnectionTestResult(
                ok=True,
                message=f"Connected to X @{username}",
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
        if not video_path.exists():
            raise PublishError(f"Video file not found: {video_path}")

        file_size = video_path.stat().st_size

        with self._client_factory(timeout=httpx.Timeout(300.0, connect=30.0)) as client:
            # Step 1: INITIALIZE
            if on_progress:
                on_progress("Initializing X v2 video upload...")
            init_url = f"{X_API_BASE}/media/upload/initialize"
            init_headers = self._auth_headers(method="POST", url=init_url, credentials=credentials)
            init_resp = client.post(
                init_url,
                headers=init_headers,
                json={
                    "total_bytes": file_size,
                    "media_type": "video/mp4",
                    "media_category": "tweet_video",
                },
            )
            if init_resp.status_code not in (200, 201, 202):
                raise PublishError(f"X media initialize failed: {_extract_x_error(init_resp)}")
            init_data = init_resp.json()
            media_id = str((init_data.get("data") or {}).get("id") or init_data.get("media_id_string") or "")
            if not media_id:
                raise PublishError(f"X did not return a media id: {init_data}")

            # Step 2: APPEND chunks
            append_url = f"{X_API_BASE}/media/upload/{media_id}/append"
            total_chunks = max(1, (file_size + self._chunk_size - 1) // self._chunk_size)
            with video_path.open("rb") as fh:
                seg_idx = 0
                while True:
                    chunk = fh.read(self._chunk_size)
                    if not chunk:
                        break
                    if on_progress:
                        on_progress(f"Uploading X video chunk {seg_idx + 1}/{total_chunks}...")
                    app_headers = self._auth_headers(method="POST", url=append_url, credentials=credentials)
                    app_resp = client.post(
                        append_url,
                        headers=app_headers,
                        data={"segment_index": str(seg_idx)},
                        files={"media": ("chunk.mp4", chunk, "application/octet-stream")},
                    )
                    if app_resp.status_code not in (200, 201, 202, 204):
                        raise PublishError(f"X media append chunk {seg_idx} failed: {_extract_x_error(app_resp)}")
                    seg_idx += 1

            # Step 3: FINALIZE
            if on_progress:
                on_progress("Finalizing X video upload...")
            fin_url = f"{X_API_BASE}/media/upload/{media_id}/finalize"
            fin_headers = self._auth_headers(method="POST", url=fin_url, credentials=credentials)
            fin_resp = client.post(fin_url, headers=fin_headers)
            if fin_resp.status_code not in (200, 201, 202):
                raise PublishError(f"X media finalize failed: {_extract_x_error(fin_resp)}")
            fin_data = fin_resp.json()
            proc_info = (fin_data.get("data") or {}).get("processing_info") or fin_data.get("processing_info")

            # Step 4: Poll STATUS while pending/in_progress
            if proc_info:
                status_url = f"{X_API_BASE}/media/upload"
                for _ in range(self._max_poll_attempts):
                    state = str(proc_info.get("state") or "").lower()
                    if state == "succeeded":
                        break
                    if state == "failed":
                        err = proc_info.get("error") or {}
                        raise PublishError(f"X video processing failed: {err.get('message') or err}")
                    wait_sec = max(1, min(30, int(proc_info.get("check_after_secs", 3))))
                    if on_progress:
                        pct = proc_info.get("progress_percent")
                        on_progress(
                            f"Waiting for X video processing{f' ({pct}%)' if pct is not None else ''}..."
                        )
                    time.sleep(wait_sec)
                    q = {"media_id": media_id}
                    st_headers = self._auth_headers(
                        method="GET", url=status_url, credentials=credentials, query_params=q
                    )
                    st_resp = client.get(status_url, headers=st_headers, params=q)
                    if st_resp.status_code != 200:
                        raise PublishError(f"X media status check failed: {_extract_x_error(st_resp)}")
                    st_data = st_resp.json()
                    proc_info = (st_data.get("data") or {}).get("processing_info") or st_data.get("processing_info") or {}
                else:
                    raise PublishError("Timed out waiting for X video processing.")

            # Step 5: Create Post
            if on_progress:
                on_progress("Publishing post to X...")
            tweet_url = f"{X_API_BASE}/tweets"
            tweet_headers = self._auth_headers(method="POST", url=tweet_url, credentials=credentials)
            tweet_resp = client.post(
                tweet_url,
                headers=tweet_headers,
                json={
                    "text": caption[:280],
                    "media": {"media_ids": [media_id]},
                },
            )
            if tweet_resp.status_code not in (200, 201):
                raise PublishError(f"X post creation failed: {_extract_x_error(tweet_resp)}")
            tweet_id = str((tweet_resp.json().get("data") or {}).get("id") or "")

            return PublishResult(
                platform=self.platform,
                post_id=tweet_id,
                post_url=f"https://x.com/i/status/{tweet_id}" if tweet_id else None,
                extra={"media_id": media_id},
            )

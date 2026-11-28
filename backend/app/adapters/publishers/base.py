"""Base types and helpers for social media video publishers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


class PublishError(RuntimeError):
    """Raised when a platform API rejects an upload or connection test."""


@dataclass
class ConnectionTestResult:
    ok: bool
    message: str
    account_handle: str | None = None


@dataclass
class PublishResult:
    platform: str
    post_id: str
    post_url: str | None = None
    extra: dict[str, Any] | None = None


SECRET_KEYS: frozenset[str] = frozenset(
    {
        "access_token",
        "bearer_token",
        "api_secret",
        "access_token_secret",
    }
)


def mask_secret(value: str | None) -> str:
    """Return a non-reversible masked preview of a token/secret for safe UI display."""
    if not value:
        return ""
    s = str(value).strip()
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}...{s[-4:]}"


def mask_credentials(credentials: dict[str, Any]) -> dict[str, str]:
    """Return a copy of credentials with secret fields masked and IDs preserved."""
    out: dict[str, str] = {}
    for k, v in credentials.items():
        if v is None:
            continue
        s = str(v)
        out[k] = mask_secret(s) if k in SECRET_KEYS else s
    return out


class BasePublisher(ABC):
    platform: str = ""

    @abstractmethod
    def test_connection(self, credentials: dict[str, Any]) -> ConnectionTestResult:
        """Verify credentials against the platform's live identity endpoint."""

    @abstractmethod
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
        """Upload and publish a local MP4 directly to the platform."""

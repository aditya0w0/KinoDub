"""Social platform video publishers (Instagram, Facebook Pages, X)."""

from app.adapters.publishers.base import (
    BasePublisher,
    ConnectionTestResult,
    PublishError,
    PublishResult,
    mask_credentials,
    mask_secret,
)
from app.adapters.publishers.facebook import FacebookPublisher
from app.adapters.publishers.instagram import InstagramPublisher
from app.adapters.publishers.x_twitter import XTwitterPublisher

__all__ = [
    "BasePublisher",
    "ConnectionTestResult",
    "PublishError",
    "PublishResult",
    "InstagramPublisher",
    "FacebookPublisher",
    "XTwitterPublisher",
    "mask_secret",
    "mask_credentials",
]

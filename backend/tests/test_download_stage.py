"""Unit tests for Bilibili DownloadStage aria2c acceleration & progress parsing."""

from app.pipeline.stages.download import (
    parse_download_progress,
    resolve_aria2c_path,
    validate_bilibili_url,
)


def test_resolve_bundled_aria2c():
    path = resolve_aria2c_path()
    assert path is not None
    assert path.exists()
    assert path.name.lower().startswith("aria2c")


def test_parse_download_progress_ytdlp():
    res = parse_download_progress("[download]  42.7% of  1.23GiB at  12.50MiB/s ETA 01:12")
    assert res == (42.7, None)


def test_parse_download_progress_aria2c():
    res = parse_download_progress("[#a1b2c3 45MiB/120MiB(37%) CN:16 DL:14.2MiB ETA:5s]")
    assert res == (37.0, "14.2MiB")


def test_validate_bili2233_and_share_text():
    assert validate_bilibili_url("【标题】 https://bili2233.cn/AbCd123") == "https://bili2233.cn/AbCd123"
    assert validate_bilibili_url("https://b23.tv/xyz999") == "https://b23.tv/xyz999"

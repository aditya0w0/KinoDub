"""Unit tests for VSR Big-LaMa Bilibili watermark auto-detection and ROI compositing."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np

from app.adapters.vsr_watermark import (
    WatermarkDetection,
    composite_inpainted_roi,
    detect_bilibili_watermark,
)


def _create_synthetic_video(out_path: Path, *, with_watermark: bool) -> None:
    """Create a 1.5s 640x360 synthetic video with changing background and optional corner logo."""
    container = av.open(str(out_path), mode="w")
    stream = container.add_stream("mpeg4", rate=20)
    stream.width = 640
    stream.height = 360
    stream.pix_fmt = "yuv420p"

    rng = np.random.default_rng(42)
    for i in range(30):
        # Shifting dark gradient background so no background edge is static
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        base = (i * 7) % 90 + 20
        img[:, :, 0] = base
        img[:, :, 1] = (base + 15) % 120
        img[:, :, 2] = (base + 30) % 120
        # Moving stripe
        sx = (i * 19) % 580
        img[:, sx : sx + 40, :] = 140
        if with_watermark:
            # Static bright logo block with crisp text-like strokes in top-right corner
            img[12:34, 510:620, :] = 240
            img[16:30, 520:540, :] = 50
            img[16:30, 555:575, :] = 50
            img[16:30, 590:610, :] = 50
        else:
            # Add minor random grain
            img = np.clip(img.astype(np.int16) + rng.integers(-3, 4, size=img.shape), 0, 255).astype(np.uint8)

        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        for pkt in stream.encode(frame):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


def test_detect_bilibili_watermark_positive_and_negative(tmp_path: Path):
    wm_vid = tmp_path / "with_wm.mp4"
    clean_vid = tmp_path / "clean.mp4"
    _create_synthetic_video(wm_vid, with_watermark=True)
    _create_synthetic_video(clean_vid, with_watermark=False)

    det = detect_bilibili_watermark(wm_vid, n_samples=12)
    assert det is not None
    assert det.zone == "top_right"
    x0, y0, x1, y1 = det.bbox
    assert x0 <= 530 and x1 >= 610
    assert y0 <= 16 and y1 >= 30
    assert det.mask_roi.max() == 255

    det_clean = detect_bilibili_watermark(clean_vid, n_samples=12)
    assert det_clean is None


def test_composite_inpainted_roi_only_modifies_masked_region():
    frame = np.full((100, 100, 3), 20, dtype=np.uint8)
    inpainted = np.full((40, 40, 3), 200, dtype=np.uint8)
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[10:20, 10:20] = 255
    alpha = (mask > 0).astype(np.float32)[:, :, None]

    det = WatermarkDetection(
        zone="top_right",
        bbox=(60, 0, 100, 40),
        roi_bbox=(60, 0, 100, 40),
        mask_roi=mask,
        alpha_roi=alpha,
        video_width=100,
        video_height=100,
        score=100,
    )
    out = composite_inpainted_roi(frame.copy(), inpainted, det)
    # Outside ROI untouched
    assert int(out[0, 0, 0]) == 20
    # Inside ROI but outside mask untouched
    assert int(out[0, 60, 0]) == 20
    # Inside mask replaced with inpainted pixels
    assert int(out[15, 75, 0]) == 200


def test_vsr_yuv420_roi_batch_preserves_unmasked_pixels_bit_exact(tmp_path: Path):
    import torch
    from app.adapters.vsr_watermark import VSRLaMaAdapter
    from app.core.model_manager import ModelSpec

    class _ConstantWhiteLaMa:
        def __call__(self, img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return torch.ones_like(img)

    spec = ModelSpec(
        key="vsr-big-lama",
        display_name="VSR Test",
        category="inpaint",
        model_id="test",
        estimated_vram_mb=100,
        requires_gpu=False,
    )
    adapter = VSRLaMaAdapter(spec, models_dir=tmp_path)
    adapter._model = _ConstantWhiteLaMa()
    adapter._device = "cpu"
    adapter._is_loaded = True

    h, w = 40, 48
    y_crop = np.full((h, w), 50, dtype=np.uint8)
    u_crop = np.full((h // 2, w // 2), 110, dtype=np.uint8)
    v_crop = np.full((h // 2, w // 2), 140, dtype=np.uint8)

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[12:24, 16:32] = 255
    alpha = (mask > 0).astype(np.float32)[:, :, None]

    y_out, u_out, v_out = adapter.inpaint_yuv420_roi_batch([y_crop, y_crop], [u_crop, u_crop], [v_crop, v_crop], mask, alpha, bt709=True)
    assert y_out.shape == (2, h, w)
    assert u_out.shape == (2, h // 2, w // 2)
    assert v_out.shape == (2, h // 2, w // 2)
    # Unmasked pixels MUST be 100% bit-exact untouched
    assert int(y_out[0, 0, 0]) == 50
    assert int(u_out[0, 0, 0]) == 110
    assert int(v_out[0, 0, 0]) == 140
    # Masked pixels replaced with BT.709 limited-range white (Y=235, U=128, V=128)
    assert int(y_out[0, 18, 22]) == 235
    assert int(u_out[0, 9, 11]) == 128
    assert int(v_out[0, 9, 11]) == 128


def test_detect_hardsub_band_and_dynamic_inpainting(tmp_path: Path):
    import torch
    from app.adapters.vsr_watermark import VSRLaMaAdapter, detect_hardsub_band
    from app.core.model_manager import ModelSpec

    # Create synthetic video with dynamic white-on-black-outline hardsubs in bottom band y=[295..325]
    vid = tmp_path / "with_hardsubs.mp4"
    container = av.open(str(vid), mode="w")
    stream = container.add_stream("mpeg4", rate=20)
    stream.width = 640
    stream.height = 360
    stream.pix_fmt = "yuv420p"

    for i in range(30):
        img = np.full((360, 640, 3), 65, dtype=np.uint8)
        # Draw bold white text blocks with black outline on frames 0..23 (varying x positions)
        if i < 24:
            x0 = 160 + (i % 4) * 20
            img[292:326, x0 - 4 : x0 + 260, :] = 10  # black outline
            for k in range(8):
                cx = x0 + k * 30
                img[296:322, cx : cx + 18, :] = 250  # crisp white strokes
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        for pkt in stream.encode(frame):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()

    band = detect_hardsub_band(vid, n_samples=12)
    assert band is not None
    assert band.band_y0 <= 300 and band.band_y1 >= 320
    assert (band.roi_bbox[2] - band.roi_bbox[0]) % 2 == 0
    assert (band.roi_bbox[3] - band.roi_bbox[1]) % 2 == 0

    # Verify inpaint_yuv420_hardsub_batch skips clean frames and inpaints active hardsub frames
    class _ConstantMidGrayLaMa:
        def __call__(self, img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return torch.full_like(img, 0.4)

    spec = ModelSpec(
        key="vsr-big-lama",
        display_name="VSR Test",
        category="inpaint",
        model_id="test",
        estimated_vram_mb=100,
        requires_gpu=False,
    )
    adapter = VSRLaMaAdapter(spec, models_dir=tmp_path)
    adapter._model = _ConstantMidGrayLaMa()
    adapter._device = "cpu"
    adapter._is_loaded = True

    rh, rw = 96, 200
    clean_y = np.full((rh, rw), 80, dtype=np.uint8)
    clean_u = np.full((rh // 2, rw // 2), 128, dtype=np.uint8)
    clean_v = np.full((rh // 2, rw // 2), 128, dtype=np.uint8)

    sub_y = clean_y.copy()
    sub_y[34:62, 40:150] = 20  # black outline
    sub_y[38:58, 46:144] = 235  # bright white subtitle text

    y_out, u_out, v_out, n_inp = adapter.inpaint_yuv420_hardsub_batch(
        [clean_y, sub_y],
        [clean_u, clean_u],
        [clean_v, clean_v],
        band_rel_y0=30,
        band_rel_y1=66,
        bt709=True,
    )
    assert n_inp == 1  # Only the subtitle frame ran Big-LaMa; clean frame skipped!
    assert np.array_equal(y_out[0], clean_y)  # Clean frame 100% untouched
    assert int(y_out[1, 0, 0]) == 80  # Outside text mask 100% untouched
    assert int(y_out[1, 48, 90]) < 150  # Bright white subtitle text erased!

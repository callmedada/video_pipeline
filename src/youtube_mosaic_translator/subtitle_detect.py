from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import MosaicRegion

# Morphological kernel reused across both detection passes.
_KERNEL_3x3 = np.ones((3, 3), dtype=np.uint8)


def detect_subtitle_regions(
    video_path: Path,
    *,
    n_samples: int = 30,
    skip_top_fraction: float = 0.15,
    padding: int = 30,
    block_size: int = 25,
    temporal_fps: float = 4.0,
    min_gap_seconds: float = 0.4,
    time_pad_seconds: float = 0.15,
) -> list[MosaicRegion]:
    """
    Two-pass detection:
      Pass 1 (spatial)  — sample n_samples frames, find rows where subtitles appear on average.
      Pass 2 (temporal) — scan every 1/temporal_fps seconds and record when each band is active.

    Returns MosaicRegion objects with tight start/end times so the mosaic disappears
    when the subtitle disappears.
    """
    try:
        import cv2
    except ImportError:
        raise RuntimeError("opencv-python is required: pip install opencv-python")

    cap = cv2.VideoCapture(str(video_path))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps_src
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    if duration <= 0 or frame_h <= 0 or frame_w <= 0:
        cap.release()
        return []

    # ── Pass 1: spatial ───────────────────────────────────────────────────────
    # Sample from 1%–99% so the very first/last frames are included.
    # This ensures intro/outro subtitles (which appear only briefly) are sampled.
    sample_times = [
        duration * (0.01 + 0.98 * i / max(n_samples - 1, 1))
        for i in range(n_samples)
    ]

    # Use per-frame MAX (not average) so a subtitle that appears in even one
    # sample frame can be detected regardless of how rarely it occurs.
    frame_best = np.zeros(frame_h, dtype=np.float32)
    frames_read = 0

    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        row_edge   = np.sum(edges > 0, axis=1).astype(np.float32) / frame_w
        row_bright = np.sum(gray > 200, axis=1).astype(np.float32) / frame_w
        # Dark-bar subtitles: bright text on a near-black background.
        # gray < 50 excludes red/coloured graphics (red ≈ 76 gray).
        row_dark   = np.sum(gray < 50, axis=1).astype(np.float32) / frame_w
        # Floating outlined text (yellow/white with dark border on video content).
        # Key insight: subtitle text is BRIGHT (>190) AND adjacent to DARK outline (<60).
        # Smooth bright content (white shirts, walls) lacks these dark outline neighbors.
        bright_mask = (gray > 190).astype(np.uint8)
        dark_mask   = (gray < 60).astype(np.uint8)
        near_dark   = cv2.dilate(dark_mask, _KERNEL_3x3, iterations=2)
        row_outlined = np.sum(bright_mask & near_dark, axis=1).astype(np.float32) / frame_w

        score_bar   = row_edge * row_bright * row_dark
        score_float = row_edge * row_outlined
        frame_score = np.maximum(score_bar, score_float)
        frame_best = np.maximum(frame_best, frame_score)
        frames_read += 1

    if frames_read == 0:
        cap.release()
        return []

    combined = frame_best

    skip_rows = int(frame_h * skip_top_fraction)
    combined[:skip_rows] = 0.0

    smoothed = np.convolve(combined, np.ones(9, dtype=np.float32) / 9, mode="same")

    active = smoothed[skip_rows:]
    if active.max() == 0.0:
        cap.release()
        return []
    # Higher threshold for max-based scoring (compensates for noise amplification)
    threshold = active.mean() + 3.0 * active.std()

    mask = smoothed > threshold
    raw_bands: list[tuple[int, int]] = []
    in_band = False
    band_start = 0
    for i in range(frame_h):
        if mask[i] and not in_band:
            band_start = i
            in_band = True
        elif not mask[i] and in_band:
            if i - band_start >= 8:
                raw_bands.append((band_start, i))
            in_band = False
    if in_band and frame_h - band_start >= 8:
        raw_bands.append((band_start, frame_h))

    if not raw_bands:
        cap.release()
        return []

    # Pad and merge
    padded = [(max(0, y0 - padding), min(frame_h, y1 + padding)) for y0, y1 in raw_bands]
    merged: list[tuple[int, int]] = []
    for y0, y1 in sorted(padded):
        if merged and y0 <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], y1))
        else:
            merged.append((y0, y1))

    # ── Pass 2: temporal ──────────────────────────────────────────────────────
    # Scan the full video at temporal_fps and score each band per frame.
    step = 1.0 / temporal_fps
    n_steps = int(duration / step) + 1
    scan_times = [i * step for i in range(n_steps) if i * step <= duration]

    n_bands = len(merged)
    # band_scores[bi] = list of (time, score)
    band_scores: list[list[tuple[float, float]]] = [[] for _ in range(n_bands)]

    for t in scan_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        for bi, (y0, y1) in enumerate(merged):
            roi = gray[y0:y1, :]
            if roi.size == 0:
                continue
            e = cv2.Canny(roi, 50, 150)
            e_frac      = np.sum(e > 0) / roi.size
            bright_frac = np.sum(roi > 200) / roi.size
            dark_frac   = np.sum(roi < 50) / roi.size
            bright_mask = (roi > 190).astype(np.uint8)
            dark_mask   = (roi < 60).astype(np.uint8)
            near_dark   = cv2.dilate(dark_mask, _KERNEL_3x3, iterations=2)
            outlined_frac = np.sum(bright_mask & near_dark) / roi.size
            score_bar   = e_frac * bright_frac * dark_frac
            score_float = e_frac * outlined_frac
            band_scores[bi].append((t, float(max(score_bar, score_float))))

    cap.release()

    # ── Build MosaicRegion list ───────────────────────────────────────────────
    regions: list[MosaicRegion] = []

    for bi, (y0, y1) in enumerate(merged):
        scores = band_scores[bi]
        if not scores:
            continue

        score_values = [s for _, s in scores]
        peak = max(score_values)

        if peak == 0.0:
            continue

        # 25% of peak separates "subtitle present" from background noise
        on_threshold = peak * 0.25
        on_times = [t for t, s in scores if s >= on_threshold]

        if not on_times:
            continue

        segments = _merge_segments(on_times, min_gap=min_gap_seconds)

        for seg_start, seg_end in segments:
            regions.append(MosaicRegion(
                start=max(0.0, seg_start - time_pad_seconds),
                end=min(duration, seg_end + time_pad_seconds),
                x=0,
                y=y0,
                width=frame_w,
                height=y1 - y0,
                block_size=block_size,
            ))

    # ── Stability check ───────────────────────────────────────────────────────
    # If only ONE subtitle band was found, the subtitle is at a fixed y-position
    # throughout the video (no jumping between different bands).
    # In that case, mosaic the entire duration to eliminate brief inter-sentence
    # gaps where the text is transitioning and the dynamic scan misses it.
    #
    # If MULTIPLE bands were found, subtitles shift y-position between scenes
    # (e.g. talking-head vs. footage clips), so keep the precise time segments.
    if len(merged) == 1 and regions:
        y0, y1 = merged[0]
        return [MosaicRegion(
            start=0.0,
            end=duration,
            x=0,
            y=y0,
            width=frame_w,
            height=y1 - y0,
            block_size=block_size,
        )]

    return regions


def detect_watermark_regions(
    video_path: Path,
    *,
    n_samples: int = 20,
    scan_top_fraction: float = 0.20,
    min_area_px: int = 1500,
    padding: int = 15,
    block_size: int = 20,
) -> list[MosaicRegion]:
    """
    Detect persistent watermarks using temporal edge consistency.

    Watermarks have stable edges across all frames (low inter-frame variance).
    Natural video content changes frame-to-frame (high variance).
    Only scans the top scan_top_fraction of the frame — the zone subtitle detection skips.
    """
    try:
        import cv2
    except ImportError:
        raise RuntimeError("opencv-python is required: pip install opencv-python")

    cap = cv2.VideoCapture(str(video_path))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps_src
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    if duration <= 0 or frame_h <= 0 or frame_w <= 0:
        cap.release()
        return []

    scan_h = int(frame_h * scan_top_fraction)

    sample_times = [
        duration * (0.01 + 0.98 * i / max(n_samples - 1, 1))
        for i in range(n_samples)
    ]

    edge_sum = np.zeros((scan_h, frame_w), dtype=np.float32)
    edge_sq_sum = np.zeros((scan_h, frame_w), dtype=np.float32)
    frames_read = 0

    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        roi = gray[:scan_h, :]
        edges = (cv2.Canny(roi, 50, 150) > 0).astype(np.float32)
        edge_sum += edges
        edge_sq_sum += edges * edges
        frames_read += 1

    cap.release()

    if frames_read < 3:
        return []

    mean_e = edge_sum / frames_read
    # E[X²] − E[X]², clipped to avoid tiny negative floats from rounding
    var_e = np.clip(edge_sq_sum / frames_read - mean_e ** 2, 0.0, None)
    std_e = np.sqrt(var_e)

    # Consistency: edges that are BOTH persistent (high mean) AND stable (low std).
    # For a binary edge pixel, max std = 0.5; normalise so 0.5 → 0 weight.
    consistency = mean_e * (1.0 - std_e / 0.5)
    consistency = np.clip(consistency, 0.0, None)

    # Blur heavily to merge nearby high-consistency pixels into compact blobs.
    blur_k = 41  # odd, ~40 px radius
    smoothed = cv2.GaussianBlur(consistency, (blur_k, blur_k), 0)

    mu = float(smoothed.mean())
    sigma = float(smoothed.std())
    threshold = mu + 3.0 * sigma

    if threshold <= 0.01:  # no meaningful signal — no watermark
        return []

    mask = (smoothed >= threshold).astype(np.uint8)
    n_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask)

    # Reject components whose center is in the bottom 20% of the scan zone.
    # That zone borders the actual video content; real watermarks live near the top.
    max_center_y = int(scan_h * 0.80)

    regions: list[MosaicRegion] = []
    for label_id in range(1, n_labels):  # label 0 is background
        x0, y0, w, h, area = stats[label_id]
        center_y = y0 + h // 2
        if area < min_area_px or center_y > max_center_y:
            continue
        x0p = max(0, x0 - padding)
        y0p = max(0, y0 - padding)
        x1p = min(frame_w, x0 + w + padding)
        y1p = min(frame_h, y0 + h + padding)
        regions.append(MosaicRegion(
            start=0.0,
            end=duration,
            x=x0p,
            y=y0p,
            width=x1p - x0p,
            height=y1p - y0p,
            block_size=block_size,
        ))

    return regions


def _merge_segments(
    times: list[float],
    min_gap: float,
) -> list[tuple[float, float]]:
    """Group sorted timestamps into contiguous segments, bridging gaps < min_gap."""
    if not times:
        return []
    seg_start = times[0]
    seg_end = times[0]
    segments: list[tuple[float, float]] = []
    for t in times[1:]:
        if t - seg_end <= min_gap:
            seg_end = t
        else:
            segments.append((seg_start, seg_end))
            seg_start = t
            seg_end = t
    segments.append((seg_start, seg_end))
    return segments

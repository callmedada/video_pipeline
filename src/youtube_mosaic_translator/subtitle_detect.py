from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .auto_models import DenseChineseSegment, VisualTextCandidate
from .config import MosaicRegion

# Morphological kernel reused across both detection passes.
_KERNEL_3x3 = np.ones((3, 3), dtype=np.uint8)
_CHINESE_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
PADDLEOCR_INSTALL_HINT = (
    "PaddleOCR is required for Chinese text cleanup. Install project dependencies "
    'with: python -m pip install -e ".[dev]". Then verify with: '
    'python -c "import paddle; paddle.utils.run_check(); from paddleocr import PaddleOCR"'
)


class PaddleOCRUnavailableError(RuntimeError):
    """Raised when Chinese OCR is required but PaddleOCR cannot be imported or initialized."""


@dataclass(frozen=True)
class ChineseTextDetection:
    timestamp: float
    text: str
    confidence: float
    x: int
    y: int
    width: int
    height: int
    area_fraction: float


@dataclass(frozen=True)
class ChineseTextAnalysis:
    regions: list[MosaicRegion]
    detections: list[ChineseTextDetection]
    dense_segments: list[DenseChineseSegment]
    visual_text_candidates: list[VisualTextCandidate]
    stats: dict[str, Any]


def analyze_chinese_text_regions(
    video_path: Path,
    *,
    sample_fps: float = 1.0,
    min_confidence: float = 0.45,
    padding: int = 10,
    block_size: int = 25,
    dense_area_threshold: float = 0.06,
    dense_min_duration: float = 0.6,
    dense_time_padding: float = 0.25,
    cache_dir: Path | None = None,
    require_ocr: bool = False,
    fallback_to_heuristics: bool = True,
) -> ChineseTextAnalysis:
    """
    OCR every sampled frame, keep only recognized Chinese text, and classify
    high-density spans as replacement candidates.

    If PaddleOCR is unavailable and require_ocr is false, this can fall back
    to subtitle/watermark heuristics for older callers.
    """
    try:
        import cv2
    except ImportError:
        raise RuntimeError("opencv-contrib-python is required: pip install opencv-contrib-python")

    cap = cv2.VideoCapture(str(video_path))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps_src if frame_count > 0 else 0.0
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    if duration <= 0 or frame_w <= 0 or frame_h <= 0:
        cap.release()
        return ChineseTextAnalysis(
            regions=[],
            detections=[],
            dense_segments=[],
            visual_text_candidates=[],
            stats={},
        )

    ocr = _build_paddle_ocr(required=require_ocr)
    if ocr is None:
        cap.release()
        fallback_regions = (
            detect_subtitle_regions(video_path) + detect_watermark_regions(video_path)
            if fallback_to_heuristics
            else []
        )
        analysis = ChineseTextAnalysis(
            regions=fallback_regions,
            detections=[],
            dense_segments=[],
            visual_text_candidates=[],
            stats={
                "ocr_provider": "heuristic_fallback",
                "duration": duration,
                "frame_width": frame_w,
                "frame_height": frame_h,
                "region_count": len(fallback_regions),
                "warning": "PaddleOCR is not available; Chinese-specific filtering was skipped.",
            },
        )
        if cache_dir:
            write_chinese_text_analysis(analysis, cache_dir)
        return analysis

    step = 1.0 / max(sample_fps, 0.1)
    sample_times = [i * step for i in range(int(duration / step) + 1) if i * step <= duration]
    detections: list[ChineseTextDetection] = []
    dense_times: list[float] = []

    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        frame_area = max(frame_w * frame_h, 1)
        frame_area_fraction = 0.0
        for item in _iter_ocr_items(ocr, frame):
            text = item["text"].strip()
            confidence = float(item["confidence"])
            if confidence < min_confidence or not _CHINESE_RE.search(text):
                continue
            x0, y0, x1, y1 = _box_bounds(item["box"], frame_w, frame_h, padding)
            width = x1 - x0
            height = y1 - y0
            if width <= 0 or height <= 0:
                continue
            area_fraction = (width * height) / frame_area
            if not _is_visual_text_candidate(y0, y1, area_fraction, frame_h):
                frame_area_fraction += area_fraction
            detections.append(
                ChineseTextDetection(
                    timestamp=t,
                    text=text,
                    confidence=confidence,
                    x=x0,
                    y=y0,
                    width=width,
                    height=height,
                    area_fraction=area_fraction,
                )
            )
        if frame_area_fraction >= dense_area_threshold:
            dense_times.append(t)

    cap.release()

    regions = _detections_to_regions(
        detections,
        duration=duration,
        sample_step=step,
        block_size=block_size,
    )
    visual_text_candidates = _detections_to_visual_text_candidates(
        detections,
        duration=duration,
        frame_height=frame_h,
        sample_step=step,
    )
    dense_segments = _dense_times_to_segments(
        dense_times,
        duration=duration,
        dense_area_threshold=dense_area_threshold,
        min_gap=max(step * 1.5, 0.5),
        min_duration=dense_min_duration,
        time_padding=dense_time_padding,
    )
    stats = {
        "ocr_provider": "paddleocr",
        "duration": duration,
        "frame_width": frame_w,
        "frame_height": frame_h,
        "sample_fps": sample_fps,
        "detection_count": len(detections),
        "region_count": len(regions),
        "visual_text_candidate_count": len(visual_text_candidates),
        "dense_segment_count": len(dense_segments),
        "max_area_fraction": max((d.area_fraction for d in detections), default=0.0),
        "total_detection_area_fraction": sum(d.area_fraction for d in detections),
    }
    analysis = ChineseTextAnalysis(
        regions=regions,
        detections=detections,
        dense_segments=dense_segments,
        visual_text_candidates=visual_text_candidates,
        stats=stats,
    )
    if cache_dir:
        write_chinese_text_analysis(analysis, cache_dir)
    return analysis


def detect_chinese_text_regions(video_path: Path, **kwargs) -> list[MosaicRegion]:
    return analyze_chinese_text_regions(video_path, **kwargs).regions


def _dense_times_to_segments(
    dense_times: list[float],
    *,
    duration: float,
    dense_area_threshold: float,
    min_gap: float,
    min_duration: float,
    time_padding: float,
) -> list[DenseChineseSegment]:
    return [
        DenseChineseSegment(
            start=max(0.0, start - time_padding),
            end=min(duration, end + time_padding),
            reason=f"Chinese text area exceeded {dense_area_threshold:.0%}",
            action="replace_clip",
        )
        for start, end in _merge_segments(dense_times, min_gap=min_gap)
        if end - start >= min_duration
    ]


def _detections_to_visual_text_candidates(
    detections: list[ChineseTextDetection],
    *,
    duration: float,
    frame_height: int,
    sample_step: float,
) -> list[VisualTextCandidate]:
    candidates: list[VisualTextCandidate] = []
    for detection in detections:
        if not _is_visual_text_candidate(
            detection.y,
            detection.y + detection.height,
            detection.area_fraction,
            frame_height,
        ):
            continue
        candidate = VisualTextCandidate(
            start=max(0.0, detection.timestamp - sample_step / 2),
            end=min(duration, detection.timestamp + sample_step / 2),
            text=detection.text,
            x=detection.x,
            y=detection.y,
            width=detection.width,
            height=detection.height,
        )
        candidates = _merge_visual_text_candidate(candidates, candidate, sample_step)
    return candidates


def _merge_visual_text_candidate(
    candidates: list[VisualTextCandidate],
    candidate: VisualTextCandidate,
    sample_step: float,
) -> list[VisualTextCandidate]:
    for index, existing in enumerate(candidates):
        if (
            candidate.text == existing.text
            and candidate.start <= existing.end + sample_step
            and _box_iou(candidate, existing) >= 0.20
        ):
            x0 = min(existing.x, candidate.x)
            y0 = min(existing.y, candidate.y)
            x1 = max(existing.x + existing.width, candidate.x + candidate.width)
            y1 = max(existing.y + existing.height, candidate.y + candidate.height)
            candidates[index] = VisualTextCandidate(
                start=min(existing.start, candidate.start),
                end=max(existing.end, candidate.end),
                text=existing.text,
                x=x0,
                y=y0,
                width=x1 - x0,
                height=y1 - y0,
            )
            return candidates
    return [*candidates, candidate]


def _is_visual_text_candidate(
    y0: int,
    y1: int,
    area_fraction: float,
    frame_height: int,
) -> bool:
    center_y = (y0 + y1) / 2
    return center_y <= frame_height * 0.68 and area_fraction >= 0.003


def _box_iou(left: VisualTextCandidate, right: VisualTextCandidate) -> float:
    x0 = max(left.x, right.x)
    y0 = max(left.y, right.y)
    x1 = min(left.x + left.width, right.x + right.width)
    y1 = min(left.y + left.height, right.y + right.height)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    if inter == 0:
        return 0.0
    left_area = left.width * left.height
    right_area = right.width * right.height
    return inter / max(left_area + right_area - inter, 1)


def write_chinese_text_analysis(analysis: ChineseTextAnalysis, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ocr_raw.json").write_text(
        json.dumps([asdict(item) for item in analysis.detections], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "ocr_regions.json").write_text(
        json.dumps([asdict(item) for item in analysis.regions], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "ocr_stats.json").write_text(
        json.dumps(
            {
                **analysis.stats,
                "dense_segments": [asdict(item) for item in analysis.dense_segments],
                "visual_text_candidates": [
                    asdict(item) for item in analysis.visual_text_candidates
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _build_paddle_ocr(*, required: bool = False):
    try:
        import paddle  # noqa: F401
        from paddleocr import PaddleOCR
    except Exception as exc:
        if required:
            raise PaddleOCRUnavailableError(PADDLEOCR_INSTALL_HINT) from exc
        return None

    try:
        return PaddleOCR(
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="PP-OCRv5_mobile_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
    except TypeError:
        try:
            return PaddleOCR(use_angle_cls=False, lang="ch")
        except Exception as exc:
            if required:
                raise PaddleOCRUnavailableError(
                    f"Failed to initialize PaddleOCR. {PADDLEOCR_INSTALL_HINT}"
                ) from exc
            return None
    except Exception as exc:
        if required:
            raise PaddleOCRUnavailableError(
                f"Failed to initialize PaddleOCR. {PADDLEOCR_INSTALL_HINT}"
            ) from exc
        return None


def _iter_ocr_items(ocr, frame) -> list[dict[str, Any]]:
    try:
        raw = ocr.predict(frame) if hasattr(ocr, "predict") else ocr.ocr(frame, cls=False)
    except Exception:
        return []
    return list(_parse_ocr_payload(raw))


def _parse_ocr_payload(raw) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if raw is None:
        return items
    if isinstance(raw, dict):
        items.extend(_parse_ocr_dict(raw))
        return items
    if not isinstance(raw, list):
        return items

    for entry in raw:
        if isinstance(entry, dict):
            items.extend(_parse_ocr_dict(entry))
        elif isinstance(entry, list):
            # PaddleOCR v2 commonly returns [[box, (text, score)], ...],
            # sometimes wrapped in one extra list.
            if len(entry) == 2 and _looks_like_box(entry[0]):
                text, score = _extract_text_score(entry[1])
                items.append({"box": entry[0], "text": text, "confidence": score})
            else:
                items.extend(_parse_ocr_payload(entry))
    return items


def _parse_ocr_dict(entry: dict[str, Any]) -> list[dict[str, Any]]:
    texts = entry.get("rec_texts") or entry.get("texts") or []
    scores = entry.get("rec_scores") or entry.get("scores") or []
    boxes = (
        entry.get("rec_polys")
        or entry.get("dt_polys")
        or entry.get("rec_boxes")
        or entry.get("boxes")
        or []
    )
    items: list[dict[str, Any]] = []
    for index, text in enumerate(texts):
        if index >= len(boxes):
            continue
        score = scores[index] if index < len(scores) else 1.0
        items.append({"box": boxes[index], "text": str(text), "confidence": float(score)})
    return items


def _extract_text_score(value) -> tuple[str, float]:
    if isinstance(value, (list, tuple)) and value:
        text = str(value[0])
        try:
            score = float(value[1]) if len(value) > 1 else 1.0
        except (TypeError, ValueError):
            score = 1.0
        return text, score
    return str(value), 1.0


def _looks_like_box(value) -> bool:
    return isinstance(value, (list, tuple)) and len(value) >= 4


def _box_bounds(box, frame_w: int, frame_h: int, padding: int) -> tuple[int, int, int, int]:
    points = np.array(box, dtype=np.float32).reshape(-1, 2)
    x0 = max(0, int(np.floor(points[:, 0].min())) - padding)
    y0 = max(0, int(np.floor(points[:, 1].min())) - padding)
    x1 = min(frame_w, int(np.ceil(points[:, 0].max())) + padding)
    y1 = min(frame_h, int(np.ceil(points[:, 1].max())) + padding)
    return x0, y0, x1, y1


def _detections_to_regions(
    detections: list[ChineseTextDetection],
    *,
    duration: float,
    sample_step: float,
    block_size: int,
) -> list[MosaicRegion]:
    raw = [
        MosaicRegion(
            start=max(0.0, detection.timestamp - sample_step / 2),
            end=min(duration, detection.timestamp + sample_step / 2),
            x=detection.x,
            y=detection.y,
            width=detection.width,
            height=detection.height,
            block_size=block_size,
        )
        for detection in detections
    ]
    if not raw:
        return []

    merged: list[MosaicRegion] = []
    for region in sorted(raw, key=lambda item: (item.start, item.y, item.x)):
        match_index = next(
            (
                index
                for index, existing in enumerate(merged)
                if region.start <= existing.end + sample_step
                and _region_iou(region, existing) >= 0.25
            ),
            None,
        )
        if match_index is None:
            merged.append(region)
            continue
        existing = merged[match_index]
        x0 = min(existing.x, region.x)
        y0 = min(existing.y, region.y)
        x1 = max(existing.x + existing.width, region.x + region.width)
        y1 = max(existing.y + existing.height, region.y + region.height)
        merged[match_index] = MosaicRegion(
            start=min(existing.start, region.start),
            end=max(existing.end, region.end),
            x=x0,
            y=y0,
            width=x1 - x0,
            height=y1 - y0,
            block_size=block_size,
        )
    return merged


def _region_iou(left: MosaicRegion, right: MosaicRegion) -> float:
    x0 = max(left.x, right.x)
    y0 = max(left.y, right.y)
    x1 = min(left.x + left.width, right.x + right.width)
    y1 = min(left.y + left.height, right.y + right.height)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    if inter == 0:
        return 0.0
    left_area = left.width * left.height
    right_area = right.width * right.height
    return inter / max(left_area + right_area - inter, 1)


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
        raise RuntimeError("opencv-contrib-python is required: pip install opencv-contrib-python")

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
        raise RuntimeError("opencv-contrib-python is required: pip install opencv-contrib-python")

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

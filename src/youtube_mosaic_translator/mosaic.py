from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import MosaicRegion


@dataclass(frozen=True)
class ClippedRegion:
    x: int
    y: int
    width: int
    height: int


def clip_region(region: MosaicRegion, frame_width: int, frame_height: int) -> ClippedRegion | None:
    left = max(region.x, 0)
    top = max(region.y, 0)
    right = min(region.x + region.width, frame_width)
    bottom = min(region.y + region.height, frame_height)

    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        return None
    return ClippedRegion(x=left, y=top, width=width, height=height)


def apply_mosaic(input_video: Path, output_video: Path, regions: list[MosaicRegion]) -> Path:
    try:
        import cv2
    except ImportError:
        raise RuntimeError("opencv-contrib-python is required: pip install opencv-contrib-python")

    capture = cv2.VideoCapture(str(input_video))
    if not capture.isOpened():
        raise RuntimeError(f"failed to open video: {input_video}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or frame_width <= 0 or frame_height <= 0:
        capture.release()
        raise RuntimeError(f"failed to read video metadata: {input_video}")

    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_width, frame_height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"failed to create video writer: {output_video}")

    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            timestamp = frame_index / fps
            for region in regions:
                if region.is_active(timestamp):
                    _apply_region_mosaic(frame, region)

            writer.write(frame)
            frame_index += 1
    finally:
        capture.release()
        writer.release()

    return output_video


def _apply_region_mosaic(frame, region: MosaicRegion) -> None:
    import cv2

    frame_height, frame_width = frame.shape[:2]
    clipped = clip_region(region, frame_width, frame_height)
    if clipped is None:
        return

    roi = frame[
        clipped.y : clipped.y + clipped.height,
        clipped.x : clipped.x + clipped.width,
    ]
    small_width = max(1, clipped.width // region.block_size)
    small_height = max(1, clipped.height // region.block_size)

    small = cv2.resize(roi, (small_width, small_height), interpolation=cv2.INTER_LINEAR)
    mosaic = cv2.resize(small, (clipped.width, clipped.height), interpolation=cv2.INTER_NEAREST)
    frame[
        clipped.y : clipped.y + clipped.height,
        clipped.x : clipped.x + clipped.width,
    ] = mosaic

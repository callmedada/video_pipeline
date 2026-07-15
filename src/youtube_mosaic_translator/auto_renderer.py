from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .auto_models import DenseChineseSegment, ScenePlan
from .commands import ensure_tool, probe_duration, run_command

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


@dataclass(frozen=True)
class VideoFormat:
    width: int
    height: int
    fps: float


def render_scene_video(
    scenes: list[ScenePlan],
    *,
    output_path: Path,
    work_dir: Path,
    aspect_ratio: str = "9:16",
) -> Path:
    ensure_tool("ffmpeg")
    work_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = _format_for_aspect_ratio(aspect_ratio)

    parts: list[Path] = []
    for scene in scenes:
        part = work_dir / f"scene_{scene.index:04}.mp4"
        if scene.asset_path:
            asset_path = Path(scene.asset_path)
            if _is_image(asset_path):
                _render_image_clip(
                    asset_path,
                    part,
                    scene.duration,
                    fmt,
                    visual_effect=scene.visual_effect,
                )
            else:
                _render_asset_clip(asset_path, part, scene.duration, fmt)
        else:
            _render_color_clip(part, scene.duration, fmt, color=_scene_color(scene.index))
        parts.append(part)

    _concat_videos(parts, output_path)
    return output_path


def replace_dense_segments(
    input_video: Path,
    output_video: Path,
    segments: list[DenseChineseSegment],
    *,
    work_dir: Path,
    replacement_assets: list[Path | None] | None = None,
) -> Path:
    ensure_tool("ffmpeg")
    if not segments:
        return input_video

    output_video.parent.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    fmt = probe_video_format(input_video)
    duration = probe_duration(input_video)
    normalized = _normalize_segments(segments, duration)

    parts: list[Path] = []
    cursor = 0.0
    part_index = 1
    for segment_index, segment in enumerate(normalized):
        if segment.start > cursor + 0.05:
            keep_path = work_dir / f"keep_{part_index:04}.mp4"
            _extract_video_segment(input_video, keep_path, cursor, segment.start - cursor, fmt)
            parts.append(keep_path)
            part_index += 1

        repl_path = work_dir / f"replace_{part_index:04}.mp4"
        replacement_asset = (
            replacement_assets[segment_index]
            if replacement_assets and segment_index < len(replacement_assets)
            else None
        )
        if replacement_asset and replacement_asset.exists():
            _render_asset_clip(replacement_asset, repl_path, segment.end - segment.start, fmt)
        else:
            _render_color_clip(repl_path, segment.end - segment.start, fmt, color="0x111827")
        parts.append(repl_path)
        part_index += 1
        cursor = segment.end

    if cursor < duration - 0.05:
        keep_path = work_dir / f"keep_{part_index:04}.mp4"
        _extract_video_segment(input_video, keep_path, cursor, duration - cursor, fmt)
        parts.append(keep_path)

    _concat_videos(parts, output_video)
    return output_video


def probe_video_format(video_path: Path) -> VideoFormat:
    try:
        import cv2
    except ImportError:
        raise RuntimeError("opencv-contrib-python is required: pip install opencv-contrib-python")

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"failed to open video: {video_path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if width <= 0 or height <= 0:
            raise RuntimeError(f"failed to read video metadata: {video_path}")
        return VideoFormat(width=width, height=height, fps=fps if fps > 0 else 30.0)
    finally:
        cap.release()


def _format_for_aspect_ratio(aspect_ratio: str) -> VideoFormat:
    if aspect_ratio == "16:9":
        return VideoFormat(width=1920, height=1080, fps=30.0)
    if aspect_ratio == "1:1":
        return VideoFormat(width=1080, height=1080, fps=30.0)
    return VideoFormat(width=1080, height=1920, fps=30.0)


def _render_asset_clip(input_path: Path, output_path: Path, duration: float, fmt: VideoFormat) -> None:
    vf = (
        f"scale={fmt.width}:{fmt.height}:force_original_aspect_ratio=increase,"
        f"crop={fmt.width}:{fmt.height},setsar=1,fps={fmt.fps:.3f},format=yuv420p"
    )
    run_command(
        [
            "ffmpeg",
            "-y",
            "-stream_loop",
            "-1",
            "-i",
            str(input_path),
            "-t",
            f"{duration:.3f}",
            "-an",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ]
    )


def _render_image_clip(
    input_path: Path,
    output_path: Path,
    duration: float,
    fmt: VideoFormat,
    *,
    visual_effect: str = "slow_zoom",
) -> None:
    frames = max(int(duration * fmt.fps), 1)
    vf = _image_motion_filter(fmt, frames=frames, visual_effect=visual_effect)
    run_command(
        [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-i",
            str(input_path),
            "-t",
            f"{duration:.3f}",
            "-an",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ]
    )


def _image_motion_filter(fmt: VideoFormat, *, frames: int, visual_effect: str) -> str:
    width = fmt.width
    height = fmt.height
    fps = fmt.fps
    effect = visual_effect.strip().lower()
    if effect == "pan":
        zoom = 1.12
        return (
            f"scale={width * 4}:{height * 4}:force_original_aspect_ratio=increase,"
            f"crop={width * 4}:{height * 4},"
            f"zoompan=z='{zoom}':x='(iw-iw/zoom)*on/{max(frames - 1, 1)}':"
            f"y='(ih-ih/zoom)/2':d={frames}:s={width}x{height}:fps={fps:.3f},format=yuv420p"
        )
    if effect in {"slow_zoom", "static", "cutaway"}:
        end_zoom = 1.18 if effect == "slow_zoom" else 1.10
        increment = (end_zoom - 1.0) / max(frames, 1)
        return (
            "scale=8000:-1,"
            f"zoompan=z='min(zoom+{increment:.6f},{end_zoom})':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={frames}:s={width}x{height}:fps={fps:.3f},format=yuv420p"
        )
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1,fps={fps:.3f},format=yuv420p"
    )


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _render_color_clip(output_path: Path, duration: float, fmt: VideoFormat, *, color: str) -> None:
    run_command(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s={fmt.width}x{fmt.height}:r={fmt.fps:.3f}",
            "-t",
            f"{max(duration, 0.5):.3f}",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ]
    )


def _extract_video_segment(
    input_path: Path,
    output_path: Path,
    start: float,
    duration: float,
    fmt: VideoFormat,
) -> None:
    vf = (
        f"scale={fmt.width}:{fmt.height}:force_original_aspect_ratio=increase,"
        f"crop={fmt.width}:{fmt.height},setsar=1,fps={fmt.fps:.3f},format=yuv420p"
    )
    run_command(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{max(start, 0.0):.3f}",
            "-t",
            f"{max(duration, 0.05):.3f}",
            "-i",
            str(input_path),
            "-an",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ]
    )


def _concat_videos(parts: list[Path], output_path: Path) -> None:
    if not parts:
        raise RuntimeError("no video parts to concatenate")
    list_path = output_path.parent / f"{output_path.stem}_concat.txt"
    list_path.write_text(
        "".join(f"file '{_escape_concat_path(path)}'\n" for path in parts),
        encoding="utf-8",
    )
    run_command(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-c",
            "copy",
            str(output_path),
        ]
    )


def _normalize_segments(segments: list[DenseChineseSegment], duration: float) -> list[DenseChineseSegment]:
    clipped = [
        DenseChineseSegment(
            start=max(0.0, min(segment.start, duration)),
            end=max(0.0, min(segment.end, duration)),
            reason=segment.reason,
            action=segment.action,
        )
        for segment in sorted(segments, key=lambda item: item.start)
        if segment.end > segment.start
    ]
    merged: list[DenseChineseSegment] = []
    for segment in clipped:
        if merged and segment.start <= merged[-1].end + 0.1:
            previous = merged[-1]
            merged[-1] = DenseChineseSegment(
                start=previous.start,
                end=max(previous.end, segment.end),
                reason=f"{previous.reason}; {segment.reason}",
                action=previous.action,
            )
        else:
            merged.append(segment)
    return merged


def _scene_color(index: int) -> str:
    palette = ["0x111827", "0x1f2937", "0x0f172a", "0x172554", "0x312e81"]
    return palette[(index - 1) % len(palette)]


def _escape_concat_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "'\\''")

from __future__ import annotations

from pathlib import Path

from .commands import ensure_tool, run_command


def mux_dubbed_video(
    *,
    video_path: Path,
    audio_path: Path,
    subtitles_path: Path,
    output_path: Path,
    subtitle_mode: str = "soft",
) -> Path:
    ensure_tool("ffmpeg")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if subtitle_mode == "soft":
        run_command(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video_path),
                "-i",
                str(audio_path),
                "-i",
                str(subtitles_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map",
                "2:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-c:s",
                "mov_text",
                "-metadata:s:s:0",
                "language=eng",
                "-shortest",
                str(output_path),
            ]
        )
    elif subtitle_mode == "burn":
        run_command(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video_path),
                "-i",
                str(audio_path),
                "-vf",
                f"subtitles={_escape_filter_path(subtitles_path)}",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                "-shortest",
                str(output_path),
            ]
        )
    else:
        raise ValueError("subtitle_mode must be either 'soft' or 'burn'")

    return output_path


def _escape_filter_path(path: Path) -> str:
    # ffmpeg subtitles filter parses ':' and '\' specially inside filter arguments.
    return str(path.resolve()).replace("\\", "\\\\").replace(":", "\\:")

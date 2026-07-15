from __future__ import annotations

from pathlib import Path

from .commands import ensure_tool, probe_duration, run_command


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

    video_duration = probe_duration(video_path)
    audio_duration = probe_duration(audio_path)
    output_duration = max(video_duration, audio_duration)
    video_pad = max(0.0, output_duration - video_duration)
    audio_pad = max(0.0, output_duration - audio_duration)

    if subtitle_mode == "soft":
        if video_pad > 0.01:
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
                    "-filter_complex",
                    f"[0:v]tpad=stop_mode=clone:stop_duration={video_pad:.3f}[v]",
                    "-map",
                    "[v]",
                    "-map",
                    "1:a:0",
                    "-map",
                    "2:0",
                    "-t",
                    f"{output_duration:.3f}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ar",
                    "48000",
                    "-c:s",
                    "mov_text",
                    "-metadata:s:s:0",
                    "language=eng",
                    str(output_path),
                ]
            )
        elif audio_pad > 0.01:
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
                    "-filter_complex",
                    f"[1:a]apad=whole_dur={output_duration:.3f}[a]",
                    "-map",
                    "0:v:0",
                    "-map",
                    "[a]",
                    "-map",
                    "2:0",
                    "-t",
                    f"{output_duration:.3f}",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ar",
                    "48000",
                    "-c:s",
                    "mov_text",
                    "-metadata:s:s:0",
                    "language=eng",
                    str(output_path),
                ]
            )
        else:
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
                    "-t",
                    f"{output_duration:.3f}",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ar",
                    "48000",
                    "-c:s",
                    "mov_text",
                    "-metadata:s:s:0",
                    "language=eng",
                    str(output_path),
                ]
            )
    elif subtitle_mode == "burn":
        if video_pad > 0.01:
            vf = (
                f"[0:v]tpad=stop_mode=clone:stop_duration={video_pad:.3f}[pv];"
                f"[pv]subtitles={_escape_filter_path(subtitles_path)}[v]"
            )
        else:
            vf = f"[0:v]subtitles={_escape_filter_path(subtitles_path)}[v]"
        audio_filters = f"[1:a]apad=whole_dur={output_duration:.3f}[a]" if audio_pad > 0.01 else None
        if audio_filters:
            run_command(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(video_path),
                    "-i",
                    str(audio_path),
                    "-filter_complex",
                    f"{vf};{audio_filters}",
                    "-map",
                    "[v]",
                    "-map",
                    "[a]",
                    "-t",
                    f"{output_duration:.3f}",
                    "-c:v",
                    "libx264",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ar",
                    "48000",
                    str(output_path),
                ]
            )
        else:
            run_command(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(video_path),
                    "-i",
                    str(audio_path),
                    "-filter_complex",
                    vf,
                    "-map",
                    "[v]",
                    "-map",
                    "1:a:0",
                    "-t",
                    f"{output_duration:.3f}",
                    "-c:v",
                    "libx264",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ar",
                    "48000",
                    str(output_path),
                ]
            )
    else:
        raise ValueError("subtitle_mode must be either 'soft' or 'burn'")

    return output_path


def _escape_filter_path(path: Path) -> str:
    # The subtitles filter parses ':' as an option separator unless the path is quoted.
    escaped = str(path.resolve()).replace("\\", "\\\\").replace("'", "\\'")
    return f"filename='{escaped}'"

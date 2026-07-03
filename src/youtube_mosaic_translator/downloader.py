from __future__ import annotations

from pathlib import Path

import yt_dlp


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm"}


def download_youtube_video(url: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    before = {path.resolve() for path in output_dir.glob("*") if path.is_file()}

    options = {
        "format": "bv*+ba/b",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "outtmpl": str(output_dir / "source.%(ext)s"),
        "quiet": False,
    }

    with yt_dlp.YoutubeDL(options) as downloader:
        downloader.download([url])

    candidates = [
        path
        for path in output_dir.glob("source.*")
        if path.resolve() not in before and path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    if not candidates:
        candidates = [path for path in output_dir.glob("source.*") if path.suffix.lower() in VIDEO_EXTENSIONS]
    if not candidates:
        raise RuntimeError(f"download completed but no video file was found in {output_dir}")

    return max(candidates, key=lambda path: path.stat().st_size)

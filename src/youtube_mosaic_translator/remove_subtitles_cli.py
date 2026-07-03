from __future__ import annotations

import argparse
from pathlib import Path

from .downloader import download_youtube_video
from .subtitle_remover import VSR_INPAINT_MODES, default_vsr_path, default_vsr_python, remove_subtitles_with_vsr


def main() -> None:
    raise SystemExit(run())


def run(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        output_dir = args.output_dir.resolve()
        work_dir = output_dir / "work"
        download_dir = work_dir / "download"
        output_dir.mkdir(parents=True, exist_ok=True)

        print("Downloading video...")
        source_video = download_youtube_video(args.url, download_dir)

        print("Removing hard subtitles with video-subtitle-remover...")
        no_subtitles_video = remove_subtitles_with_vsr(
            input_video=source_video,
            output_video=output_dir / args.output_name,
            vsr_path=args.vsr_path,
            python_executable=args.vsr_python,
            inpaint_mode=args.vsr_inpaint_mode,
            subtitle_area_coords=args.vsr_subtitle_area_coords,
        )

        print("Done.")
        print(f"Source video: {source_video}")
        print(f"No-subtitles video: {no_subtitles_video}")
    except Exception as exc:
        print(f"error: {exc}")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="youtube-remove-subtitles",
        description="Download an authorized YouTube video and remove all hard subtitles/text with VSR.",
    )
    parser.add_argument("--url", required=True, help="YouTube video URL to process.")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Output directory.")
    parser.add_argument("--output-name", default="no_subtitles.mp4", help="Output file name.")
    parser.add_argument(
        "--vsr-path",
        type=Path,
        default=default_vsr_path(),
        help="Path to the cloned video-subtitle-remover repository.",
    )
    parser.add_argument(
        "--vsr-python",
        default=default_vsr_python(),
        help="Python executable used to run video-subtitle-remover. Can also be set with VSR_PYTHON.",
    )
    parser.add_argument(
        "--vsr-inpaint-mode",
        choices=VSR_INPAINT_MODES,
        default="sttn-auto",
        help="VSR inpaint mode for subtitle removal.",
    )
    parser.add_argument(
        "--vsr-subtitle-area-coords",
        action="append",
        nargs=4,
        type=int,
        metavar=("YMIN", "YMAX", "XMIN", "XMAX"),
        help="Subtitle/text area for VSR removal. Can be repeated for multiple areas.",
    )
    return parser

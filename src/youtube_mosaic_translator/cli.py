from __future__ import annotations

import argparse
import os
import re
from datetime import date
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from openai import OpenAI

from .audio_translate import (
    correct_transcript,
    extract_audio,
    transcribe_audio,
    translate_segments,
    write_segments_json,
    write_translation_text,
)
from .config import load_mosaic_config
from .subtitle_detect import detect_subtitle_regions, detect_watermark_regions
from .downloader import download_youtube_video
from .mosaic import apply_mosaic
from .subtitle_remover import VSR_INPAINT_MODES, default_vsr_path, default_vsr_python, remove_subtitles_with_vsr
from .subtitles import write_srt
from .tts import synthesize_dubbing_audio
from .video_mux import mux_dubbed_video


def main() -> None:
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(run())


def run(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        _run_pipeline(args)
    except Exception as exc:
        print(f"error: {exc}")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="youtube-mosaic-translator",
        description=(
            "Download an authorized YouTube video, mosaic configured regions, "
            "translate Chinese audio to English dubbing, and output a dubbed video."
        ),
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", help="YouTube video URL to download and process.")
    source.add_argument("--input", type=Path, help="Local video file to process (skips download).")
    parser.add_argument(
        "--mosaic-config",
        type=Path,
        default=None,
        help="YAML file describing mosaic regions. Omit to skip mosaic step.",
    )
    parser.add_argument(
        "--remove-subtitles-only",
        action="store_true",
        help="Download the YouTube video and remove all hard subtitles/text with VSR, then stop.",
    )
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
    parser.add_argument("--source-language", default="zh", help="Source audio language code.")
    parser.add_argument("--target-language", default="en", help="Target translation language code.")
    parser.add_argument("--tts-voice", default="alloy", help="OpenAI TTS voice name.")
    parser.add_argument(
        "--subtitle-mode",
        choices=["soft", "burn"],
        default="soft",
        help="Use a selectable subtitle track or burn subtitles into the video.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Default: output/<date>_<uploader>_<bvid> (parsed from --input filename).",
    )
    parser.add_argument("--transcription-model", default="whisper-1", help="OpenAI transcription model.")
    parser.add_argument("--correction-model", default="gpt-4o", help="OpenAI model for transcript correction (default: gpt-4o for better accuracy).")
    parser.add_argument("--translation-model", default="gpt-4o-mini", help="OpenAI translation model.")
    parser.add_argument("--tts-model", default="gpt-4o-mini-tts", help="OpenAI TTS model.")
    parser.add_argument(
        "--whisper-prompt",
        default=None,
        help="Hint text passed to Whisper to improve transcription accuracy. "
             "Omit to disable (safer for multi-topic videos). "
             "Pass the video title to fix homophone errors on single-topic videos.",
    )
    return parser


def _title_from_path(video_path: Path) -> str | None:
    """Extract the title portion from a yt-dlp filename: {uploader}_{id}_{title}.ext"""
    stem = video_path.stem
    m = re.search(r"BV[0-9A-Za-z]{10}_(.+)$", stem)
    if m:
        return m.group(1).strip()
    return None


def _infer_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir.resolve()
    if args.input:
        stem = Path(args.input).stem
        m = re.search(r"(BV[0-9A-Za-z]{10})", stem)
        if m:
            bvid = m.group(1)
            uploader = stem[: m.start()].rstrip("_")
            folder = f"{date.today().isoformat()}_{uploader}_{bvid}"
            return (Path("output") / folder).resolve()
    return Path("output").resolve()


def _run_pipeline(args: argparse.Namespace) -> None:
    output_dir = _infer_output_dir(args)
    work_dir = output_dir / "work"
    download_dir = work_dir / "download"
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.input:
        source_video = args.input.resolve()
        if not source_video.exists():
            raise RuntimeError(f"Input file not found: {source_video}")
        print(f"Using local video: {source_video}")
    else:
        print("Downloading video...")
        source_video = download_youtube_video(args.url, download_dir)

    if args.remove_subtitles_only:
        print("Removing hard subtitles with video-subtitle-remover...")
        no_subtitles_video = remove_subtitles_with_vsr(
            input_video=source_video,
            output_video=output_dir / "no_subtitles.mp4",
            vsr_path=args.vsr_path,
            python_executable=args.vsr_python,
            inpaint_mode=args.vsr_inpaint_mode,
            subtitle_area_coords=args.vsr_subtitle_area_coords,
        )

        print("Done.")
        print(f"Source video: {source_video}")
        print(f"No-subtitles video: {no_subtitles_video}")
        return

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set")

    regions = load_mosaic_config(args.mosaic_config) if args.mosaic_config else []

    print("Detecting subtitle regions...")
    detected = detect_subtitle_regions(source_video)
    if detected:
        print(f"  Found {len(detected)} subtitle segment(s):")
        for r in detected:
            print(f"    y={r.y}-{r.y+r.height}  t={r.start:.1f}s-{r.end:.1f}s")
    else:
        print("  No subtitle bands detected.")
    regions = regions + detected

    print("Detecting watermark regions...")
    watermarks = detect_watermark_regions(source_video)
    if watermarks:
        print(f"  Found {len(watermarks)} watermark region(s):")
        for w in watermarks:
            print(f"    x={w.x}-{w.x+w.width}  y={w.y}-{w.y+w.height}")
    else:
        print("  No watermarks detected.")
    regions = regions + watermarks

    client = OpenAI()

    whisper_prompt = args.whisper_prompt

    print("Extracting source audio...")
    source_audio = extract_audio(source_video, work_dir / "source_audio.m4a")

    print("Transcribing source audio...")
    transcript_segments = transcribe_audio(
        client,
        source_audio,
        source_language=args.source_language,
        model=args.transcription_model,
        prompt=whisper_prompt,
    )

    print("Correcting transcript...")
    transcript_segments = correct_transcript(client, transcript_segments, model=args.correction_model)
    transcript_json = write_segments_json(transcript_segments, output_dir / "transcript_source.json")

    print("Translating transcript...")
    translated_segments = translate_segments(
        client,
        transcript_segments,
        target_language=args.target_language,
        model=args.translation_model,
    )
    translation_json = write_segments_json(translated_segments, output_dir / "translation_segments.json")
    translation_text = write_translation_text(translated_segments, output_dir / "translation.txt")

    print("Generating subtitles...")
    subtitles_path = write_srt(translated_segments, output_dir / "subtitles_en.srt")

    print("Generating English dubbing audio...")
    dubbed_audio = synthesize_dubbing_audio(
        client,
        translated_segments,
        voice=args.tts_voice,
        segment_dir=work_dir / "tts_segments",
        output_path=output_dir / "english_dub.mp3",
        model=args.tts_model,
    )

    if regions:
        print("Applying mosaic regions...")
        video_for_mux = apply_mosaic(source_video, output_dir / "mosaic_video.mp4", regions)
    else:
        video_for_mux = source_video

    print("Combining video, dubbing audio, and subtitles...")
    final_video = mux_dubbed_video(
        video_path=video_for_mux,
        audio_path=dubbed_audio,
        subtitles_path=subtitles_path,
        output_path=output_dir / "final_en_dub.mp4",
        subtitle_mode=args.subtitle_mode,
    )

    print("Done.")
    print(f"Source video: {source_video}")
    print(f"Source audio: {source_audio}")
    print(f"Transcript JSON: {transcript_json}")
    print(f"Translation JSON: {translation_json}")
    print(f"Translation text: {translation_text}")
    print(f"Subtitles: {subtitles_path}")
    print(f"English dubbing audio: {dubbed_audio}")
    if regions:
        print(f"Mosaic video: {video_for_mux}")
    print(f"Final video: {final_video}")

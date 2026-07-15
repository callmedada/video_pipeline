#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from youtube_mosaic_translator.audio_translate import (
    correct_transcript,
    extract_audio,
    transcribe_audio,
    translate_segments,
    write_segments_json,
    write_translation_text,
)
from youtube_mosaic_translator.auto_renderer import replace_dense_segments
from youtube_mosaic_translator.auto_models import dataclass_to_dict
from youtube_mosaic_translator.commands import probe_duration
from youtube_mosaic_translator.downloader import download_youtube_video
from youtube_mosaic_translator.llm import client_for_provider
from youtube_mosaic_translator.models import TranscriptSegment
from youtube_mosaic_translator.mosaic import apply_mosaic
from youtube_mosaic_translator.subtitle_detect import (
    analyze_chinese_text_regions,
    detect_subtitle_regions,
    detect_watermark_regions,
)
from youtube_mosaic_translator.subtitles import write_srt
from youtube_mosaic_translator.tts import synthesize_dubbing_audio
from youtube_mosaic_translator.video_mux import mux_dubbed_video


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        final_video = run_pipeline(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print("Done.")
    print(f"Final video: {final_video}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="End-to-end resumable YouTube/Chinese-to-English video pipeline."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", help="YouTube URL to download.")
    source.add_argument("--input", type=Path, help="Local source video.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-language", default="zh")
    parser.add_argument("--target-language", default="en")
    parser.add_argument("--chat-model", default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    parser.add_argument("--transcription-model", default="whisper-1")
    parser.add_argument("--tts-model", default="gpt-4o-mini-tts")
    parser.add_argument("--tts-voice", default="alloy")
    parser.add_argument("--subtitle-mode", choices=["soft", "burn"], default="soft")
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--ocr-sample-fps", type=float, default=1.0)
    parser.add_argument("--skip-chinese-cleanup", action="store_true")
    parser.add_argument("--replace-dense-chinese", action="store_true")
    parser.add_argument("--force", action="store_true", help="Regenerate cached downstream artifacts.")
    return parser


def run_pipeline(args: argparse.Namespace) -> Path:
    output_dir = args.output_dir.resolve()
    work_dir = output_dir / "work"
    download_dir = work_dir / "download"
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    source_video = resolve_source_video(args, download_dir)
    client = client_for_provider("openai")

    print(f"Source video: {source_video}")
    video_for_mux = build_clean_video_track(source_video, output_dir, work_dir, args)

    source_audio = work_dir / "source_audio.m4a"
    if args.force or not source_audio.exists():
        print("Extracting source audio...")
        extract_audio(source_video, source_audio)
    else:
        print(f"Reusing source audio: {source_audio}")

    transcript_path = output_dir / "transcript_source.json"
    if args.force or not transcript_path.exists():
        print("Transcribing source audio...")
        transcript_segments = transcribe_audio(
            client,
            source_audio,
            source_language=args.source_language,
            model=args.transcription_model,
        )
        print("Correcting transcript in batches...")
        transcript_segments = correct_transcript(
            client,
            transcript_segments,
            model=args.chat_model,
            batch_size=args.batch_size,
        )
        write_segments_json(transcript_segments, transcript_path)
    else:
        print(f"Reusing transcript: {transcript_path}")
        transcript_segments = load_segments(transcript_path)

    translation_path = output_dir / "translation_segments.json"
    if args.force or not translation_path.exists():
        print("Translating transcript in batches...")
        translated_segments = translate_segments(
            client,
            transcript_segments,
            target_language=args.target_language,
            model=args.chat_model,
            batch_size=args.batch_size,
        )
        write_segments_json(translated_segments, translation_path)
        write_translation_text(translated_segments, output_dir / "translation.txt")
    else:
        print(f"Reusing translation: {translation_path}")
        translated_segments = load_segments(translation_path)

    subtitles_path = output_dir / "subtitles_en.srt"
    if args.force or not subtitles_path.exists():
        print("Generating subtitles...")
        write_srt(translated_segments, subtitles_path)
    else:
        print(f"Reusing subtitles: {subtitles_path}")

    dubbed_audio = output_dir / "english_dub.wav"
    if args.force or not dubbed_audio.exists():
        print("Generating English dubbing audio...")
        synthesize_dubbing_audio(
            client,
            translated_segments,
            voice=args.tts_voice,
            segment_dir=work_dir / "tts_segments",
            output_path=dubbed_audio,
            model=args.tts_model,
            timeline_duration=probe_duration(video_for_mux),
        )
    else:
        print(f"Reusing dubbed audio: {dubbed_audio}")

    final_video = output_dir / "final_en_dub.mp4"
    if args.force or not final_video.exists():
        print("Combining video, dubbing audio, and subtitles...")
        mux_dubbed_video(
            video_path=video_for_mux,
            audio_path=dubbed_audio,
            subtitles_path=subtitles_path,
            output_path=final_video,
            subtitle_mode=args.subtitle_mode,
        )
    else:
        print(f"Reusing final video: {final_video}")
    return final_video


def resolve_source_video(args: argparse.Namespace, download_dir: Path) -> Path:
    if args.input:
        source_video = args.input.resolve()
        if not source_video.exists():
            raise RuntimeError(f"Input file not found: {source_video}")
        return source_video

    cached = download_dir / "source.mp4"
    if cached.exists() and not args.force:
        print(f"Reusing downloaded source: {cached}")
        return cached

    print("Downloading video...")
    return download_youtube_video(args.url, download_dir)


def build_clean_video_track(source_video: Path, output_dir: Path, work_dir: Path, args: argparse.Namespace) -> Path:
    if args.skip_chinese_cleanup:
        return source_video

    mosaic_video = output_dir / "mosaic_video.mp4"
    replaced_video = output_dir / "replaced_dense_chinese.mp4"
    if replaced_video.exists() and not args.force:
        print(f"Reusing cleaned video: {replaced_video}")
        return replaced_video
    if mosaic_video.exists() and not args.force and not args.replace_dense_chinese:
        print(f"Reusing mosaic video: {mosaic_video}")
        return mosaic_video

    regions = []
    print("Detecting subtitle regions...")
    subtitle_regions = detect_subtitle_regions(source_video)
    regions.extend(subtitle_regions)
    print("Detecting watermark regions...")
    watermark_regions = detect_watermark_regions(source_video)
    regions.extend(watermark_regions)
    print("Detecting Chinese text regions with OCR...")
    chinese_analysis = analyze_chinese_text_regions(
        source_video,
        sample_fps=args.ocr_sample_fps,
        cache_dir=work_dir / "ocr",
        require_ocr=True,
        fallback_to_heuristics=False,
    )
    ocr_regions = chinese_analysis.regions
    regions.extend(ocr_regions)

    video_for_mux = source_video
    if regions:
        print(f"Applying mosaic regions: {len(regions)}")
        video_for_mux = apply_mosaic(source_video, mosaic_video, regions)
    else:
        print("No mosaic regions detected.")

    if args.replace_dense_chinese and chinese_analysis.dense_segments:
        print(f"Replacing dense Chinese spans: {len(chinese_analysis.dense_segments)}")
        video_for_mux = replace_dense_segments(
            video_for_mux,
            replaced_video,
            chinese_analysis.dense_segments,
            work_dir=work_dir / "replace_segments",
        )
    write_cleanup_report(
        output_dir / "chinese_cleanup_report.json",
        source_video=source_video,
        video_track=video_for_mux,
        subtitle_regions=subtitle_regions,
        watermark_regions=watermark_regions,
        ocr_regions=ocr_regions,
        chinese_analysis=chinese_analysis,
        all_mosaic_regions=regions,
    )
    return video_for_mux


def load_segments(path: Path) -> list[TranscriptSegment]:
    return [
        TranscriptSegment(**item)
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]


def write_cleanup_report(
    path: Path,
    *,
    source_video: Path,
    video_track: Path,
    subtitle_regions: list,
    watermark_regions: list,
    ocr_regions: list,
    chinese_analysis,
    all_mosaic_regions: list,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "input_video": str(source_video),
        "video_track": str(video_track),
        "stats": {
            **chinese_analysis.stats,
            "subtitle_region_count": len(subtitle_regions),
            "watermark_region_count": len(watermark_regions),
            "ocr_region_count": len(ocr_regions),
            "mosaic_region_count": len(all_mosaic_regions),
        },
        "regions": {
            "subtitle": subtitle_regions,
            "watermark": watermark_regions,
            "ocr": ocr_regions,
        },
        "dense_segments": chinese_analysis.dense_segments,
        "visual_text_candidates": chinese_analysis.visual_text_candidates,
    }
    path.write_text(json.dumps(dataclass_to_dict(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    raise SystemExit(main())

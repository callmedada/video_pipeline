from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from .auto_planner import DEFAULT_TTS_INSTRUCTIONS, DEFAULT_TTS_SPEED
from .env_utils import load_project_dotenv
from .auto_pipeline import (
    generate_video_from_question,
    load_questions_manifest,
    translate_existing_video,
)


def main() -> None:
    import sys

    load_project_dotenv()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(run())


def run(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "generate":
            final_video = generate_video_from_question(
                question=args.question,
                output_dir=_resolve_output_dir(args.output_dir, args.question),
                duration=args.duration,
                style=args.style,
                target_language=args.target_language,
                aspect_ratio=args.aspect_ratio,
                asset_dir=args.asset_dir,
                use_pexels=not args.no_pexels,
                use_images=not args.no_images,
                landscape_16x9=args.landscape_16x9,
                title_compose=not args.no_title_compose,
                tts_voice=args.tts_voice,
                tts_model=args.tts_model,
                tts_speed=args.tts_speed,
                tts_instructions=args.tts_instructions,
                subtitle_mode=args.subtitle_mode,
            )
            print(f"Final video: {final_video}")
        elif args.command == "translate-existing":
            final_video = translate_existing_video(
                input_video=args.input,
                output_dir=_resolve_output_dir(args.output_dir, args.input.stem),
                target_language=args.target_language,
                source_language=args.source_language,
                cleanup_chinese=not args.no_cleanup_chinese,
                replace_dense_chinese=not args.no_replace_dense_chinese,
                asset_dir=args.asset_dir,
                use_pexels=not args.no_pexels,
                ocr_sample_fps=args.ocr_sample_fps,
                tts_voice=args.tts_voice,
                transcription_model=args.transcription_model,
                correction_model=args.correction_model,
                translation_model=args.translation_model,
                tts_model=args.tts_model,
                tts_speed=args.tts_speed,
                subtitle_mode=args.subtitle_mode,
            )
            print(f"Final video: {final_video}")
        elif args.command == "batch":
            _run_batch(args)
        else:
            parser.print_help()
            return 1
    except Exception as exc:
        print(f"error: {exc}")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video-auto-maker",
        description="Generate videos from questions or translate existing Chinese videos automatically.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    generate = subcommands.add_parser("generate", help="Generate a new video from a question or topic.")
    generate.add_argument("--question", required=True, help="Question or topic to turn into a video.")
    generate.add_argument("--duration", type=float, default=60.0, help="Target video duration in seconds.")
    generate.add_argument("--style", default="short_explainer", help="Script style passed to the planner.")
    generate.add_argument("--target-language", default="en", help="Generated narration language.")
    generate.add_argument("--aspect-ratio", choices=["9:16", "16:9", "1:1"], default="9:16")
    generate.add_argument("--asset-dir", type=Path, default=None, help="Local video asset directory.")
    generate.add_argument("--no-pexels", action="store_true", help="Disable Pexels fallback downloads.")
    generate.add_argument("--no-images", action="store_true", help="Disable Pexels still images; video only.")
    generate.add_argument(
        "--landscape-16x9",
        action="store_true",
        help="Also export a 16:9 version with top title and bottom burned subtitles.",
    )
    generate.add_argument(
        "--no-title-compose",
        action="store_true",
        help="Skip 9:16 title/subtitle compose; write a plain muxed final.mp4 instead.",
    )
    _add_common_output_args(generate)

    translate = subcommands.add_parser(
        "translate-existing",
        help="Turn an existing Chinese video into a cleaned English-dubbed video.",
    )
    translate.add_argument("--input", type=Path, required=True, help="Existing source video.")
    translate.add_argument("--source-language", default="zh", help="Source audio language.")
    translate.add_argument("--target-language", default="en", help="Target dubbing language.")
    translate.add_argument("--no-cleanup-chinese", action="store_true", help="Skip Chinese text cleanup.")
    translate.add_argument(
        "--no-replace-dense-chinese",
        action="store_true",
        help="Mosaic dense Chinese text instead of replacing dense text segments.",
    )
    translate.add_argument("--ocr-sample-fps", type=float, default=1.0)
    translate.add_argument("--asset-dir", type=Path, default=None, help="Local replacement video asset directory.")
    translate.add_argument("--no-pexels", action="store_true", help="Disable Pexels fallback for replacement clips.")
    translate.add_argument("--transcription-model", default="whisper-1")
    translate.add_argument("--correction-model", default="gpt-4o-mini")
    translate.add_argument("--translation-model", default="gpt-4o-mini")
    _add_common_output_args(translate)

    batch = subcommands.add_parser("batch", help="Run a JSONL manifest of generate/translate jobs.")
    batch.add_argument("--manifest", type=Path, required=True, help="JSONL manifest path.")
    batch.add_argument("--output-dir", type=Path, default=None, help="Batch output root.")
    batch.add_argument("--duration", type=float, default=60.0)
    batch.add_argument("--style", default="short_explainer")
    batch.add_argument("--target-language", default="en")
    batch.add_argument("--aspect-ratio", choices=["9:16", "16:9", "1:1"], default="9:16")
    batch.add_argument("--asset-dir", type=Path, default=None)
    batch.add_argument("--no-pexels", action="store_true")
    batch.add_argument("--tts-voice", default="alloy")
    batch.add_argument("--tts-model", default="gpt-4o-mini-tts")
    batch.add_argument("--subtitle-mode", choices=["soft", "burn"], default="soft")
    return parser


def _add_common_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory.")
    parser.add_argument("--tts-voice", default="coral", help="OpenAI TTS voice.")
    parser.add_argument("--tts-model", default="gpt-4o-mini-tts", help="OpenAI TTS model.")
    parser.add_argument("--tts-speed", type=float, default=DEFAULT_TTS_SPEED, help="TTS tempo multiplier; >1 is faster.")
    parser.add_argument(
        "--tts-instructions",
        default=DEFAULT_TTS_INSTRUCTIONS,
        help="Delivery style instructions for OpenAI TTS.",
    )
    parser.add_argument("--subtitle-mode", choices=["soft", "burn"], default="soft")


def _run_batch(args: argparse.Namespace) -> None:
    output_root = (
        args.output_dir.resolve()
        if args.output_dir
        else Path("output") / f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    report: list[dict] = []

    for index, item in enumerate(load_questions_manifest(args.manifest), start=1):
        label = item.get("question") or item.get("input") or f"job_{index}"
        job_dir = output_root / f"{index:03}_{_slugify(str(label))}"
        try:
            if item.get("input"):
                final_video = translate_existing_video(
                    input_video=Path(str(item["input"])),
                    output_dir=job_dir,
                    target_language=str(item.get("target_language") or args.target_language),
                    source_language=str(item.get("source_language") or "zh"),
                    cleanup_chinese=bool(item.get("cleanup_chinese", True)),
                    replace_dense_chinese=bool(item.get("replace_dense_chinese", True)),
                    asset_dir=args.asset_dir,
                    use_pexels=not args.no_pexels,
                    tts_voice=str(item.get("tts_voice") or args.tts_voice),
                    tts_model=str(item.get("tts_model") or args.tts_model),
                    tts_speed=float(item.get("tts_speed") or args.tts_speed),
                    subtitle_mode=str(item.get("subtitle_mode") or args.subtitle_mode),
                )
                mode = "translate-existing"
            else:
                final_video = generate_video_from_question(
                    question=str(item["question"]),
                    output_dir=job_dir,
                    duration=float(item.get("duration") or args.duration),
                    style=str(item.get("style") or args.style),
                    target_language=str(item.get("target_language") or args.target_language),
                    aspect_ratio=str(item.get("aspect_ratio") or args.aspect_ratio),
                    asset_dir=args.asset_dir,
                    use_pexels=not args.no_pexels,
                    tts_voice=str(item.get("tts_voice") or args.tts_voice),
                    tts_model=str(item.get("tts_model") or args.tts_model),
                    tts_speed=float(item.get("tts_speed") or args.tts_speed),
                    subtitle_mode=str(item.get("subtitle_mode") or args.subtitle_mode),
                )
                mode = "generate"
            report.append({"index": index, "mode": mode, "status": "ok", "final_video": str(final_video)})
            print(f"[{index}] ok: {final_video}")
        except Exception as exc:
            report.append({"index": index, "status": "error", "error": str(exc)})
            print(f"[{index}] error: {exc}")

    (output_root / "batch_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Batch report: {output_root / 'batch_report.json'}")


def _resolve_output_dir(value: Path | None, label: str) -> Path:
    if value:
        return value.resolve()
    return (Path("output") / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{_slugify(label)}").resolve()


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return (slug or "video")[:60]

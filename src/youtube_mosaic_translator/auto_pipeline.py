from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .assets import resolve_scene_assets, write_asset_manifest
from .audio_translate import (
    correct_transcript,
    extract_audio,
    transcribe_audio,
    translate_segments,
    write_segments_json,
    write_translation_text,
)
from .commands import probe_duration
from .auto_models import CleanupDecision, DenseChineseSegment, ScenePlan, dataclass_to_dict
from .auto_planner import (
    DEFAULT_TTS_INSTRUCTIONS,
    DEFAULT_TTS_SPEED,
    align_scenes_from_sentences,
    dedupe_cross_scene_sentences,
    dedupe_repeated_narration_scenes,
    densify_scenes_for_voiceover,
    generate_script_from_question,
    pack_scenes_for_voiceover,
    plan_scenes,
    prefer_video_assets,
    refine_scene_asset_queries,
    split_long_scenes_for_visuals,
    split_scenes_to_sentences,
    write_scenes,
    write_script,
)
from .auto_renderer import render_scene_video, replace_dense_segments
from .landscape_compose import compose_landscape_16x9, compose_short_video
from .llm import client_for_provider
from .models import TranscriptSegment
from .mosaic import apply_mosaic
from .subtitle_detect import (
    analyze_chinese_text_regions,
    detect_subtitle_regions,
    detect_watermark_regions,
)
from .subtitles import write_srt
from .tts import synthesize_dubbing_audio, synthesize_sentence_aligned_dubbing
from .video_mux import mux_dubbed_video
from .visual_text import overlay_visual_text_replacements, translate_visual_text_candidates


def generate_video_from_question(
    *,
    question: str,
    output_dir: Path,
    duration: float = 60.0,
    style: str = "short_explainer",
    target_language: str = "en",
    aspect_ratio: str = "9:16",
    asset_dir: Path | None = None,
    use_pexels: bool = True,
    tts_voice: str = "coral",
    tts_model: str = "gpt-4o-mini-tts",
    tts_speed: float = DEFAULT_TTS_SPEED,
    tts_instructions: str = DEFAULT_TTS_INSTRUCTIONS,
    use_images: bool = True,
    title_compose: bool = True,
    landscape_16x9: bool = False,
    subtitle_mode: str = "soft",
) -> Path:
    output_dir = output_dir.resolve()
    work_dir = output_dir / "work"
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    script = generate_script_from_question(
        question,
        duration=duration,
        language=target_language,
        style=style,
        speech_speed=tts_speed,
    )
    script_path = write_script(script, output_dir / "script.md")

    scenes = plan_scenes(script, aspect_ratio=aspect_ratio, speech_speed=tts_speed)
    scenes = densify_scenes_for_voiceover(scenes, speed=tts_speed)
    scenes = pack_scenes_for_voiceover(scenes, speed=tts_speed, target_duration=duration)
    scenes = refine_scene_asset_queries(scenes)
    scenes = prefer_video_assets(scenes)
    scenes = dedupe_cross_scene_sentences(scenes)

    client = client_for_provider("openai")
    dubbed_audio, sentence_segments = synthesize_sentence_aligned_dubbing(
        client,
        scenes,
        voice=tts_voice,
        segment_dir=work_dir / "tts_segments",
        output_path=output_dir / "english_dub.wav",
        model=tts_model,
        speed=tts_speed,
        instructions=tts_instructions,
    )
    audio_duration = probe_duration(dubbed_audio)
    scenes = align_scenes_from_sentences(scenes, sentence_segments)
    scenes = dedupe_repeated_narration_scenes(scenes)
    scenes = split_scenes_to_sentences(scenes, sentence_segments)
    scenes = split_long_scenes_for_visuals(scenes, max_scene_duration=12.0)
    scenes, asset_manifest = resolve_scene_assets(
        scenes,
        asset_dir=asset_dir,
        cache_dir=work_dir / "assets",
        use_pexels=use_pexels,
        use_images=use_images,
    )
    scenes_path = write_scenes(scenes, output_dir / "scenes.json")
    render_plan_path = write_scenes(scenes, output_dir / "render_plan.json")
    asset_manifest_path = write_asset_manifest(asset_manifest, output_dir / "asset_manifest.json")

    video_track = render_scene_video(
        scenes,
        output_path=work_dir / "generated_video.mp4",
        work_dir=work_dir / "scene_video",
        aspect_ratio=aspect_ratio,
    )

    subtitles_path = write_srt(sentence_segments, output_dir / "subtitles_en.srt")

    muxed_video = mux_dubbed_video(
        video_path=video_track,
        audio_path=dubbed_audio,
        subtitles_path=subtitles_path,
        output_path=work_dir / "muxed.mp4",
        subtitle_mode="soft",
    )
    final_video = muxed_video
    if title_compose and aspect_ratio == "9:16":
        final_video = compose_short_video(
            input_video=muxed_video,
            output_video=output_dir / "final.mp4",
            title=script.title,
            subtitles_path=subtitles_path,
        )
    else:
        final_video = mux_dubbed_video(
            video_path=video_track,
            audio_path=dubbed_audio,
            subtitles_path=subtitles_path,
            output_path=output_dir / "final.mp4",
            subtitle_mode=subtitle_mode,
        )
    if landscape_16x9:
        compose_landscape_16x9(
            input_video=muxed_video,
            output_video=output_dir / "final_16x9.mp4",
            title=script.title,
            subtitles_path=subtitles_path,
        )
    _write_json(
        output_dir / "run_report.json",
        {
            "mode": "generate",
            "question": question,
            "created_at": datetime.now().isoformat(),
            "script": str(script_path),
            "scenes": str(scenes_path),
            "render_plan": str(render_plan_path),
            "asset_manifest": str(asset_manifest_path),
            "subtitles": str(subtitles_path),
            "audio": str(dubbed_audio),
            "audio_duration": audio_duration,
            "muxed_video": str(muxed_video),
            "final_video": str(final_video),
        },
    )
    return final_video


def translate_existing_video(
    *,
    input_video: Path,
    output_dir: Path,
    target_language: str = "en",
    source_language: str = "zh",
    cleanup_chinese: bool = True,
    replace_dense_chinese: bool = True,
    asset_dir: Path | None = None,
    use_pexels: bool = True,
    ocr_sample_fps: float = 1.0,
    tts_voice: str = "alloy",
    transcription_model: str = "whisper-1",
    correction_model: str = "gpt-4o-mini",
    translation_model: str = "gpt-4o-mini",
    tts_model: str = "gpt-4o-mini-tts",
    tts_speed: float = 1.0,
    subtitle_mode: str = "soft",
) -> Path:
    input_video = input_video.resolve()
    if not input_video.exists():
        raise RuntimeError(f"Input file not found: {input_video}")

    output_dir = output_dir.resolve()
    work_dir = output_dir / "work"
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    cleanup_report_path = output_dir / "chinese_cleanup_report.json"
    video_for_mux = input_video
    cleanup_decisions: list[CleanupDecision] = []
    visual_text_replacements = []
    client = client_for_provider("openai")

    if cleanup_chinese:
        subtitle_regions = detect_subtitle_regions(input_video)
        watermark_regions = detect_watermark_regions(input_video)
        analysis = analyze_chinese_text_regions(
            input_video,
            sample_fps=ocr_sample_fps,
            cache_dir=work_dir / "ocr",
            require_ocr=True,
            fallback_to_heuristics=False,
        )
        mosaic_regions = [*subtitle_regions, *watermark_regions, *analysis.regions]
        if mosaic_regions:
            video_for_mux = apply_mosaic(input_video, work_dir / "mosaic_video.mp4", mosaic_regions)
            cleanup_decisions.extend(
                CleanupDecision(
                    action="mosaic",
                    start=region.start,
                    end=region.end,
                    reason=reason,
                )
                for reason, regions in (
                    ("detected subtitle region", subtitle_regions),
                    ("detected watermark region", watermark_regions),
                    ("Chinese OCR region", analysis.regions),
                )
                for region in regions
            )

        if analysis.visual_text_candidates:
            visual_text_replacements = translate_visual_text_candidates(
                client,
                analysis.visual_text_candidates,
                target_language=target_language,
                model=translation_model,
            )

        dense_segments = analysis.dense_segments if replace_dense_chinese else []
        if dense_segments:
            replacement_scenes = [
                ScenePlan(
                    index=index,
                    narration="",
                    visual_keyword="neutral documentary b-roll",
                    asset_query="neutral documentary b roll no text",
                    duration=segment.end - segment.start,
                )
                for index, segment in enumerate(dense_segments, start=1)
            ]
            replacement_scenes, replacement_manifest = resolve_scene_assets(
                replacement_scenes,
                asset_dir=asset_dir,
                cache_dir=work_dir / "replacement_assets",
                use_pexels=use_pexels,
            )
            write_asset_manifest(
                replacement_manifest,
                output_dir / "dense_replacement_asset_manifest.json",
            )
            replacement_assets = [
                Path(scene.asset_path) if scene.asset_path else None
                for scene in replacement_scenes
            ]
            video_for_mux = replace_dense_segments(
                video_for_mux,
                work_dir / "replaced_dense_chinese.mp4",
                dense_segments,
                work_dir=work_dir / "replace_segments",
                replacement_assets=replacement_assets,
            )
            cleanup_decisions.extend(
                CleanupDecision(
                    action=segment.action,
                    start=segment.start,
                    end=segment.end,
                    reason=segment.reason,
                )
                for segment in dense_segments
            )

        if visual_text_replacements:
            video_for_mux = overlay_visual_text_replacements(
                video_for_mux,
                work_dir / "visual_text_translated.mp4",
                visual_text_replacements,
            )

        _write_json(
            cleanup_report_path,
            {
                "input_video": str(input_video),
                "video_track": str(video_for_mux),
                "stats": {
                    **analysis.stats,
                    "subtitle_region_count": len(subtitle_regions),
                    "watermark_region_count": len(watermark_regions),
                    "ocr_region_count": len(analysis.regions),
                    "mosaic_region_count": len(mosaic_regions),
                },
                "decisions": dataclass_to_dict(cleanup_decisions),
                "visual_text_replacements": dataclass_to_dict(visual_text_replacements),
            },
        )

    source_audio = extract_audio(input_video, work_dir / "source_audio.m4a")
    transcript_segments = transcribe_audio(
        client,
        source_audio,
        source_language=source_language,
        model=transcription_model,
    )
    transcript_segments = correct_transcript(client, transcript_segments, model=correction_model)
    transcript_json = write_segments_json(transcript_segments, output_dir / "transcript_source.json")

    translated_segments = translate_segments(
        client,
        transcript_segments,
        target_language=target_language,
        model=translation_model,
    )
    translation_json = write_segments_json(translated_segments, output_dir / "translation_segments.json")
    translation_text = write_translation_text(translated_segments, output_dir / "translation.txt")
    subtitles_path = write_srt(translated_segments, output_dir / "subtitles_en.srt")
    dubbed_audio = synthesize_dubbing_audio(
        client,
        translated_segments,
        voice=tts_voice,
        segment_dir=work_dir / "tts_segments",
        output_path=output_dir / "english_dub.wav",
        model=tts_model,
        speed=tts_speed,
        max_speedup=tts_speed,
        timeline_duration=probe_duration(video_for_mux),
    )
    final_video = mux_dubbed_video(
        video_path=video_for_mux,
        audio_path=dubbed_audio,
        subtitles_path=subtitles_path,
        output_path=output_dir / "final.mp4",
        subtitle_mode=subtitle_mode,
    )
    _write_json(
        output_dir / "run_report.json",
        {
            "mode": "translate-existing",
            "created_at": datetime.now().isoformat(),
            "input_video": str(input_video),
            "video_track": str(video_for_mux),
            "source_audio": str(source_audio),
            "transcript_json": str(transcript_json),
            "translation_json": str(translation_json),
            "translation_text": str(translation_text),
            "subtitles": str(subtitles_path),
            "audio": str(dubbed_audio),
            "cleanup_report": str(cleanup_report_path) if cleanup_chinese else None,
            "final_video": str(final_video),
        },
    )
    return final_video


def load_questions_manifest(path: Path) -> list[dict]:
    items: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        payload = json.loads(stripped)
        if isinstance(payload, str):
            payload = {"question": payload}
        if not isinstance(payload, dict):
            raise RuntimeError("manifest lines must be JSON objects or strings")
        items.append(payload)
    return items


def _segments_from_scenes(scenes: list[ScenePlan]) -> list[TranscriptSegment]:
    segments: list[TranscriptSegment] = []
    cursor = 0.0
    for scene in scenes:
        end = cursor + max(scene.duration, 0.5)
        segments.append(
            TranscriptSegment(
                start=cursor,
                end=end,
                text=scene.narration,
                translated_text=scene.narration,
            )
        )
        cursor = end
    return segments


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dataclass_to_dict(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return path

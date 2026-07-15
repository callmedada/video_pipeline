import builtins
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from youtube_mosaic_translator import auto_pipeline, tts
from youtube_mosaic_translator.assets import (
    _resolved_asset_type,
    extract_match_terms,
    score_metadata,
    _simplify_stock_query,
)
from youtube_mosaic_translator.auto_models import ScenePlan
from youtube_mosaic_translator.auto_renderer import VideoFormat, _image_motion_filter, _is_image
from youtube_mosaic_translator.auto_pipeline import load_questions_manifest
from youtube_mosaic_translator.auto_planner import (
    align_scenes_to_audio,
    estimate_speech_duration,
    pack_scenes_for_voiceover,
    prefer_video_assets,
)
from youtube_mosaic_translator.config import MosaicRegion
from youtube_mosaic_translator.llm import parse_json_response
from youtube_mosaic_translator.models import TranscriptSegment
from youtube_mosaic_translator.subtitle_detect import (
    ChineseTextAnalysis,
    PaddleOCRUnavailableError,
    _build_paddle_ocr,
    _dense_times_to_segments,
    _is_visual_text_candidate,
    _parse_ocr_payload,
)
from youtube_mosaic_translator.tts import (
    _build_dubbing_chunks,
    _clamp_tempo,
    _target_duration_for_segment,
)
from youtube_mosaic_translator.visual_text import _parse_json_array


def test_align_scenes_to_audio_splits_long_scenes_when_audio_exceeds_target() -> None:
    scenes = [
        ScenePlan(
            index=1,
            narration="line one",
            visual_keyword="mars",
            asset_query="mars planet",
            duration=30.0,
        ),
        ScenePlan(
            index=2,
            narration="line two",
            visual_keyword="space",
            asset_query="space suit",
            duration=30.0,
        ),
    ]
    aligned = align_scenes_to_audio(scenes, audio_duration=72.0, target_duration=60.0)
    assert len(aligned) > len(scenes)
    assert abs(sum(scene.duration for scene in aligned) - 72.0) < 0.1


def test_prefer_video_assets_limits_still_images() -> None:
    scenes = [
        ScenePlan(index=i, narration=f"line {i}", visual_keyword=f"kw {i}", asset_query=f"q {i}", asset_type="image")
        for i in range(1, 11)
    ]
    balanced = prefer_video_assets(scenes)
    image_count = sum(1 for scene in balanced if scene.asset_type == "image")
    assert image_count == 2
    assert sum(1 for scene in balanced if scene.asset_type == "video") == 8


def test_resolved_asset_type_defaults_to_video() -> None:
    scene = ScenePlan(index=1, narration="n", visual_keyword="k", asset_query="q", asset_type="auto")
    assert _resolved_asset_type(scene, use_images=True) == "video"


def test_simplify_stock_query_limits_to_concrete_keywords() -> None:
    simplified = _simplify_stock_query("ebullism formation on skin, bubbles under skin")
    assert "ebullism" in simplified
    assert "skin" in simplified
    assert len(simplified.split()) <= 5


def test_score_metadata_prefers_relevant_pexels_result() -> None:
    scene = ScenePlan(
        index=1,
        narration="Imagine stepping off a spaceship above Mars with no suit.",
        visual_keyword="astronaut falling towards Mars",
        asset_query="astronaut space mars",
        subtitle_keywords=["spaceship", "mars"],
    )
    terms = extract_match_terms(scene)
    relevant = score_metadata("astronaut floating in space above mars planet", terms)
    irrelevant = score_metadata("woman drinking coffee in cafe", terms)
    assert relevant > irrelevant


def test_estimate_speech_duration_scales_with_speed() -> None:
    text = "one two three four five six seven eight nine ten"
    assert estimate_speech_duration(text, 1.0) > estimate_speech_duration(text, 2.0)


def test_is_image_detects_common_extensions() -> None:
    assert _is_image(Path("scene.jpg"))
    assert not _is_image(Path("scene.mp4"))


def test_image_motion_filter_uses_zoompan_for_slow_zoom() -> None:
    vf = _image_motion_filter(VideoFormat(1080, 1920, 30.0), frames=90, visual_effect="slow_zoom")
    assert "zoompan" in vf


def test_pack_scenes_for_voiceover_tightens_sparse_scenes() -> None:
    scenes = [
        ScenePlan(
            index=1,
            narration="Short line.",
            visual_keyword="mars",
            asset_query="mars",
            duration=10.0,
        )
    ]

    packed = pack_scenes_for_voiceover(scenes, speed=1.8, target_duration=60.0)

    assert packed[0].duration < 10.0


def test_parse_json_response_strips_markdown_fences() -> None:
    payload = parse_json_response('```json\n{"title": "Demo"}\n```')

    assert payload == {"title": "Demo"}


def test_load_questions_manifest_accepts_strings_and_objects(tmp_path: Path) -> None:
    manifest = tmp_path / "questions.jsonl"
    manifest.write_text('"topic one"\n{"question": "topic two", "duration": 30}\n', encoding="utf-8")

    assert load_questions_manifest(manifest) == [
        {"question": "topic one"},
        {"question": "topic two", "duration": 30},
    ]


def test_parse_ocr_payload_handles_paddle_v2_shape() -> None:
    payload = [
        [
            [[0, 0], [10, 0], [10, 10], [0, 10]],
            ("中文", 0.9),
        ]
    ]

    assert _parse_ocr_payload(payload) == [
        {
            "box": [[0, 0], [10, 0], [10, 10], [0, 10]],
            "text": "中文",
            "confidence": 0.9,
        }
    ]


def test_dense_times_to_segments_adds_padding_and_clips_to_video() -> None:
    segments = _dense_times_to_segments(
        [0.1, 0.4, 1.0],
        duration=1.1,
        dense_area_threshold=0.06,
        min_gap=0.7,
        min_duration=0.2,
        time_padding=0.25,
    )

    assert len(segments) == 1
    assert segments[0].start == 0.0
    assert segments[0].end == 1.1
    assert segments[0].action == "replace_clip"


def test_clamp_tempo_keeps_ffmpeg_atempo_supported_range() -> None:
    assert _clamp_tempo(0.01) == 0.25
    assert _clamp_tempo(1.0) == 1.0
    assert _clamp_tempo(99.0) == 8.0


def test_build_paddle_ocr_required_reports_install_hint(monkeypatch) -> None:
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name in {"paddle", "paddleocr"}:
            raise ModuleNotFoundError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(PaddleOCRUnavailableError, match="python -m pip install"):
        _build_paddle_ocr(required=True)

    assert _build_paddle_ocr() is None


def test_translate_existing_mosaics_subtitle_watermark_and_ocr_regions(tmp_path: Path, monkeypatch) -> None:
    input_video = tmp_path / "input.mp4"
    input_video.write_bytes(b"video")
    output_dir = tmp_path / "out"
    subtitle_region = MosaicRegion(0.0, 5.0, 0, 800, 1080, 120)
    watermark_region = MosaicRegion(0.0, 5.0, 10, 10, 120, 60)
    ocr_region = MosaicRegion(1.0, 2.0, 200, 300, 220, 90)
    captured: dict[str, list[MosaicRegion]] = {}

    monkeypatch.setattr(auto_pipeline, "client_for_provider", lambda _provider: object())
    monkeypatch.setattr(auto_pipeline, "detect_subtitle_regions", lambda _path: [subtitle_region])
    monkeypatch.setattr(auto_pipeline, "detect_watermark_regions", lambda _path: [watermark_region])

    def fake_analyze(_path, **kwargs):
        assert kwargs["require_ocr"] is True
        assert kwargs["fallback_to_heuristics"] is False
        return ChineseTextAnalysis(
            regions=[ocr_region],
            detections=[],
            dense_segments=[],
            visual_text_candidates=[],
            stats={"ocr_provider": "paddleocr"},
        )

    monkeypatch.setattr(auto_pipeline, "analyze_chinese_text_regions", fake_analyze)

    def fake_apply_mosaic(_input_video, output_video, regions):
        captured["regions"] = list(regions)
        return output_video

    monkeypatch.setattr(auto_pipeline, "apply_mosaic", fake_apply_mosaic)
    monkeypatch.setattr(auto_pipeline, "translate_visual_text_candidates", lambda *args, **kwargs: [])
    monkeypatch.setattr(auto_pipeline, "extract_audio", lambda _video, output: output)
    monkeypatch.setattr(
        auto_pipeline,
        "transcribe_audio",
        lambda *args, **kwargs: [TranscriptSegment(0.0, 1.0, "中文")],
    )
    monkeypatch.setattr(auto_pipeline, "correct_transcript", lambda _client, segments, **kwargs: segments)
    monkeypatch.setattr(
        auto_pipeline,
        "translate_segments",
        lambda *args, **kwargs: [TranscriptSegment(0.0, 1.0, "中文", "English")],
    )
    monkeypatch.setattr(auto_pipeline, "synthesize_dubbing_audio", lambda *args, output_path, **kwargs: output_path)
    monkeypatch.setattr(auto_pipeline, "mux_dubbed_video", lambda *args, output_path, **kwargs: output_path)
    monkeypatch.setattr(auto_pipeline, "probe_duration", lambda _path: 1.0)

    result = auto_pipeline.translate_existing_video(input_video=input_video, output_dir=output_dir)

    assert result == output_dir / "final.mp4"
    assert captured["regions"] == [subtitle_region, watermark_region, ocr_region]
    report = json.loads((output_dir / "chinese_cleanup_report.json").read_text(encoding="utf-8"))
    assert report["stats"]["subtitle_region_count"] == 1
    assert report["stats"]["watermark_region_count"] == 1
    assert report["stats"]["ocr_region_count"] == 1
    assert report["stats"]["mosaic_region_count"] == 3


def test_run_youtube_pipeline_requires_ocr_and_writes_cleanup_report(
    tmp_path: Path,
    monkeypatch,
) -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_youtube_pipeline.py"
    spec = importlib.util.spec_from_file_location("run_youtube_pipeline_test", script_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    input_video = tmp_path / "source.mp4"
    input_video.write_bytes(b"video")
    output_dir = tmp_path / "out"
    work_dir = output_dir / "work"
    subtitle_region = MosaicRegion(0.0, 5.0, 0, 800, 1080, 120)
    watermark_region = MosaicRegion(0.0, 5.0, 10, 10, 120, 60)
    ocr_region = MosaicRegion(1.0, 2.0, 200, 300, 220, 90)
    args = SimpleNamespace(
        skip_chinese_cleanup=False,
        force=True,
        replace_dense_chinese=False,
        ocr_sample_fps=1.0,
    )

    monkeypatch.setattr(module, "detect_subtitle_regions", lambda _path: [subtitle_region])
    monkeypatch.setattr(module, "detect_watermark_regions", lambda _path: [watermark_region])

    def fake_analyze(_path, **kwargs):
        assert kwargs["require_ocr"] is True
        assert kwargs["fallback_to_heuristics"] is False
        return ChineseTextAnalysis(
            regions=[ocr_region],
            detections=[],
            dense_segments=[],
            visual_text_candidates=[],
            stats={"ocr_provider": "paddleocr"},
        )

    monkeypatch.setattr(module, "analyze_chinese_text_regions", fake_analyze)
    monkeypatch.setattr(module, "apply_mosaic", lambda _input_video, output, _regions: output)

    result = module.build_clean_video_track(input_video, output_dir, work_dir, args)

    assert result == output_dir / "mosaic_video.mp4"
    report = json.loads((output_dir / "chinese_cleanup_report.json").read_text(encoding="utf-8"))
    assert report["stats"]["subtitle_region_count"] == 1
    assert report["stats"]["watermark_region_count"] == 1
    assert report["stats"]["ocr_region_count"] == 1
    assert report["stats"]["mosaic_region_count"] == 3


def test_tts_target_duration_stops_at_next_segment_start() -> None:
    segments = [
        TranscriptSegment(0.0, 3.0, "first"),
        TranscriptSegment(2.0, 4.0, "second"),
    ]

    assert _target_duration_for_segment(segments, 0) == 2.0


def test_build_dubbing_chunks_merges_adjacent_short_segments() -> None:
    chunks = _build_dubbing_chunks(
        [
            TranscriptSegment(0.0, 0.7, "拿两个", "Take two"),
            TranscriptSegment(0.7, 1.4, "硬币", "coins."),
            TranscriptSegment(5.0, 6.0, "下一段", "Next part."),
        ],
        max_gap=0.35,
        max_duration=12.0,
        max_chars=900,
    )

    assert len(chunks) == 2
    assert chunks[0].start == 0.0
    assert chunks[0].end == 1.4
    assert chunks[0].text == "Take two coins."


def test_synthesize_dubbing_audio_does_not_cut_when_speedup_is_capped(
    tmp_path: Path,
    monkeypatch,
) -> None:
    commands: list[list[str]] = []
    speech_calls: list[dict] = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def stream_to_file(self, path):
            Path(path).write_bytes(b"wav")

    class FakeStreamingResponse:
        def create(self, **kwargs):
            speech_calls.append(kwargs)
            return FakeResponse()

    class FakeSpeech:
        with_streaming_response = FakeStreamingResponse()

    class FakeAudio:
        speech = FakeSpeech()

    class FakeClient:
        audio = FakeAudio()

    monkeypatch.setattr(tts, "run_command", lambda args: commands.append(list(args)))
    monkeypatch.setattr(tts, "probe_duration", lambda path: 4.0)

    tts.synthesize_dubbing_audio(
        FakeClient(),
        [TranscriptSegment(0.0, 2.0, "hello")],
        voice="alloy",
        segment_dir=tmp_path / "segments",
        output_path=tmp_path / "english_dub.wav",
        max_speedup=1.5,
        allow_trim=True,
    )

    assert speech_calls[0]["response_format"] == "wav"
    fit_filters = [
        item
        for command in commands
        if "-af" in command
        for item in command
        if item.startswith("atempo=")
    ]
    assert any("atempo=1.5000,atrim=0:2.000,asetpts=N/SR/TB" == item for item in fit_filters)
    assert any(any("loudnorm=I=-16:TP=-1.5:LRA=11" in item for item in command) for command in commands)


def test_synthesize_dubbing_audio_pads_mix_to_timeline_duration(
    tmp_path: Path,
    monkeypatch,
) -> None:
    commands: list[list[str]] = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def stream_to_file(self, path):
            Path(path).write_bytes(b"wav")

    class FakeStreamingResponse:
        def create(self, **_kwargs):
            return FakeResponse()

    class FakeSpeech:
        with_streaming_response = FakeStreamingResponse()

    class FakeAudio:
        speech = FakeSpeech()

    class FakeClient:
        audio = FakeAudio()

    monkeypatch.setattr(tts, "run_command", lambda args: commands.append(list(args)))
    monkeypatch.setattr(tts, "probe_duration", lambda _path: 1.0)

    tts.synthesize_dubbing_audio(
        FakeClient(),
        [TranscriptSegment(0.0, 1.0, "hello")],
        voice="alloy",
        segment_dir=tmp_path / "segments",
        output_path=tmp_path / "english_dub.wav",
        timeline_duration=2.5,
    )

    assert any(
        any("apad=whole_dur=2.500" in item for item in command)
        for command in commands
    )


def test_visual_text_candidate_prefers_large_upper_text() -> None:
    assert _is_visual_text_candidate(100, 260, 0.02, 1000)
    assert not _is_visual_text_candidate(820, 880, 0.02, 1000)
    assert not _is_visual_text_candidate(100, 130, 0.001, 1000)


def test_parse_json_array_strips_markdown_fences() -> None:
    assert _parse_json_array('```json\n[{"id": 0, "text": "Real heat"}]\n```') == [
        {"id": 0, "text": "Real heat"}
    ]

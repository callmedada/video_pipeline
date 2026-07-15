from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from .auto_models import AutoVideoScript, ScenePlan, dataclass_to_dict
from .llm import chat_json
from .subtitles import split_sentences

DEFAULT_TTS_SPEED = 1.2
DEFAULT_TTS_INSTRUCTIONS = (
    "Read in a calm, steady documentary narrator voice. "
    "Keep an even pace from start to finish with consistent rhythm. "
    "Avoid dramatic pauses, sudden speed changes, or emphasis spikes."
)
_WORDS_PER_SECOND_AT_1X = 2.5


def generate_script_from_question(
    question: str,
    *,
    duration: float = 60.0,
    language: str = "en",
    style: str = "short_explainer",
    speech_speed: float = DEFAULT_TTS_SPEED,
) -> AutoVideoScript:
    target_words = int(duration * _WORDS_PER_SECOND_AT_1X * speech_speed * 0.9)
    payload = chat_json(
        "script",
        system=(
            "You write high-energy short-video narration scripts for YouTube Shorts. "
            "The narration must be dense: enough words to fill the target duration when "
            "read quickly out loud. Use vivid, dramatic, conversational language with "
            "short punchy sentences and almost no filler. Return only valid JSON. "
            "Do not include Markdown."
        ),
        user=json.dumps(
            {
                "question": question,
                "target_duration_seconds": duration,
                "target_word_count": target_words,
                "language": language,
                "style": style,
                "tone": "energetic, dramatic, urgent, passionate",
                "schema": {
                    "title": "string",
                    "hook": "string",
                    "body": ["string"],
                    "cta": "string",
                    "language": language,
                    "target_duration": duration,
                },
            },
            ensure_ascii=False,
        ),
    )
    if not isinstance(payload, dict):
        raise RuntimeError("script response must be a JSON object")
    body = payload.get("body", [])
    if isinstance(body, str):
        body = [body]
    if not isinstance(body, list):
        raise RuntimeError("script body must be a list")
    return AutoVideoScript(
        title=str(payload.get("title") or question).strip(),
        hook=str(payload.get("hook") or "").strip(),
        body=[str(item).strip() for item in body if str(item).strip()],
        cta=str(payload.get("cta") or "").strip(),
        language=str(payload.get("language") or language).strip(),
        target_duration=float(payload.get("target_duration") or duration),
    )


def plan_scenes(
    script: AutoVideoScript,
    *,
    aspect_ratio: str = "9:16",
    max_scenes: int = 10,
    speech_speed: float = DEFAULT_TTS_SPEED,
) -> list[ScenePlan]:
    payload = chat_json(
        "planner",
        system=(
            "You split narration into a practical short-video render plan. "
            "Each scene must contain enough spoken words to fill its duration when "
            "read quickly and energetically. Avoid sparse lines that would leave dead air. "
            "Default to stock video for almost every scene. Use asset_type video for action, "
            "motion, people, landscapes, and space footage. Only mark 1-2 hero scenes as "
            "asset_type image when a still photo is clearly better (planet close-up, diagram, "
            "portrait). Never mark more than two scenes as image. "
            "asset_query must be 2-5 simple English stock-search keywords for Pexels "
            "(e.g. 'mars planet surface', 'astronaut space suit'), not medical jargon, "
            "not impossible VFX, and not full sentences. Return only a JSON array. "
            "Do not include Markdown."
        ),
        user=json.dumps(
            {
                "title": script.title,
                "narration": script.narration,
                "target_duration_seconds": script.target_duration,
                "aspect_ratio": aspect_ratio,
                "max_scenes": max_scenes,
                "speech_speed": speech_speed,
                "words_per_second_at_1x": _WORDS_PER_SECOND_AT_1X,
                "tone": "energetic, dramatic, urgent",
                "schema": [
                    {
                        "narration": "spoken line for this scene",
                        "visual_keyword": "concrete visual subject",
                        "asset_query": "English stock video or photo search query",
                        "asset_type": "video|image|auto",
                        "subtitle_keywords": ["important words to emphasize"],
                        "sound_effect_keyword": "optional sound effect",
                        "visual_effect": "static|slow_zoom|pan|cutaway",
                        "duration": "seconds",
                        "replacement_policy": "auto|prefer_stock|prefer_original",
                    }
                ],
            },
            ensure_ascii=False,
        ),
    )
    if not isinstance(payload, list):
        raise RuntimeError("scene plan response must be a JSON array")

    scenes: list[ScenePlan] = []
    remaining = max(float(script.target_duration), 1.0)
    fallback_duration = remaining / max(len(payload), 1)
    for index, item in enumerate(payload[:max_scenes], start=1):
        if not isinstance(item, dict):
            continue
        duration = _as_positive_float(item.get("duration"), fallback_duration)
        remaining -= duration
        scenes.append(
            ScenePlan(
                index=index,
                narration=str(item.get("narration") or "").strip(),
                visual_keyword=str(item.get("visual_keyword") or "").strip(),
                asset_query=str(item.get("asset_query") or item.get("visual_keyword") or "").strip(),
                subtitle_keywords=_string_list(item.get("subtitle_keywords")),
                sound_effect_keyword=str(item.get("sound_effect_keyword") or "").strip(),
                visual_effect=str(item.get("visual_effect") or "static").strip(),
                duration=duration,
                replacement_policy=str(item.get("replacement_policy") or "auto").strip(),
                asset_type=str(item.get("asset_type") or "auto").strip(),
            )
        )

    if not scenes:
        scenes = [
            ScenePlan(
                index=1,
                narration=script.narration,
                visual_keyword=script.title,
                asset_query=script.title,
                duration=script.target_duration,
            )
        ]
    return scenes


def prefer_video_assets(
    scenes: list[ScenePlan],
    *,
    max_image_scenes: int | None = None,
) -> list[ScenePlan]:
    """Keep stock footage as the default; allow only a few still-image scenes."""
    if not scenes:
        return scenes

    if max_image_scenes is None:
        max_image_scenes = min(2, max(1, len(scenes) // 5))

    def image_score(index: int, scene: ScenePlan) -> float:
        score = 0.0
        if scene.asset_type == "image":
            score += 3.0
        elif scene.asset_type == "auto":
            score += 0.5
        else:
            score -= 5.0
        if scene.visual_effect in {"slow_zoom", "pan"}:
            score += 1.0
        if index == 0:
            score += 0.25
        return score

    ranked = sorted(
        range(len(scenes)),
        key=lambda index: image_score(index, scenes[index]),
        reverse=True,
    )
    keep_image = set(ranked[:max_image_scenes])

    balanced: list[ScenePlan] = []
    for index, scene in enumerate(scenes):
        if index in keep_image:
            balanced.append(
                replace(
                    scene,
                    asset_type="image",
                    visual_effect=scene.visual_effect
                    if scene.visual_effect in {"slow_zoom", "pan"}
                    else "slow_zoom",
                )
            )
            continue
        balanced.append(
            replace(
                scene,
                asset_type="video",
                visual_effect="static"
                if scene.visual_effect in {"slow_zoom", "pan"}
                else scene.visual_effect,
            )
        )
    return balanced


def align_scenes_to_audio(
    scenes: list[ScenePlan],
    audio_duration: float,
    *,
    target_duration: float,
    max_scenes: int = 14,
) -> list[ScenePlan]:
    """Match visual timeline to full narration length; split long scenes for more b-roll."""
    if not scenes or audio_duration <= 0:
        return scenes

    planned = sum(scene.duration for scene in scenes)
    if planned <= 0:
        return scenes

    factor = audio_duration / planned
    aligned = [
        replace(
            scene,
            duration=max(0.5, scene.duration * factor),
            asset_path=None,
        )
        for scene in scenes
    ]

    if audio_duration <= target_duration * 1.02:
        return _reindex_scenes(aligned)

    expanded = list(aligned)
    while len(expanded) < max_scenes:
        longest = max(expanded, key=lambda scene: scene.duration)
        if longest.duration < 6.0:
            break
        expanded.remove(longest)
        half = longest.duration / 2
        expanded.append(replace(longest, duration=half, asset_path=None))
        expanded.append(
            replace(
                longest,
                index=0,
                duration=half,
                narration="",
                subtitle_keywords=[],
                sound_effect_keyword="",
                asset_query=_broll_variant_query(longest, variant=len(expanded)),
                visual_keyword=longest.visual_keyword,
                asset_path=None,
            )
        )

    current_total = sum(scene.duration for scene in expanded)
    if current_total > 0 and abs(current_total - audio_duration) > 0.05:
        adjust = audio_duration / current_total
        expanded = [
            replace(scene, duration=max(0.5, scene.duration * adjust), asset_path=None)
            for scene in expanded
        ]

    return _reindex_scenes(expanded)


def align_scenes_from_sentences(
    scenes: list[ScenePlan],
    sentences: list,
) -> list[ScenePlan]:
    """Set each scene duration from the summed real TTS durations of its sentences."""
    from .models import TranscriptSegment

    if not sentences:
        return scenes

    sent_idx = 0
    aligned: list[ScenePlan] = []
    for scene in scenes:
        texts = split_sentences(str(scene.narration or "").strip())
        if not texts:
            aligned.append(replace(scene, duration=0.5, asset_path=None))
            continue
        if sent_idx >= len(sentences):
            aligned.append(replace(scene, duration=0.5, asset_path=None))
            continue

        scene_start = sentences[sent_idx].start
        scene_end = scene_start
        for _ in texts:
            if sent_idx >= len(sentences):
                break
            scene_end = sentences[sent_idx].end
            sent_idx += 1
        aligned.append(
            replace(
                scene,
                duration=max(scene_end - scene_start, 0.5),
                asset_path=None,
            )
        )
    return aligned


def dedupe_repeated_narration_scenes(scenes: list[ScenePlan]) -> list[ScenePlan]:
    """Keep narration on the first scene only when splits accidentally duplicate script text."""
    seen: set[str] = set()
    deduped: list[ScenePlan] = []
    for scene in scenes:
        narration = str(scene.narration or "").strip()
        if narration and narration in seen:
            deduped.append(
                replace(
                    scene,
                    narration="",
                    subtitle_keywords=[],
                    sound_effect_keyword="",
                    asset_path=None,
                )
            )
            continue
        if narration:
            seen.add(narration)
        deduped.append(replace(scene, asset_path=None))
    return deduped


def dedupe_cross_scene_sentences(scenes: list[ScenePlan]) -> list[ScenePlan]:
    """Remove sentences that already appeared in an earlier scene's narration."""
    seen: set[str] = set()
    deduped: list[ScenePlan] = []
    for scene in scenes:
        narration = str(scene.narration or "").strip()
        if not narration:
            deduped.append(replace(scene, asset_path=None))
            continue
        kept: list[str] = []
        for sentence in split_sentences(narration):
            key = re.sub(r"\s+", " ", sentence.strip().lower())
            if not key or key in seen:
                continue
            seen.add(key)
            kept.append(sentence.strip())
        deduped.append(
            replace(
                scene,
                narration=" ".join(kept),
                asset_path=None,
            )
        )
    return deduped


def split_scenes_to_sentences(
    scenes: list[ScenePlan],
    sentences: list,
) -> list[ScenePlan]:
    """Give each spoken sentence its own scene and a distinct stock visual."""
    if not sentences:
        return scenes

    sent_idx = 0
    result: list[ScenePlan] = []
    for scene in scenes:
        texts = split_sentences(str(scene.narration or "").strip())
        if not texts:
            result.append(replace(scene, asset_path=None))
            continue

        keywords = [str(keyword).strip() for keyword in scene.subtitle_keywords if str(keyword).strip()]
        for part_idx, _text in enumerate(texts):
            if sent_idx >= len(sentences):
                break
            segment = sentences[sent_idx]
            sent_idx += 1
            duration = max(segment.end - segment.start, 0.5)
            narration = str(segment.text or "").strip()
            if part_idx == 0:
                result.append(
                    replace(
                        scene,
                        narration=narration,
                        duration=duration,
                        asset_path=None,
                    )
                )
                continue

            keyword = (
                keywords[part_idx]
                if part_idx < len(keywords)
                else (keywords[-1] if keywords else scene.visual_keyword)
            )
            result.append(
                ScenePlan(
                    index=0,
                    narration=narration,
                    visual_keyword=keyword or scene.visual_keyword,
                    asset_query=_keyword_to_stock_query(keyword or scene.visual_keyword),
                    subtitle_keywords=[keyword] if keyword else [],
                    sound_effect_keyword="",
                    visual_effect="static",
                    duration=duration,
                    replacement_policy=scene.replacement_policy,
                    asset_type="video",
                )
            )
    return _reindex_scenes(result)


def split_long_scenes_for_visuals(
    scenes: list[ScenePlan],
    *,
    max_scene_duration: float = 12.0,
    max_scenes: int = 24,
) -> list[ScenePlan]:
    """Break long clips into shorter visual beats; only the first chunk keeps narration."""
    result: list[ScenePlan] = []
    used_broll_queries: set[str] = set()
    for scene in scenes:
        if len(result) >= max_scenes:
            break
        remaining = max(scene.duration, 0.0)
        narration = str(scene.narration or "").strip()
        first_chunk = True
        variant = 0
        while remaining > 0.05 and len(result) < max_scenes:
            chunk = min(max_scene_duration, remaining)
            if first_chunk and narration:
                result.append(replace(scene, duration=chunk, asset_path=None))
                first_chunk = False
            else:
                asset_query = _broll_variant_query(scene, variant=variant)
                while asset_query in used_broll_queries:
                    variant += 1
                    asset_query = _broll_variant_query(scene, variant=variant)
                used_broll_queries.add(asset_query)
                result.append(
                    ScenePlan(
                        index=0,
                        narration="",
                        visual_keyword=scene.visual_keyword,
                        asset_query=asset_query,
                        subtitle_keywords=[],
                        sound_effect_keyword="",
                        visual_effect="static",
                        duration=chunk,
                        asset_type="video",
                    )
                )
                variant += 1
            remaining -= chunk
    return _reindex_scenes(result)


def expand_scenes_for_extra_audio(
    scenes: list[ScenePlan],
    audio_duration: float,
    *,
    target_duration: float,
    max_scenes: int = 14,
) -> list[ScenePlan]:
    """When narration runs longer than target, split scenes for more b-roll without rescaling audio."""
    if audio_duration <= target_duration * 1.02:
        return scenes

    expanded = list(scenes)
    while len(expanded) < max_scenes:
        longest = max(expanded, key=lambda scene: scene.duration)
        if longest.duration < 6.0:
            break
        expanded.remove(longest)
        half = longest.duration / 2
        expanded.append(replace(longest, duration=half, asset_path=None))
        expanded.append(
            replace(
                longest,
                index=0,
                duration=half,
                narration="",
                subtitle_keywords=[],
                sound_effect_keyword="",
                asset_query=_broll_variant_query(longest, variant=len(expanded)),
                visual_keyword=longest.visual_keyword,
                asset_path=None,
            )
        )
    return _reindex_scenes(expanded)


def _broll_variant_query(scene: ScenePlan, variant: int = 0) -> str:
    keywords = [str(keyword).strip() for keyword in scene.subtitle_keywords if str(keyword).strip()]
    if keywords:
        return _keyword_to_stock_query(keywords[variant % len(keywords)])

    base = (scene.asset_query or scene.visual_keyword or "cinematic broll").strip()
    words = base.split()
    if len(words) >= 4:
        base = " ".join(words[:4])
    suffixes = ("close up", "wide shot", "aerial view", "slow motion", "surface detail", "orbit view")
    suffix = suffixes[variant % len(suffixes)]
    return f"{base} {suffix}".strip()


def _keyword_to_stock_query(keyword: str) -> str:
    words = [
        word
        for word in re.findall(r"[a-zA-Z]{3,}", str(keyword).lower())
        if word not in _PLANNER_STOP_WORDS
    ]
    if words:
        return " ".join(words[:5])
    return str(keyword).strip()


_PLANNER_STOP_WORDS = {
    "the", "and", "you", "your", "this", "that", "with", "from", "into", "what", "when",
    "where", "how", "are", "its", "it", "is", "in", "on", "at", "but", "for", "not", "no",
    "of", "to", "as", "be", "or", "an", "a", "will", "can", "would", "could", "should",
    "have", "has", "had", "been", "being", "was", "were", "they", "them", "their", "there",
    "then", "than", "over", "under", "about", "just", "only", "also", "even", "still",
    "next", "happens", "begin", "begins", "start", "starts", "pure", "real", "really",
}


def _reindex_scenes(scenes: list[ScenePlan]) -> list[ScenePlan]:
    return [replace(scene, index=index) for index, scene in enumerate(scenes, start=1)]


def refine_scene_asset_queries(scenes: list[ScenePlan]) -> list[ScenePlan]:
    if not scenes:
        return scenes

    payload = chat_json(
        "planner",
        system=(
            "Rewrite each scene's stock-media search terms so they match what should appear "
            "on screen while the narration plays. Queries must work on Pexels stock sites. "
            "Rules: 2-5 concrete English nouns/adjectives; describe visible subjects only; "
            "no medical jargon, no impossible CGI, no full sentences, no abstract concepts. "
            "Prefer real stock footage subjects (mars planet, astronaut helmet, desert storm, "
            "ice frost macro, space nebula). Return only JSON: "
            '[{"id": 1, "asset_query": "...", "visual_keyword": "..."}].'
        ),
        user=json.dumps(
            [
                {
                    "id": scene.index,
                    "narration": scene.narration,
                    "visual_keyword": scene.visual_keyword,
                    "asset_query": scene.asset_query,
                    "subtitle_keywords": scene.subtitle_keywords,
                    "asset_type": scene.asset_type,
                }
                for scene in scenes
            ],
            ensure_ascii=False,
        ),
    )
    if not isinstance(payload, list):
        raise RuntimeError("asset query refinement response must be a JSON array")

    refined: dict[int, dict[str, str]] = {}
    for item in payload:
        if not isinstance(item, dict):
            continue
        scene_id = int(item["id"])
        refined[scene_id] = {
            "asset_query": str(item.get("asset_query") or "").strip(),
            "visual_keyword": str(item.get("visual_keyword") or "").strip(),
        }

    return [
        replace(
            scene,
            asset_query=refined.get(scene.index, {}).get("asset_query") or scene.asset_query,
            visual_keyword=refined.get(scene.index, {}).get("visual_keyword") or scene.visual_keyword,
        )
        for scene in scenes
    ]


def densify_scenes_for_voiceover(
    scenes: list[ScenePlan],
    *,
    speed: float = DEFAULT_TTS_SPEED,
    min_fill_ratio: float = 0.85,
) -> list[ScenePlan]:
    thin: list[dict[str, Any]] = []
    for scene in scenes:
        target_words = _target_words_for_duration(scene.duration, speed, min_fill_ratio)
        current_words = _word_count(scene.narration)
        if current_words < target_words:
            thin.append(
                {
                    "id": scene.index,
                    "narration": scene.narration,
                    "current_words": current_words,
                    "target_words": target_words,
                }
            )
    if not thin:
        return scenes

    payload = chat_json(
        "planner",
        system=(
            "Expand short voiceover lines so they fill their scene duration when read "
            "quickly and energetically. Add vivid detail, dramatic tension, and momentum. "
            "Keep the same facts and scene order. Return only JSON: "
            '[{"id": 1, "narration": "expanded line"}].'
        ),
        user=json.dumps(
            {
                "speech_speed": speed,
                "tone": "energetic, dramatic, urgent, passionate",
                "scenes": thin,
            },
            ensure_ascii=False,
        ),
    )
    if not isinstance(payload, list):
        raise RuntimeError("densify response must be a JSON array")

    expanded = {int(item["id"]): str(item["narration"]).strip() for item in payload if isinstance(item, dict)}
    return [
        replace(scene, narration=expanded.get(scene.index, scene.narration))
        for scene in scenes
    ]


def pack_scenes_for_voiceover(
    scenes: list[ScenePlan],
    *,
    speed: float = DEFAULT_TTS_SPEED,
    target_duration: float | None = None,
    min_scene_duration: float = 1.2,
    speech_padding: float = 0.12,
) -> list[ScenePlan]:
    packed: list[ScenePlan] = []
    for scene in scenes:
        speech = estimate_speech_duration(scene.narration, speed)
        duration = max(speech + speech_padding, min_scene_duration)
        packed.append(replace(scene, duration=duration))

    total = sum(scene.duration for scene in packed)
    if target_duration and total > target_duration * 1.02:
        scale = target_duration / total
        packed = [
            replace(scene, duration=max(scene.duration * scale, min_scene_duration))
            for scene in packed
        ]
    return packed


def estimate_speech_duration(text: str, speed: float, words_per_second_at_1x: float = _WORDS_PER_SECOND_AT_1X) -> float:
    words = _word_count(text)
    if words == 0:
        return 0.0
    return words / max(words_per_second_at_1x * max(speed, 0.1), 0.1)


def _target_words_for_duration(duration: float, speed: float, fill_ratio: float) -> int:
    return max(1, int(duration * _WORDS_PER_SECOND_AT_1X * speed * fill_ratio))


def _word_count(text: str) -> int:
    return len(re.findall(r"\w+", text))


def write_script(script: AutoVideoScript, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        f"# {script.title}\n\n{script.narration}\n",
        encoding="utf-8",
    )
    return output_path


def write_scenes(scenes: list[ScenePlan], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(dataclass_to_dict(scenes), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def _string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _as_positive_float(value: Any, fallback: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = fallback
    return max(number, 0.5)

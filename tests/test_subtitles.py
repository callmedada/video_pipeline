from youtube_mosaic_translator.models import TranscriptSegment
from youtube_mosaic_translator.subtitles import expand_to_sentence_cues, split_sentences


def test_split_sentences_splits_on_periods() -> None:
    sentences = split_sentences("First line. Second line! Third line?")
    assert sentences == ["First line.", "Second line!", "Third line?"]


def test_align_scenes_from_sentences_uses_real_audio_windows() -> None:
    from youtube_mosaic_translator.auto_models import ScenePlan
    from youtube_mosaic_translator.auto_planner import align_scenes_from_sentences
    from youtube_mosaic_translator.models import TranscriptSegment

    scenes = [
        ScenePlan(
            index=1,
            narration="First sentence. Second sentence.",
            visual_keyword="mars",
            asset_query="mars",
            duration=10.0,
        )
    ]
    sentences = [
        TranscriptSegment(0.0, 2.0, "First sentence.", "First sentence."),
        TranscriptSegment(2.0, 5.5, "Second sentence.", "Second sentence."),
    ]
    aligned = align_scenes_from_sentences(scenes, sentences)
    assert aligned[0].duration == 5.5


def test_split_long_scenes_for_visuals_adds_broll_without_duplicating_narration() -> None:
    from youtube_mosaic_translator.auto_models import ScenePlan
    from youtube_mosaic_translator.auto_planner import split_long_scenes_for_visuals

    scenes = [
        ScenePlan(
            index=1,
            narration="Closing line.",
            visual_keyword="mars",
            asset_query="mars surface",
            subtitle_keywords=["red dust", "crater rim", "orbit view"],
            duration=25.0,
        )
    ]
    split = split_long_scenes_for_visuals(scenes, max_scene_duration=12.0)
    assert len(split) == 3
    assert sum(scene.duration for scene in split) == 25.0
    assert split[0].narration == "Closing line."
    assert all(not scene.narration for scene in split[1:])
    assert len({scene.asset_query for scene in split[1:]}) == len(split[1:])


def test_dedupe_cross_scene_sentences_removes_repeated_lines() -> None:
    from youtube_mosaic_translator.auto_models import ScenePlan
    from youtube_mosaic_translator.auto_planner import dedupe_cross_scene_sentences

    scenes = [
        ScenePlan(index=1, narration="Opening line.", visual_keyword="mars", asset_query="mars", duration=3.0),
        ScenePlan(
            index=2,
            narration="Opening line. Closing line.",
            visual_keyword="mars",
            asset_query="mars",
            duration=5.0,
        ),
    ]
    deduped = dedupe_cross_scene_sentences(scenes)
    assert deduped[1].narration == "Closing line."


def test_split_scenes_to_sentences_assigns_distinct_visuals() -> None:
    from youtube_mosaic_translator.auto_models import ScenePlan
    from youtube_mosaic_translator.auto_planner import split_scenes_to_sentences
    from youtube_mosaic_translator.models import TranscriptSegment

    scenes = [
        ScenePlan(
            index=1,
            narration="First sentence. Second sentence.",
            visual_keyword="mars",
            asset_query="mars planet",
            subtitle_keywords=["red dust", "crater"],
            duration=10.0,
        )
    ]
    sentences = [
        TranscriptSegment(0.0, 2.0, "First sentence.", "First sentence."),
        TranscriptSegment(2.0, 5.0, "Second sentence.", "Second sentence."),
    ]
    split = split_scenes_to_sentences(scenes, sentences)
    assert len(split) == 2
    assert split[0].asset_query == "mars planet"
    assert split[1].asset_query == "crater"


def test_dedupe_sentence_texts() -> None:
    from youtube_mosaic_translator.tts import dedupe_sentence_texts

    texts = dedupe_sentence_texts([
        "Stay curious.",
        "Follow for more.",
        "Stay curious.",
        "Follow for more.",
    ])
    assert texts == ["Stay curious.", "Follow for more."]


def test_expand_to_sentence_cues_allocates_scene_time_by_length() -> None:
    segment = TranscriptSegment(
        0.0,
        6.0,
        "Short. Much longer second sentence here.",
        translated_text="Short. Much longer second sentence here.",
    )
    cues = expand_to_sentence_cues([segment])
    assert len(cues) == 2
    assert cues[0].text == "Short."
    assert cues[1].text == "Much longer second sentence here."
    assert cues[0].start == 0.0
    assert cues[-1].end == 6.0
    assert cues[1].end - cues[1].start > cues[0].end - cues[0].start

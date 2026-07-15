from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class AutoVideoScript:
    title: str
    hook: str
    body: list[str]
    cta: str
    language: str = "en"
    target_duration: float = 60.0

    @property
    def narration(self) -> str:
        parts = [self.hook, *self.body, self.cta]
        return "\n".join(part.strip() for part in parts if part.strip())


@dataclass(frozen=True)
class ScenePlan:
    index: int
    narration: str
    visual_keyword: str
    asset_query: str
    subtitle_keywords: list[str] = field(default_factory=list)
    sound_effect_keyword: str = ""
    visual_effect: str = "static"
    duration: float = 5.0
    replacement_policy: str = "auto"
    asset_type: str = "auto"
    asset_path: str | None = None


@dataclass(frozen=True)
class AssetManifestItem:
    scene_index: int
    query: str
    source: Literal["local", "pexels", "pexels_image", "generated"]
    path: str
    asset_kind: Literal["video", "image"] = "video"


@dataclass(frozen=True)
class DenseChineseSegment:
    start: float
    end: float
    reason: str
    action: Literal["replace_clip", "vsr"]


@dataclass(frozen=True)
class VisualTextCandidate:
    start: float
    end: float
    text: str
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class VisualTextReplacement:
    start: float
    end: float
    source_text: str
    translated_text: str
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class CleanupDecision:
    action: Literal["keep", "mosaic", "vsr", "replace_clip"]
    start: float
    end: float
    reason: str


def dataclass_to_dict(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [dataclass_to_dict(item) for item in value]
    if isinstance(value, dict):
        return {key: dataclass_to_dict(item) for key, item in value.items()}
    return value

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

from .auto_models import AssetManifestItem, ScenePlan, dataclass_to_dict

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
_STOP_WORDS = {
    "the", "and", "you", "your", "this", "that", "with", "from", "into", "what", "when",
    "where", "how", "are", "its", "it", "is", "in", "on", "at", "but", "for", "not", "no",
    "of", "to", "as", "be", "or", "an", "a", "will", "can", "would", "could", "should",
    "have", "has", "had", "been", "being", "was", "were", "they", "them", "their", "there",
    "then", "than", "over", "under", "about", "just", "only", "also", "even", "still",
    "next", "happens", "begin", "begins", "start", "starts", "pure", "real", "really",
}
_PEXELS_RESULT_LIMIT = 15


def pexels_api_key() -> str:
    return (os.getenv("PEXELS_API_KEY") or os.getenv("PEXELS") or "").strip()


def _pexels_request_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": api_key,
        "User-Agent": "VideoPipeline/0.1 (stock-asset-downloader)",
    }


def default_asset_dir() -> Path:
    return Path(os.getenv("VIDEO_ASSET_DIR", "assets")).resolve()


def resolve_scene_assets(
    scenes: list[ScenePlan],
    *,
    asset_dir: Path | None,
    cache_dir: Path,
    use_pexels: bool = True,
    use_images: bool = True,
) -> tuple[list[ScenePlan], list[AssetManifestItem]]:
    asset_dir = (asset_dir or default_asset_dir()).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    resolved: list[ScenePlan] = []
    manifest: list[AssetManifestItem] = []
    used_video_ids: set[int] = set()
    used_file_hashes: set[str] = set()

    pexels_key = pexels_api_key()
    if use_pexels and not pexels_key:
        print("warning: PEXELS_API_KEY (or PEXELS) is not set; scene clips will use solid-color placeholders.")

    for scene in scenes:
        query = scene.asset_query or scene.visual_keyword
        asset_type = _resolved_asset_type(scene, use_images=use_images)
        local = _find_local_asset(asset_dir, query, asset_type=asset_type)
        if local:
            path = str(local.path)
            source = "local"
            kind = local.kind
        elif use_pexels:
            path, kind, source = _download_pexels_asset(
                scene,
                cache_dir,
                api_key=pexels_key,
                asset_type=asset_type,
                used_video_ids=used_video_ids,
                used_file_hashes=used_file_hashes,
            )
            if use_pexels and pexels_key and not path:
                print(
                    f"warning: Pexels download failed for scene {scene.index}: "
                    f"{scene.asset_query or scene.visual_keyword}"
                )
        else:
            path, kind, source = "", "video", "generated"

        resolved_scene = ScenePlan(
            index=scene.index,
            narration=scene.narration,
            visual_keyword=scene.visual_keyword,
            asset_query=scene.asset_query,
            subtitle_keywords=scene.subtitle_keywords,
            sound_effect_keyword=scene.sound_effect_keyword,
            visual_effect=scene.visual_effect,
            duration=scene.duration,
            replacement_policy=scene.replacement_policy,
            asset_type=asset_type,
            asset_path=path or None,
        )
        resolved.append(resolved_scene)
        manifest.append(
            AssetManifestItem(
                scene_index=scene.index,
                query=scene.asset_query,
                source=source,  # type: ignore[arg-type]
                path=path,
                asset_kind=kind,  # type: ignore[arg-type]
            )
        )

    return resolved, manifest


def write_asset_manifest(items: list[AssetManifestItem], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(dataclass_to_dict(items), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def _resolved_asset_type(scene: ScenePlan, *, use_images: bool) -> str:
    if not use_images:
        return "video"
    if scene.asset_type == "image":
        return "image"
    return "video"


class _LocalAsset:
    __slots__ = ("path", "kind")

    def __init__(self, path: Path, kind: str) -> None:
        self.path = path
        self.kind = kind


def _find_local_asset(asset_dir: Path, query: str, *, asset_type: str) -> _LocalAsset | None:
    if not asset_dir.exists():
        return None
    words = {word.lower() for word in re.findall(r"[a-zA-Z0-9]+", query)}
    kinds = [asset_type] if asset_type in {"video", "image"} else ["video", "image"]
    for kind in kinds:
        extensions = VIDEO_EXTENSIONS if kind == "video" else IMAGE_EXTENSIONS
        candidates = [
            path for path in asset_dir.rglob("*") if path.is_file() and path.suffix.lower() in extensions
        ]
        if not candidates:
            continue
        if not words:
            return _LocalAsset(candidates[0], kind)

        def score(path: Path) -> int:
            haystack = path.stem.lower()
            return sum(1 for word in words if word in haystack)

        best = max(candidates, key=score)
        if score(best) > 0:
            return _LocalAsset(best, kind)
    return None


def _download_pexels_asset(
    scene: ScenePlan,
    cache_dir: Path,
    *,
    api_key: str,
    asset_type: str,
    used_video_ids: set[int] | None = None,
    used_file_hashes: set[str] | None = None,
) -> tuple[str, str, str]:
    used_video_ids = used_video_ids if used_video_ids is not None else set()
    used_file_hashes = used_file_hashes if used_file_hashes is not None else set()
    if asset_type == "image":
        image = _download_pexels_image(
            scene,
            cache_dir,
            api_key=api_key,
            used_photo_ids=used_video_ids,
            used_file_hashes=used_file_hashes,
        )
        if image:
            return str(image), "image", "pexels_image"
        video = _download_pexels_video(
            scene,
            cache_dir,
            api_key=api_key,
            used_video_ids=used_video_ids,
            used_file_hashes=used_file_hashes,
        )
        if video:
            return str(video), "video", "pexels"
        return "", "image", "generated"

    video = _download_pexels_video(
        scene,
        cache_dir,
        api_key=api_key,
        used_video_ids=used_video_ids,
        used_file_hashes=used_file_hashes,
    )
    if video:
        return str(video), "video", "pexels"
    image = _download_pexels_image(
        scene,
        cache_dir,
        api_key=api_key,
        used_photo_ids=used_video_ids,
        used_file_hashes=used_file_hashes,
    )
    if image:
        return str(image), "image", "pexels_image"
    return "", "video", "generated"


def extract_match_terms(scene: ScenePlan) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for part in [scene.asset_query, scene.visual_keyword, scene.narration, *scene.subtitle_keywords]:
        for word in re.findall(r"[a-zA-Z]{3,}", part.lower()):
            if word in _STOP_WORDS or word in seen:
                continue
            seen.add(word)
            terms.append(word)
    return terms


def score_metadata(text: str, terms: list[str]) -> float:
    haystack = text.lower()
    score = 0.0
    for index, term in enumerate(terms):
        if term in haystack:
            score += 1.0 + max(0, (len(terms) - index) * 0.08)
    return score


def _pexels_search_queries(scene: ScenePlan) -> list[str]:
    queries: list[str] = []
    for raw in [scene.asset_query, scene.visual_keyword, " ".join(scene.subtitle_keywords[:3])]:
        simplified = _simplify_stock_query(raw)
        if simplified and simplified not in queries:
            queries.append(simplified)
    return queries or [_simplify_stock_query(scene.narration) or "space"]


def _simplify_stock_query(text: str) -> str:
    words = [word for word in re.findall(r"[a-zA-Z]{3,}", text.lower()) if word not in _STOP_WORDS]
    if not words:
        return ""
    return " ".join(words[:5])


def _cache_slug(scene: ScenePlan) -> str:
    base = scene.asset_query or scene.visual_keyword or f"scene_{scene.index}"
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", base.strip().lower()).strip("_")[:60]
    return slug or f"scene_{scene.index:04}"


def _download_pexels_video(
    scene: ScenePlan,
    cache_dir: Path,
    *,
    api_key: str = "",
    used_video_ids: set[int] | None = None,
    used_file_hashes: set[str] | None = None,
) -> Path | None:
    api_key = (api_key or pexels_api_key()).strip()
    if not api_key:
        return None

    used_video_ids = used_video_ids if used_video_ids is not None else set()
    used_file_hashes = used_file_hashes if used_file_hashes is not None else set()

    slug = _cache_slug(scene)
    output_path = cache_dir / f"scene_{scene.index:04}_{slug}.mp4"
    if output_path.exists():
        file_hash = _file_hash(output_path)
        if file_hash not in used_file_hashes:
            used_file_hashes.add(file_hash)
            return output_path

    terms = extract_match_terms(scene)
    ranked_videos: list[tuple[float, dict]] = []
    for query in _pexels_search_queries(scene):
        for video in _search_pexels_videos(query, api_key=api_key):
            metadata = _video_metadata(video)
            item_score = score_metadata(metadata, terms) + score_metadata(query, terms) * 0.5
            ranked_videos.append((item_score, video))

    ranked_videos.sort(key=lambda item: item[0], reverse=True)
    seen_ids: set[int] = set()
    unique_ranked: list[dict] = []
    for _, video in ranked_videos:
        video_id = video.get("id")
        if video_id is None or video_id in seen_ids:
            continue
        seen_ids.add(int(video_id))
        unique_ranked.append(video)

    for best_video in unique_ranked:
        video_id = best_video.get("id")
        if video_id is not None and int(video_id) in used_video_ids:
            continue

        files = best_video.get("video_files") or []
        mp4_files = [item for item in files if item.get("file_type") == "video/mp4" and item.get("link")]
        if not mp4_files:
            continue
        best = min(mp4_files, key=lambda item: abs(int(item.get("width") or 1080) - 1080))

        try:
            download_request = urllib.request.Request(best["link"], headers=_pexels_request_headers(api_key))
            with urllib.request.urlopen(download_request, timeout=60) as response:
                payload = response.read()
        except Exception:
            continue

        file_hash = hashlib.sha256(payload).hexdigest()
        if file_hash in used_file_hashes:
            if video_id is not None:
                used_video_ids.add(int(video_id))
            continue

        output_path.write_bytes(payload)
        used_file_hashes.add(file_hash)
        if video_id is not None:
            used_video_ids.add(int(video_id))
        return output_path if output_path.exists() else None

    return None


def _download_pexels_image(
    scene: ScenePlan,
    cache_dir: Path,
    *,
    api_key: str = "",
    used_photo_ids: set[int] | None = None,
    used_file_hashes: set[str] | None = None,
) -> Path | None:
    api_key = (api_key or pexels_api_key()).strip()
    if not api_key:
        return None

    used_photo_ids = used_photo_ids if used_photo_ids is not None else set()
    used_file_hashes = used_file_hashes if used_file_hashes is not None else set()

    slug = _cache_slug(scene)
    output_path = cache_dir / f"scene_{scene.index:04}_{slug}.jpg"
    if output_path.exists():
        file_hash = _file_hash(output_path)
        if file_hash not in used_file_hashes:
            used_file_hashes.add(file_hash)
            return output_path

    terms = extract_match_terms(scene)
    ranked_photos: list[tuple[float, dict]] = []
    for query in _pexels_search_queries(scene):
        for photo in _search_pexels_photos(query, api_key=api_key):
            metadata = _photo_metadata(photo)
            item_score = score_metadata(metadata, terms) + score_metadata(query, terms) * 0.5
            ranked_photos.append((item_score, photo))

    ranked_photos.sort(key=lambda item: item[0], reverse=True)
    seen_ids: set[int] = set()
    unique_ranked: list[dict] = []
    for _, photo in ranked_photos:
        photo_id = photo.get("id")
        if photo_id is None or photo_id in seen_ids:
            continue
        seen_ids.add(int(photo_id))
        unique_ranked.append(photo)

    for best_photo in unique_ranked:
        photo_id = best_photo.get("id")
        if photo_id is not None and int(photo_id) in used_photo_ids:
            continue

        src = best_photo.get("src") or {}
        image_url = src.get("large2x") or src.get("large") or src.get("original")
        if not image_url:
            continue

        try:
            download_request = urllib.request.Request(image_url, headers=_pexels_request_headers(api_key))
            with urllib.request.urlopen(download_request, timeout=60) as response:
                payload = response.read()
        except Exception:
            continue

        file_hash = hashlib.sha256(payload).hexdigest()
        if file_hash in used_file_hashes:
            if photo_id is not None:
                used_photo_ids.add(int(photo_id))
            continue

        output_path.write_bytes(payload)
        used_file_hashes.add(file_hash)
        if photo_id is not None:
            used_photo_ids.add(int(photo_id))
        return output_path if output_path.exists() else None

    return None


def _search_pexels_videos(query: str, *, api_key: str) -> list[dict]:
    url = "https://api.pexels.com/videos/search?" + urllib.parse.urlencode(
        {"query": query, "per_page": _PEXELS_RESULT_LIMIT, "orientation": "portrait"}
    )
    request = urllib.request.Request(url, headers=_pexels_request_headers(api_key))
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return []
    videos = payload.get("videos") or []
    return [video for video in videos if isinstance(video, dict)]


def _search_pexels_photos(query: str, *, api_key: str) -> list[dict]:
    url = "https://api.pexels.com/v1/search?" + urllib.parse.urlencode(
        {"query": query, "per_page": _PEXELS_RESULT_LIMIT, "orientation": "portrait"}
    )
    request = urllib.request.Request(url, headers=_pexels_request_headers(api_key))
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return []
    photos = payload.get("photos") or []
    return [photo for photo in photos if isinstance(photo, dict)]


def _video_metadata(video: dict) -> str:
    user = video.get("user") or {}
    user_name = user.get("name", "") if isinstance(user, dict) else ""
    return f"{video.get('url', '')} {user_name}"


def _photo_metadata(photo: dict) -> str:
    user = photo.get("photographer", "") or ""
    return f"{photo.get('alt', '')} {photo.get('url', '')} {user}"


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

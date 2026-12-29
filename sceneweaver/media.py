"""Stock imagery and fallback search."""

from __future__ import annotations

import json
import hashlib
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class VisualProviderError(RuntimeError):
    """A selected image-generation provider failed to produce its visual."""


def _request_json(url: str, headers: dict[str, str] | None = None) -> dict:
    from urllib.request import Request

    with urlopen(Request(url, headers=headers or {}), timeout=30) as response:
        result = json.loads(response.read().decode("utf-8"))
    if not isinstance(result, dict):
        raise ValueError("Stock provider returned an unexpected response.")
    return result


def _asset_cache_path(cache: Path, provider: str, cue: str, url: str) -> Path:
    digest = hashlib.sha256(f"{provider}\0{cue}\0{url}".encode()).hexdigest()
    return cache / "stock" / provider / f"{digest}.mp4"


def _search_cache(
    cache: Path, provider: str, cue: str, query, cache_variant: str = "",
) -> dict:
    digest = hashlib.sha256(
        f"{cue.casefold()}\0{cache_variant}".encode("utf-8")
    ).hexdigest()
    path = cache / "search" / provider / f"{digest}.json"
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if time.time() - saved["time"] < 24 * 60 * 60:
            return saved["payload"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    result = query()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps({
        "time": time.time(),
        "payload": result,
    }), encoding="utf-8")
    temporary.replace(path)
    return result


def _write_asset_metadata(path: Path, metadata: dict) -> None:
    path.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def _download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size:
        return destination
    temporary = destination.with_suffix(".part")
    try:
        with urlopen(url, timeout=90) as response, temporary.open("wb") as stream:
            total = int(response.headers.get("Content-Length", "0"))
            if total > 512 * 1024 * 1024:
                raise OSError("Stock footage is larger than the 512 MB download limit.")
            downloaded = 0
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                downloaded += len(block)
                if downloaded > 512 * 1024 * 1024:
                    raise OSError("Stock footage exceeded the 512 MB download limit.")
                stream.write(block)
        if temporary.stat().st_size == 0:
            raise OSError("Stock footage download was empty.")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _pixabay(cue: str, cache: Path, vertical: bool = False) -> Path | None:
    key = os.environ.get("PIXABAY_API_KEY", "").strip()
    if not key:
        return None
    params = urlencode({
        "key": key, "q": cue, "video_type": "all", "safesearch": "true",
        "per_page": 5,
        "orientation": "vertical" if vertical else "horizontal",
    })
    payload = _search_cache(
        cache, "pixabay", cue,
        lambda: _request_json(f"https://pixabay.com/api/videos/?{params}"),
        cache_variant="portrait" if vertical else "landscape",
    )
    hits = payload.get("hits", [])
    for hit in hits:
        videos = hit.get("videos", {})
        rendition = (
            videos.get("large") or videos.get("medium")
            or videos.get("small") or videos.get("tiny")
        )
        if rendition and rendition.get("url"):
            asset = _download(
                rendition["url"],
                _asset_cache_path(cache, "pixabay", cue, rendition["url"]),
            )
            _write_asset_metadata(asset, {
                "provider": "Pixabay",
                "source_url": hit.get("pageURL"),
                "creator": hit.get("user"),
                "creator_url": (
                    "https://pixabay.com/users/" + str(hit.get("user")) + "/"
                    if hit.get("user") else None
                ),
                "license": "Pixabay Content License",
                "license_url": "https://pixabay.com/service/license-summary/",
            })
            return asset
    return None


def _pexels(cue: str, cache: Path, vertical: bool = False) -> Path | None:
    key = os.environ.get("PEXELS_API_KEY", "").strip()
    if not key:
        return None
    params = urlencode({
        "query": cue,
        "per_page": 5,
        "orientation": "portrait" if vertical else "landscape",
    })
    payload = _search_cache(
        cache,
        "pexels",
        cue,
        lambda: _request_json(
            f"https://api.pexels.com/videos/search?{params}",
            {"Authorization": key},
        ),
        cache_variant="portrait" if vertical else "landscape",
    )
    videos = payload.get("videos", [])
    for video in videos:
        files = sorted(
            video.get("video_files", []),
            key=lambda item: (item.get("width", 0), item.get("height", 0)),
            reverse=True,
        )
        selected = next((item for item in files if item.get("link")), None)
        if selected:
            url = selected["link"]
            asset = _download(url, _asset_cache_path(cache, "pexels", cue, url))
            user = video.get("user", {})
            _write_asset_metadata(asset, {
                "provider": "Pexels",
                "source_url": video.get("url"),
                "creator": user.get("name"),
                "creator_url": user.get("url"),
                "license": "Pexels License",
                "license_url": "https://www.pexels.com/license/",
            })
            return asset
    return None


def _cloud_image(cue: str, cache: Path, provider: str,
                 vertical: bool = False) -> Path | None:
    """Download a free-tier generated image and retain it in the media cache."""
    import urllib.parse

    if provider == "pollinations":
        width, height = (768, 1344) if vertical else (1344, 768)
        prompt = urllib.parse.quote(f"{cue}, clean cinematic composition")
        url = (
            f"https://image.pollinations.ai/prompt/{prompt}"
            f"?width={width}&height={height}&nologo=true&enhance=true"
        )
        asset = cache / "cloud" / "pollinations" / (
            hashlib.sha256(
                f"{provider}\0{cue}\0{width}\0{height}".encode()
            ).hexdigest() + ".jpg"
        )
        try:
            return _download(url, asset)
        except (OSError, ValueError, TimeoutError) as error:
            status = getattr(error, "code", None)
            status_detail = f" (HTTP {status})" if status else ""
            if status == 402:
                raise VisualProviderError(
                    "Pollinations.ai rejected this image request with HTTP 402 "
                    "(Payment Required). The provider may require account access, "
                    "credits, or billing for this request. Check your Pollinations "
                    "access or switch to Simple visuals, stock, or local visuals; "
                    "retrying without changing access may fail again."
                ) from error
            raise VisualProviderError(
                "Pollinations.ai could not generate this scene image"
                f"{status_detail}. The provider may be temporarily unavailable; "
                "retry later or choose Simple visuals, stock, or local visuals."
            ) from error

    if provider == "huggingface":
        token = os.environ.get("HUGGINGFACE_API_KEY", "").strip()
        model = os.environ.get(
            "HUGGINGFACE_IMAGE_MODEL",
            "black-forest-labs/FLUX.1-schnell",
        ).strip()
        width, height = (576, 1024) if vertical else (1024, 576)
        request = Request(
            f"https://router.huggingface.co/hf-inference/models/{model}",
            data=json.dumps({"inputs": cue}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "image/png",
                **({"Authorization": f"Bearer {token}"} if token else {}),
            },
            method="POST",
        )
        asset = cache / "cloud" / "huggingface" / (
            hashlib.sha256(
                f"{provider}\0{cue}\0{width}\0{height}".encode()
            ).hexdigest() + ".png"
        )
        asset.parent.mkdir(parents=True, exist_ok=True)
        if asset.exists() and asset.stat().st_size:
            return asset
        try:
            with urlopen(request, timeout=90) as response:
                data = response.read()
            if not data:
                raise VisualProviderError(
                    "Hugging Face returned an empty image. Check model access "
                    "or choose Simple visuals / stock."
                )
            asset.write_bytes(data)
            return asset
        except VisualProviderError:
            raise
        except (OSError, ValueError, TimeoutError) as error:
            raise VisualProviderError(
                "Hugging Face image generation failed. Check the token, model "
                "access, and internet connection, or choose Simple visuals / stock."
            ) from error
    return None


def search_stock_cue(
    direction: str, cache: Path, provider: str = "auto", vertical: bool = False,
) -> Path | None:
    """Find a stock clip, preferring Pixabay before Pexels in automatic mode."""
    if provider not in {
        "pixabay", "pexels", "auto", "none", "local", "pollinations",
        "huggingface",
    }:
        raise ValueError(f"Unknown stock provider: {provider}")
    if provider in {"pollinations", "huggingface"}:
        image = _cloud_image(direction, cache, provider, vertical)
        if image is None:
            raise VisualProviderError(
                f"{provider} did not return an image. Choose Simple visuals or stock."
            )
        return image
    pixabay_search = lambda cue, root: _pixabay(cue, root, vertical)
    pexels_search = lambda cue, root: _pexels(cue, root, vertical)
    providers = {
        "pixabay": (pixabay_search,),
        "pexels": (pexels_search,),
        "auto": (pixabay_search, pexels_search),
        "none": (),
        "local": (),
    }[provider]
    errors = []
    for search in providers:
        try:
            result = search(direction, cache)
        except (OSError, ValueError, TimeoutError) as error:
            errors.append(str(error))
            continue
        if result:
            return result
    if errors:
        print(f"[stock] Search failed; using generated scenery: {'; '.join(errors)}",
              file=sys.stderr)
    return None

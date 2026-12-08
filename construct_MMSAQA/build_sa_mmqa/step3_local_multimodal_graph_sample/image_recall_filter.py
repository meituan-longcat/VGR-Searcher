"""Deterministic filters for images recalled from Wikimedia sources."""

from __future__ import annotations

import re
from typing import Any, Dict, Mapping, Optional
from urllib.parse import unquote, urlsplit, urlunsplit

_THUMB_WIDTH_RE = re.compile(r"^(\d+)px-", re.IGNORECASE)
_MAP_HELPER_FILENAMES = {"mapscaleline.svg", "invisible_square.svg"}
_LAYOUT_ASSET_FILENAMES = {
    "spacer.gif",
    "transparent.gif",
    "transparent_pixel.gif",
    "1x1.png",
    "1x1.gif",
}
_MEDIAWIKI_UI_PREFIXES = ("oojs_ui_icon_", "ambox_", "magnify-clip")


def parse_display_thumb_width(url: str) -> Optional[int]:
    """Return the requested width encoded in a Wikimedia thumbnail URL."""
    if not url:
        return None
    parts = urlsplit(url)
    if parts.netloc.casefold() != "upload.wikimedia.org" or "/thumb/" not in parts.path:
        return None
    match = _THUMB_WIDTH_RE.match(unquote(parts.path.rsplit("/", 1)[-1]))
    return int(match.group(1)) if match else None


def _derive_original_url(url: str) -> str:
    parts = urlsplit(url)
    path_parts = [part for part in parts.path.split("/") if part]
    if "thumb" not in path_parts:
        return url
    thumb_index = path_parts.index("thumb")
    if len(path_parts) <= thumb_index + 2:
        return url
    original_parts = path_parts[:thumb_index] + path_parts[thumb_index + 1 : -1]
    return urlunsplit(
        (parts.scheme, parts.netloc, "/" + "/".join(original_parts), "", "")
    )


def classify_recall_image(image: Mapping[str, Any]) -> Dict[str, Any]:
    """Classify only deterministic non-content assets and tiny displayed thumbnails."""
    urls = image.get("urls") or []
    first_url = str(urls[0]) if urls else ""
    width = parse_display_thumb_width(first_url)
    if width is not None and width < 48:
        return {
            "excluded": True,
            "reason": "tiny_display_thumbnail",
            "display_width": width,
        }

    original_url = _derive_original_url(first_url) or first_url
    filename = unquote(urlsplit(original_url).path.rsplit("/", 1)[-1]).casefold()
    if filename.startswith("bsicon_"):
        reason = "bsicon"
    elif filename.endswith("_pog.svg"):
        reason = "map_marker"
    elif filename in _MAP_HELPER_FILENAMES:
        reason = "map_helper"
    elif filename in _LAYOUT_ASSET_FILENAMES:
        reason = "layout_asset"
    elif filename.startswith(_MEDIAWIKI_UI_PREFIXES):
        reason = "mediawiki_ui"
    else:
        return {"excluded": False, "reason": None, "display_width": width}
    return {"excluded": True, "reason": reason, "display_width": width}

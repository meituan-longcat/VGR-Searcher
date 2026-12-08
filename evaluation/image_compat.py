"""Validate downloaded images and normalize small image dimensions."""

import base64
import hashlib
import io
import logging
import math
from PIL import Image

MIN_IMAGE_SIDE = 28
POLICY_VERSION = "image-placeholder-fallback-min28-v1"
logger = logging.getLogger("search_agent.images")


def downloaded_image_problem(raw):
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            if image.size == (1, 1):
                return "single_pixel_placeholder"
            if "A" in image.getbands() or "transparency" in image.info:
                if image.convert("RGBA").getchannel("A").getextrema()[1] == 0:
                    return "fully_transparent_placeholder"
            return None
    except Exception:
        return "invalid_image"


def ensure_min_image_side(img, min_side=MIN_IMAGE_SIDE, max_side=2048):
    """Upscale small images proportionally; pad when scaling exceeds the size bound."""
    (w, h) = img.size
    if min(w, h) >= min_side:
        return img
    ratio = min_side / min(w, h)
    if max(w, h) * ratio <= (max_side or 2048):
        return img.resize(
            (math.ceil(w * ratio), math.ceil(h * ratio)), Image.Resampling.LANCZOS
        )
    canvas = Image.new("RGB", (max(w, min_side), max(h, min_side)), "white")
    canvas.paste(img, ((canvas.width - w) // 2, (canvas.height - h) // 2))
    return canvas


def prepare_image_messages(messages):
    (result, events, memo) = (list(messages), [], {})
    for mi, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        parts = None
        for pi, part in enumerate(content):
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, dict) else None
            if not isinstance(url, str) or not url.startswith("data:image/"):
                continue
            if url not in memo:
                memo[url] = _prepare_url(url)
            (new_url, event) = memo[url]
            if event is None:
                continue
            if parts is None:
                parts = list(content)
                result[mi] = dict(message, content=parts)
            parts[pi] = dict(part, image_url=dict(image, url=new_url))
            events.append(
                dict(event, message_index=mi, part_index=pi, policy=POLICY_VERSION)
            )
    if events:
        logger.info("Image request compatibility: %s", events)
    return (result if events else messages, events)


def _prepare_url(url):
    try:
        (header, encoded) = url.split(",", 1)
        if not header.endswith(";base64"):
            return (url, None)
        raw = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            if min(image.size) >= MIN_IMAGE_SIDE:
                return (url, None)
            original_size = image.size
            resized = ensure_min_image_side(image.convert("RGB"))
            buf = io.BytesIO()
            resized.save(buf, "JPEG", quality=90)
            data = buf.getvalue()
            return (
                "data:image/jpeg;base64," + base64.b64encode(data).decode(),
                {
                    "input_size": list(original_size),
                    "output_size": list(resized.size),
                    "input_sha256": hashlib.sha256(raw).hexdigest(),
                    "output_sha256": hashlib.sha256(data).hexdigest(),
                },
            )
    except Exception:
        return (url, None)

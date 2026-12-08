"""Reject binary content before constructing text extraction requests."""

import base64
import binascii
import json
import re

NO_TEXT_MESSAGE = "This URL does not contain extractable text for LinkReader (image or binary content). Use ImageRead for images, or provide a text webpage URL."


def is_binary_content(value):
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError:
            return True
    if isinstance(value, dict):
        return any((is_binary_content(v) for v in value.values()))
    if isinstance(value, list):
        return any((is_binary_content(v) for v in value))
    if not isinstance(value, str):
        return False
    prefix = value[:8192].lstrip()
    if re.match(
        "data:(?:image/|audio/|video/|application/(?:octet-stream|pdf|zip))",
        prefix,
        re.I,
    ):
        return True
    if prefix.startswith(("%PDF-", "PK\x03\x04", "\x89PNG", "GIF87a", "GIF89a", "ÿØÿ")):
        return True
    probe = prefix[:4096]
    if (
        probe
        and sum((ord(c) < 32 and c not in "\r\n\t" for c in probe)) / len(probe) > 0.01
    ):
        return True
    if prefix.startswith(("{", "[")) and len(value) <= 1024 * 1024:
        try:
            return is_binary_content(json.loads(value))
        except (ValueError, RecursionError):
            return False
    encoded = re.match("[A-Za-z0-9+/\\r\\n]+={0,2}", probe)
    if encoded and len(encoded[0]) >= 256:
        chunk = re.sub("\\s", "", encoded[0])
        chunk = chunk[: len(chunk) // 4 * 4]
        try:
            decoded = base64.b64decode(chunk, validate=True)
            text = decoded.decode("utf-8")
            return (
                bool(text)
                and sum((ord(c) < 32 and c not in "\r\n\t" for c in text)) / len(text)
                > 0.01
            )
        except UnicodeDecodeError:
            return True
        except (ValueError, binascii.Error):
            pass
    return False


def is_non_text_page(page):
    extra = page.get("extra") or {}
    if isinstance(extra, dict) and extra.get("content_kind") in (
        "image",
        "audio",
        "video",
        "binary",
    ):
        return True
    return any(
        (
            is_binary_content(page.get(key))
            for key in ("text", "content", "body", "markdown")
        )
    )

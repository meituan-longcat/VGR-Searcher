"""Resolve public Wikimedia image references without a private image index."""

import hashlib
import os
import json
import time
from pathlib import Path
from urllib.parse import unquote, urlsplit, urlunsplit

import requests


def normalize_url(url):
    value = str(url or "").strip()
    if value.startswith("//"):
        value = "https:" + value
    parts = urlsplit(value)
    return urlunsplit(("https", parts.netloc.lower(), parts.path, parts.query, ""))


def derive_original_url(url: str) -> str:
    """Return original Wikimedia file URL for either a thumb or original URL."""
    normalized = normalize_url(url)
    parts = urlsplit(normalized)
    path_parts = [p for p in parts.path.split("/") if p]
    if "thumb" not in path_parts:
        return normalized
    thumb_index = path_parts.index("thumb")
    if len(path_parts) <= thumb_index + 2:
        return normalized
    original_parts = path_parts[:thumb_index] + path_parts[thumb_index + 1 : -1]
    return urlunsplit(
        (parts.scheme, parts.netloc, "/" + "/".join(original_parts), "", "")
    )


class PublicImageResolver:
    def resolve(self, image):
        for value in image.get("urls", []):
            url = normalize_url(value)
            parts = urlsplit(url)
            if parts.hostname == "upload.wikimedia.org":
                original = derive_original_url(url)
                if original.lower().endswith(".svg"):
                    if "/thumb/" not in parts.path:
                        continue
                else:
                    url = original
            elif not (
                parts.hostname == "en.wikipedia.org"
                and parts.path.startswith("/wiki/Special:FilePath/")
            ):
                continue
            return dict(
                resolved=True,
                image_key=hashlib.sha256(derive_original_url(url).encode()).hexdigest(),
                selected_url=url,
                public_image_url=url,
            )
        return dict(
            resolved=False, image_key=None, selected_url=None, public_image_url=None
        )

    def resolve_many(self, images):
        results = {}
        for image in images:
            result = self.resolve(image)
            if result["resolved"]:
                results[str(image.get("image_id") or "")] = result
        return results

    def close(self):
        pass


_HTTP_HEADERS = {"User-Agent": "MMSAQA/0.1 (public Wikimedia question construction)"}
_THUMB_WIDTHS = (20, 40, 60, 120, 250, 330, 500, 960, 1280)


def public_download_url(url, timeout):
    """Ask MediaWiki for a standard thumbnail, including files smaller than 1280px."""
    parts = urlsplit(url)
    if parts.hostname == "en.wikipedia.org" and parts.path.startswith(
        "/wiki/Special:FilePath/"
    ):
        filename = unquote(parts.path.split("/wiki/Special:FilePath/", 1)[1])
    elif parts.hostname in ("upload.wikimedia.org", "thumb.wikimedia.org"):
        filename = unquote(urlsplit(derive_original_url(url)).path.rsplit("/", 1)[-1])
    else:
        return url
    params = dict(
        action="query", format="json", redirects=1, prop="imageinfo", iiprop="url|size",
        iiurlwidth=1280, titles="File:" + filename,
    )
    for _ in range(2):
        with requests.get(
            "https://en.wikipedia.org/w/api.php", params=params,
            headers=_HTTP_HEADERS, timeout=timeout,
        ) as response:
            response.raise_for_status()
            pages = response.json().get("query", {}).get("pages", {})
        info = next(
            (page["imageinfo"][0] for page in pages.values() if page.get("imageinfo")),
            None,
        )
        if not info:
            raise ValueError("Public Wikimedia file is unavailable: " + filename)
        thumb = info.get("thumburl")
        if thumb and "/thumb/" in urlsplit(thumb).path:
            return thumb
        widths = [w for w in _THUMB_WIDTHS if w < info.get("width", 0)]
        if not widths or params["iiurlwidth"] == max(widths):
            return info["url"]
        params["iiurlwidth"] = max(widths)
    return info.get("thumburl") or info["url"]


def download_image_bytes(url, timeout):
    """Cache verified image bytes across candidates and honor retry intervals."""
    import io
    import tempfile
    from PIL import Image

    folder = os.environ.get("MMSA_IMAGE_CACHE")
    cached = (
        Path(folder) / (hashlib.sha256(url.encode()).hexdigest() + ".img")
        if folder else None
    )
    if cached and cached.is_file():
        data = cached.read_bytes()
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            return data
        except (OSError, ValueError):
            cached.unlink(missing_ok=True)
    cooldown = cached.with_suffix(".retry.json") if cached else None
    if cooldown and cooldown.is_file():
        try:
            remaining = json.loads(cooldown.read_text())["until"] - time.time()
        except (ValueError, KeyError, TypeError):
            remaining = 0
        if remaining > 0:
            response = requests.Response()
            response.status_code, response.url = 429, url
            response.headers["Retry-After"] = str(int(remaining) + 1)
            response.raise_for_status()
        cooldown.unlink(missing_ok=True)
    try:
        selected = public_download_url(url, timeout)
        with requests.get(selected, headers=_HTTP_HEADERS, timeout=timeout) as response:
            response.raise_for_status()
            data = response.content
    except requests.HTTPError as error:
        response = error.response
        if cooldown and response.status_code == 429:
            from email.utils import parsedate_to_datetime
            retry = response.headers.get("Retry-After", "60")
            try:
                seconds = float(retry)
            except ValueError:
                try:
                    seconds = max(
                        0, parsedate_to_datetime(retry).timestamp() - time.time()
                    )
                except (TypeError, ValueError, OverflowError):
                    seconds = 60
            cooldown.parent.mkdir(parents=True, exist_ok=True)
            cooldown.write_text(json.dumps({"until": time.time() + max(1, seconds)}))
        raise
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
    if cached:
        cached.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cached.parent, delete=False) as stream:
            stream.write(data)
            temporary = Path(stream.name)
        temporary.replace(cached)
    return data

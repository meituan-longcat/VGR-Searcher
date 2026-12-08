#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenAI-compatible LLM client for local MMQA QA generation."""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests



def extract_json_string(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    if text.startswith("[") and text.endswith("]"):
        return text
    start_obj = text.find("{")
    end_obj = text.rfind("}")
    if start_obj >= 0 and end_obj > start_obj:
        return text[start_obj : end_obj + 1]
    start_arr = text.find("[")
    end_arr = text.rfind("]")
    if start_arr >= 0 and end_arr > start_arr:
        return text[start_arr : end_arr + 1]
    return text


def parse_json_response(text: str) -> Dict[str, Any]:
    payload = extract_json_string(text)
    if not payload:
        raise ValueError("empty model response")
    parsed = json.loads(payload)
    if isinstance(parsed, list):
        if not parsed:
            raise ValueError("empty json list")
        parsed = parsed[0]
    if not isinstance(parsed, dict):
        raise ValueError("model response is not a json object")
    return parsed


class LLMClient:
    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        timeout: int = 600,
    ) -> None:
        self.model = model or os.environ["MMSA_TEACHER_MODEL"]
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.base_url = (
            base_url or os.getenv("OPENAI_BASE_URL") or ""
        ).rstrip("/")
        if not self.base_url:
            raise ValueError("Set OPENAI_BASE_URL to a chat-completions API base URL")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.last_image_paths: List[str] = []

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _post_chat(self, messages: List[Dict[str, Any]]) -> str:
        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "temperature": self.temperature,
            "top_p": 0.95,
            "max_tokens": self.max_tokens,
        }
        last_error = None
        for attempt in range(3):
            try:
                response = requests.post(
                    self.endpoint, headers=headers, json=data, timeout=self.timeout
                )
                response.raise_for_status()
                result = response.json()
                message = result.get("choices", [{}])[0].get("message", {})
                content = (message.get("content") or "").strip()
                if content:
                    return content
                last_error = "empty content"
            except Exception as exc:
                last_error = type(exc).__name__
            if attempt < 2:
                time.sleep(2)
        raise RuntimeError(f"LLM request failed: {last_error}")

    def chat(self, prompt: str) -> str:
        return self._post_chat([{"role": "user", "content": prompt}])

    def _download_image(self, image_url: str, image_cache_dir: Path) -> Path:
        from image_url_resolver import download_image_bytes
        from PIL import Image
        import io

        image_cache_dir.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(image_url.encode("utf-8")).hexdigest()
        raw_path = image_cache_dir / f"{key}.img"
        meta_path = image_cache_dir / f"{key}.json"
        if raw_path.is_file() and meta_path.is_file():
            return raw_path
        data = download_image_bytes(image_url, self.timeout)
        with Image.open(io.BytesIO(data)) as image:
            content_type = Image.MIME.get(image.format, "application/octet-stream")
        raw_path.write_bytes(data)
        meta_path.write_text(
            json.dumps(dict(source_url=image_url, content_type=content_type,
                            bytes=len(data), path=str(raw_path)), sort_keys=True),
            encoding="utf-8",
        )
        return raw_path

    def _image_to_data_url(self, image_path: Path) -> str:
        content_type = mimetypes.guess_type(str(image_path))[0] or "image/jpeg"
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return f"data:{content_type};base64,{encoded}"

    def _prepare_image_for_vlm(
        self,
        image_path: Path,
        image_cache_dir: Path,
        max_side: int = 1280,
        max_bytes: int = 2 * 1024 * 1024,
    ) -> Path:
        """Resize and JPEG-compress an image before embedding it in a VLM request."""
        from PIL import Image, ImageOps

        stat = image_path.stat()
        cache_key = hashlib.sha256(
            f"{image_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:{max_side}:{max_bytes}".encode(
                "utf-8"
            )
        ).hexdigest()
        prepared_path = image_cache_dir / f"{cache_key}.vlm.jpg"
        if prepared_path.exists() and prepared_path.stat().st_size <= max_bytes:
            return prepared_path

        with Image.open(str(image_path)) as opened:
            opened.seek(0)
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            quality = 85
            image.save(
                str(prepared_path), format="JPEG", quality=quality, optimize=True
            )
            while prepared_path.stat().st_size > max_bytes and quality > 45:
                quality -= 10
                image.save(
                    str(prepared_path), format="JPEG", quality=quality, optimize=True
                )
            while prepared_path.stat().st_size > max_bytes and max(image.size) > 640:
                image.thumbnail(
                    (
                        max(640, int(image.width * 0.8)),
                        max(640, int(image.height * 0.8)),
                    ),
                    Image.Resampling.LANCZOS,
                )
                image.save(str(prepared_path), format="JPEG", quality=55, optimize=True)
        return prepared_path

    def chat_multimodal(
        self,
        prompt: str,
        image_urls: List[str],
        image_cache_dir: Optional[str] = None,
    ) -> str:
        cache_dir = Path(image_cache_dir or "/tmp/local_mmqa_vlm_images")
        self.last_image_paths = []
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for image_url in image_urls:
            if not image_url:
                continue
            downloaded_path = self._download_image(image_url, cache_dir)
            image_path = self._prepare_image_for_vlm(downloaded_path, cache_dir)
            self.last_image_paths.append(str(image_path))
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": self._image_to_data_url(image_path)},
                }
            )
        return self._post_chat([{"role": "user", "content": content}])

    def generate_json(self, prompt: str) -> Dict[str, Any]:
        return parse_json_response(self.chat(prompt))

    def generate_json_multimodal(
        self,
        prompt: str,
        image_urls: List[str],
        image_cache_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        return parse_json_response(
            self.chat_multimodal(prompt, image_urls, image_cache_dir=image_cache_dir)
        )


def validation_model():
    return os.environ.get("MMSA_VALIDATION_MODEL") or os.environ["MMSA_TEACHER_MODEL"]


def validation_client(**options):
    base = os.environ.get("MMSA_VALIDATION_BASE_URL") or os.environ["OPENAI_BASE_URL"]
    key = os.environ.get("MMSA_VALIDATION_API_KEY")
    if key is None and base.rstrip("/") != os.environ["OPENAI_BASE_URL"].rstrip("/"):
        key = ""
    return LLMClient(model=validation_model(), base_url=base, api_key=key, **options)

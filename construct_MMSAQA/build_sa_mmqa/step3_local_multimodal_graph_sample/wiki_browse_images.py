"""Collect Wikimedia image references from raw Wiki browse responses."""

from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional
from urllib.parse import quote, urlsplit, urlunsplit


from image_recall_filter import classify_recall_image, parse_display_thumb_width

_MARKDOWN_IMAGE_RE = re.compile(
    r'!\[[^\]]*\]\(((?:https?://)(?:[^\s()]|\([^)]*\))+)(?:\s+"[^"]*")?\)'
)


def wiki_url_for_entity(entity_id: str) -> str:
    """Build the English Wikipedia page URL represented by a graph entity ID."""
    title = str(entity_id or "").lstrip("/").replace(" ", "_")
    return "https://en.wikipedia.org/wiki/" + quote(title, safe="/")


def normalize_browse_image_url(url: str) -> Optional[str]:
    """Canonicalize an upload.wikimedia.org URL and discard tracking parameters."""
    value = html.unescape(str(url or "")).replace(r"\&", "&").strip()
    parts = urlsplit(value)
    host = parts.netloc.casefold()
    if host == "upload.wikimedia.org":
        return urlunsplit(("https", host, parts.path, "", ""))
    if host == "en.wikipedia.org" and parts.path.startswith("/wiki/Special:FilePath/"):
        return urlunsplit(("https", host, parts.path, parts.query, ""))
    return None


def extract_browse_images(text: str, context_chars: int = 300) -> List[Dict[str, Any]]:
    """Extract ordered Markdown image occurrences from a raw browse text response."""
    rows: List[Dict[str, Any]] = []
    source = text or ""
    for index, match in enumerate(_MARKDOWN_IMAGE_RE.finditer(source)):
        raw_url = match.group(1)
        normalized = normalize_browse_image_url(raw_url)
        if not normalized:
            continue
        start = max(0, match.start() - context_chars)
        end = min(len(source), match.end() + context_chars)
        rows.append(
            {
                "raw_url": raw_url,
                "normalized_url": normalized,
                "urls": [normalized],
                "display_width": parse_display_thumb_width(normalized),
                "occurrence_index": index,
                "nearby_text": source[start:end],
                "filter_result": classify_recall_image({"urls": [normalized]}),
            }
        )
    return rows


class RawWikiBrowseClient:
    """Read article evidence from the local public-dump database."""

    def __init__(self, database=None):
        self.database = Path(database or os.environ["MMSA_PAGES_DB"]).resolve()

    def fetch(self, entity_id):
        import sqlite3
        from urllib.parse import unquote

        entity = "/" + unquote(str(entity_id).lstrip("/")).replace(" ", "_")
        with sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True) as db:
            row = db.execute(
                "SELECT title, text, revision_id FROM pages WHERE entity=?", (entity,)
            ).fetchone()
        url = wiki_url_for_entity(entity)
        return dict(
            requested_entity_id=entity_id,
            requested_url=url,
            returned_url=url,
            returned_title=row[0] if row else "",
            raw_parsed_text=row[1] if row else "",
            revision_id=row[2] if row else None,
            status="ok" if row else "failed",
            error="" if row else "page absent from dump",
            browse_attempts=[
                dict(backend="wikipedia_dump", status="ok" if row else "failed")
            ],
        )


class RawBrowseCache:
    """Process-local retry guard backed by an atomically rewritten JSONL cache."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.rows: Dict[str, Dict[str, Any]] = {}
        self.attempted_this_run = set()
        self.malformed_line_count = 0
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    self.rows[row["requested_entity_id"]] = row
                except (json.JSONDecodeError, KeyError, TypeError):
                    self.malformed_line_count += 1

    def get_or_fetch(
        self, entity_id: str, client: RawWikiBrowseClient
    ) -> Dict[str, Any]:
        cached = self.rows.get(entity_id)
        if cached and (
            cached.get("status") == "ok" or entity_id in self.attempted_this_run
        ):
            return cached
        self.attempted_this_run.add(entity_id)
        row = client.fetch(entity_id)
        self.rows[entity_id] = row
        self.flush()
        return row

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(self.path.suffix + ".tmp")
        lines = [
            json.dumps(self.rows[key], ensure_ascii=False, sort_keys=True)
            for key in sorted(self.rows)
        ]
        temp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        os.replace(str(temp), str(self.path))

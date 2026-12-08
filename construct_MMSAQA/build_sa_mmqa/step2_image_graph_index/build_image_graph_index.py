"""Build an image graph index from public captions and links."""

from __future__ import annotations

import hashlib

import json

import os

import sqlite3

import sys

from typing import Any, Dict, List, Optional, Set

from urllib.parse import unquote, urlsplit, urlunsplit


def wiki_url_to_url_unified(url: Any) -> Optional[str]:
    """Normalize an enwiki URL/path to text-graph url_unified format: /Title_With_Underscores."""
    if not url or not isinstance(url, str):
        return None
    value = url.strip()
    if not value:
        return None

    if value.startswith("//"):
        value = "https:" + value

    title: Optional[str] = None
    if value.startswith("http://") or value.startswith("https://"):
        parts = urlsplit(value)
        host = parts.netloc.lower()
        if host != "en.wikipedia.org":
            return None
        path = parts.path
        if not path.startswith("/wiki/"):
            return None
        title = path[len("/wiki/") :]
    elif value.startswith("/wiki/"):
        title = value[len("/wiki/") :].split("#", 1)[0].split("?", 1)[0]
    elif value.startswith("/"):
        title = value[1:].split("#", 1)[0].split("?", 1)[0]
    else:
        title = value.split("#", 1)[0].split("?", 1)[0]

    title = unquote(title or "").strip().replace(" ", "_")
    if not title:
        return None
    if title.startswith(
        (
            "File:",
            "Image:",
            "Special:",
            "Category:",
            "Wikipedia:",
            "Help:",
            "Template:",
            "Talk:",
            "Portal:",
            "Module:",
        )
    ):
        return None
    if title == "Main_Page":
        return None
    return "/" + title.lstrip("/")


def normalize_image_url(url: Any) -> Optional[str]:
    """Normalize public image references while preserving rendering parameters."""
    if not url or not isinstance(url, str):
        return None
    value = url.strip()
    if not value or value.startswith("data:"):
        return None
    if value.startswith("//"):
        value = "https:" + value
    parts = urlsplit(value)
    if not parts.netloc:
        return None
    scheme = "https" if parts.scheme in {"http", "https"} else parts.scheme
    return urlunsplit((scheme, parts.netloc.lower(), parts.path, parts.query, ""))


def stable_image_id(source: str, caption: str, urls: List[str]) -> str:
    payload = json.dumps(
        {"source": source, "caption": caption, "urls": sorted(urls)},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        PRAGMA temp_store=FILE;

        CREATE TABLE IF NOT EXISTS entities (
            source_url TEXT PRIMARY KEY,
            page_id TEXT,
            wikidata_id TEXT,
            title TEXT,
            image_count INTEGER NOT NULL,
            image_edge_count INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS image_evidence (
            image_id TEXT PRIMARY KEY,
            source_url TEXT NOT NULL,
            urls_json TEXT NOT NULL,
            caption TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS image_edges (
            source_url TEXT NOT NULL,
            target_url TEXT NOT NULL,
            image_id TEXT NOT NULL,
            PRIMARY KEY (source_url, target_url, image_id)
        );

        CREATE INDEX IF NOT EXISTS idx_image_edges_source ON image_edges(source_url);
        CREATE INDEX IF NOT EXISTS idx_image_edges_target ON image_edges(target_url);
        CREATE INDEX IF NOT EXISTS idx_image_edges_pair ON image_edges(source_url, target_url);
        CREATE INDEX IF NOT EXISTS idx_image_evidence_source ON image_evidence(source_url);
        """
    )
    conn.commit()


def build_index(files: List[str], sqlite_path: str, commit_every: int) -> Dict[str, int]:
    """Stream one record per article into the evidence and adjacency tables."""
    sqlite_path = os.path.abspath(sqlite_path)
    if os.path.exists(sqlite_path):
        raise FileExistsError(sqlite_path)
    os.makedirs(os.path.dirname(sqlite_path), exist_ok=True)

    stats = {
        "files": len(files),
        "lines": 0,
        "pages": 0,
        "pages_with_images": 0,
        "pages_with_valid_edges": 0,
        "image_evidence": 0,
        "image_evidence_without_links": 0,
        "image_edges": 0,
        "bad_json": 0,
        "skipped_no_source": 0,
        "skipped_images": 0,
    }

    conn = sqlite3.connect(sqlite_path)
    try:
        init_db(conn)
        cur = conn.cursor()
        pending = 0

        for file_index, path in enumerate(files, 1):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    stats["lines"] += 1
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        stats["bad_json"] += 1
                        continue

                    source = wiki_url_to_url_unified(rec.get("url"))
                    if not source:
                        stats["skipped_no_source"] += 1
                        continue
                    stats["pages"] += 1

                    page_image_ids: Set[str] = set()
                    page_edge_count = 0
                    images = rec.get("images") or []
                    for image in images:
                        if not isinstance(image, dict):
                            continue
                        caption = (image.get("caption") or "").strip()
                        raw_links = image.get("links") or []
                        raw_urls = image.get("urls") or []
                        urls: List[str] = []
                        for raw_url in raw_urls:
                            normalized = normalize_image_url(raw_url)
                            if normalized and normalized not in urls:
                                urls.append(normalized)
                        if not caption or not urls:
                            stats["skipped_images"] += 1
                            continue

                        targets: List[str] = []
                        for link in raw_links:
                            if not isinstance(link, dict):
                                continue
                            target = wiki_url_to_url_unified(link.get("url"))
                            if target and target != source and target not in targets:
                                targets.append(target)

                        image_id = stable_image_id(source, caption, urls)
                        cur.execute(
                            "INSERT OR IGNORE INTO image_evidence(image_id, source_url, urls_json, caption) VALUES (?, ?, ?, ?)",
                            (
                                image_id,
                                source,
                                json.dumps(urls, ensure_ascii=False),
                                caption,
                            ),
                        )
                        if cur.rowcount:
                            stats["image_evidence"] += 1
                            if not targets:
                                stats["image_evidence_without_links"] += 1
                        page_image_ids.add(image_id)

                        for target in targets:
                            cur.execute(
                                "INSERT OR IGNORE INTO image_edges(source_url, target_url, image_id) VALUES (?, ?, ?)",
                                (source, target, image_id),
                            )
                            if cur.rowcount:
                                stats["image_edges"] += 1
                                page_edge_count += 1
                        pending += 1
                        if pending >= commit_every:
                            conn.commit()
                            pending = 0

                    if page_image_ids:
                        stats["pages_with_images"] += 1
                        cur.execute(
                            "INSERT INTO entities VALUES (?,?,?,?,?,?)",
                            (source, rec.get("id"), rec.get("wikidata_id"), rec.get("title"),
                             len(page_image_ids), page_edge_count),
                        )
                    if page_edge_count:
                        stats["pages_with_valid_edges"] += 1

            print(
                f"[{file_index}/{len(files)}] pages={stats['pages']} "
                f"evidence={stats['image_evidence']} edges={stats['image_edges']}",
                file=sys.stderr,
                flush=True,
            )

        conn.commit()
    finally:
        conn.close()
    return stats

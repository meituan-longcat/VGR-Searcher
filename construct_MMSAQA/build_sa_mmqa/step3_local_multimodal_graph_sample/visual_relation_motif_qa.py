"""Image graph storage and public image resolution."""

from __future__ import annotations



import json

from typing import Any, Dict, List, Mapping, Sequence, Tuple

from urllib.parse import urlsplit

from image_metadata_similarity import is_page_level_long_caption

from three_hop_visual_qa import (
    PublicImageResolver,
    VisualGraphStore,
    _dedupe_images,
    classify_recall_image,
    eligible_entity,
)


class MotifGraphStore(VisualGraphStore):
    """Bounded indexed queries returning image-centered local references."""

    @staticmethod
    def _urls(value: Any) -> List[str]:
        try:
            parsed = json.loads(value or "[]")
        except (TypeError, json.JSONDecodeError):
            return []
        return [str(url) for url in parsed if url]

    def incident_references(
        self, entity: str, limit: int = 4000
    ) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT 'outgoing' AS direction, e.source_url, e.image_id, e.target_url, "
            "i.urls_json, i.caption FROM image_edges e JOIN image_evidence i ON i.image_id=e.image_id "
            "WHERE e.source_url=? ORDER BY e.image_id,e.target_url LIMIT ?",
            (entity, limit),
        ).fetchall()
        incoming = self.conn.execute(
            "SELECT 'incoming' AS direction, e.source_url, e.image_id, e.target_url, "
            "i.urls_json, i.caption FROM image_edges e JOIN image_evidence i ON i.image_id=e.image_id "
            "WHERE e.target_url=? ORDER BY e.source_url,e.image_id LIMIT ?",
            (entity, limit),
        ).fetchall()
        rows.extend(incoming)
        grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for row in rows:
            urls = self._urls(row["urls_json"])
            if not any(
                urlsplit(url).netloc.casefold() == "upload.wikimedia.org"
                for url in urls
            ):
                continue
            if classify_recall_image({"urls": urls}).get("excluded"):
                continue
            if is_page_level_long_caption(row["caption"]):
                continue
            key = (str(row["direction"]), str(row["image_id"]))
            item = grouped.setdefault(
                key,
                {
                    "image_id": str(row["image_id"]),
                    "source_url": str(row["source_url"]),
                    "urls": urls,
                    "caption": str(row["caption"] or ""),
                    "entities": set(),
                    "direction": str(row["direction"]),
                    "anchor_candidates": set(),
                },
            )
            item["entities"].add(str(row["target_url"]))
            if str(row["direction"]) == "incoming":
                item["anchor_candidates"].add(str(row["source_url"]))
            elif str(row["target_url"]) != entity:
                item["anchor_candidates"].add(str(row["target_url"]))
        output = []
        for item in grouped.values():
            item["entities"] = sorted(item["entities"])
            item["anchor_candidates"] = sorted(
                value
                for value in item["anchor_candidates"]
                if value != entity
                and eligible_entity(value)
                and ":" not in value.lstrip("/")
            )
            if item["anchor_candidates"]:
                output.append(item)
        return output

    def anchor_images(self, entity: str, limit: int = 200) -> List[Dict[str, Any]]:
        outgoing = self.source_images(entity, limit=limit)
        for row in outgoing:
            row["retrieval_mode"] = "source_images"
        incoming = self.reverse_images(entity, limit=limit)
        for row in incoming:
            row["retrieval_mode"] = "reverse_images"
        return _dedupe_images(outgoing + incoming)


def _resolve_rows(
    rows: Sequence[Mapping[str, Any]], resolver: PublicImageResolver, limit: int
) -> List[Dict[str, Any]]:
    unique = _dedupe_images(rows)
    resolutions = resolver.resolve_many(unique)
    output, seen = [], set()
    for row in unique:
        resolved = resolutions.get(str(row["image_id"])) or {}
        if not resolved.get("resolved"):
            resolved = resolver.resolve(row)
        if not resolved.get("resolved"):
            continue
        item = {**dict(row), **resolved}
        image_key = str(item.get("image_key") or "")
        if not image_key or image_key in seen:
            continue
        seen.add(image_key)
        output.append(item)
        if len(output) >= limit:
            break
    return output

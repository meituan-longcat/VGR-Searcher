#!/usr/bin/env python3
"""Cheap text/graph priors for ranking visually related image references."""

from __future__ import annotations

import html
import hashlib
import math
import re
from collections import Counter
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    TypeVar,
)


_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
    "view",
    "image",
    "photo",
    "photograph",
}
_PAGE_CAPTION_CUES = (
    "from left to right",
    "from top to bottom",
    "top row",
    "bottom row",
    "clockwise from",
)
T = TypeVar("T")


def is_page_level_long_caption(value: Any) -> bool:
    """Detect long enumerative text describing a page/gallery rather than one image."""
    text = html.unescape(str(value or "")).strip()
    if len(text) < 500:
        return False
    lowered = text.casefold()
    structural = (
        text.count("\n") >= 3
        or text.count(";") >= 5
        or any(cue in lowered for cue in _PAGE_CAPTION_CUES)
    )
    return len(text) >= 1200 or structural


def caption_tokens(value: Any) -> List[str]:
    text = html.unescape(str(value or "")).casefold()
    return [
        token
        for token in _TOKEN_RE.findall(text)
        if len(token) > 1 and token not in _STOPWORDS
    ]


def caption_similarity(left: Any, right: Any) -> float:
    """Cosine similarity over cheap log-scaled raw-caption term frequencies."""
    a, b = Counter(caption_tokens(left)), Counter(caption_tokens(right))
    if not a or not b:
        return 0.0
    keys = set(a) | set(b)
    av = {key: 1.0 + math.log(a[key]) for key in a}
    bv = {key: 1.0 + math.log(b[key]) for key in b}
    dot = sum(av.get(key, 0.0) * bv.get(key, 0.0) for key in keys)
    norm_a = math.sqrt(sum(value * value for value in av.values()))
    norm_b = math.sqrt(sum(value * value for value in bv.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def image_entities(
    image: Mapping[str, Any], exclude: Optional[Iterable[str]] = None
) -> Set[str]:
    values = {str(image.get("source_url") or image.get("source_entity") or "")}
    values.update(
        str(value)
        for value in image.get("entities") or image.get("linked_entities") or []
    )
    values.discard("")
    values.difference_update(str(value) for value in exclude or [])
    return values


def _as_types(value: Any) -> Set[str]:
    if isinstance(value, (list, tuple, set)):
        return {str(item) for item in value if str(item)}
    return {str(value)} if value else set()


def image_types(
    image: Mapping[str, Any],
    entity_meta: Optional[Mapping[str, Mapping[str, Any]]] = None,
    exclude: Optional[Iterable[str]] = None,
) -> Set[str]:
    entity_meta = entity_meta or {}
    result: Set[str] = set()
    for entity in image_entities(image, exclude=exclude):
        result.update(_as_types((entity_meta.get(entity) or {}).get("p31")))
    return result


def jaccard(left: Set[str], right: Set[str]) -> float:
    union = left | right
    return len(left & right) / float(len(union)) if union else 0.0


def metadata_similarity(
    target: Mapping[str, Any],
    candidate: Mapping[str, Any],
    exclude_entities: Optional[Iterable[str]] = None,
    entity_meta: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, float]:
    caption = caption_similarity(target.get("caption"), candidate.get("caption"))
    entity = jaccard(
        image_entities(target, exclude=exclude_entities),
        image_entities(candidate, exclude=exclude_entities),
    )
    target_types = image_types(
        target, entity_meta=entity_meta, exclude=exclude_entities
    )
    candidate_types = image_types(
        candidate, entity_meta=entity_meta, exclude=exclude_entities
    )
    type_score = jaccard(target_types, candidate_types)

    weighted = [(caption, 0.6), (entity, 0.2)]
    if target_types and candidate_types:
        weighted.append((type_score, 0.2))
    weight_sum = sum(weight for _, weight in weighted)
    score = sum(value * weight for value, weight in weighted) / weight_sum
    return {
        "score": round(score, 6),
        "caption_similarity": round(caption, 6),
        "entity_similarity": round(entity, 6),
        "entity_type_similarity": round(type_score, 6),
    }


def rank_images_by_metadata(
    target: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    exclude_entities: Optional[Iterable[str]] = None,
    entity_meta: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    output = []
    for raw in candidates:
        if is_page_level_long_caption(raw.get("caption")):
            continue
        row = dict(raw)
        row["metadata_similarity"] = metadata_similarity(
            target,
            row,
            exclude_entities=exclude_entities,
            entity_meta=entity_meta,
        )
        output.append(row)
    output.sort(
        key=lambda row: (
            -float(row["metadata_similarity"]["score"]),
            -float(row["metadata_similarity"]["caption_similarity"]),
            str(row.get("image_id") or ""),
        )
    )
    return output

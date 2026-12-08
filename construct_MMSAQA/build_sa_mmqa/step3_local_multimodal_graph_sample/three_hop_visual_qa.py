"""Visual path realization, relational skeletons and quality checks."""

from __future__ import annotations

import hashlib

import json

import os


import re

import sqlite3

import unicodedata

from dataclasses import dataclass

from io import BytesIO

from pathlib import Path

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import requests

from PIL import Image, ImageOps


from image_url_resolver import derive_original_url

import visual_identity as identity


from llm_client import LLMClient, parse_json_response

from image_recall_filter import classify_recall_image

from image_url_resolver import PublicImageResolver

from image_metadata_similarity import (
    image_entities,
    is_page_level_long_caption,
    rank_images_by_metadata,
)

DEFAULT_TEXT_GRAPH = os.environ.get(
    "MMSA_TEXT_GRAPH", "work/pages.sqlite"
)

DEFAULT_IMAGE_SQLITE = os.environ.get(
    "MMSA_IMAGE_SQLITE", "work/image_graph/image_graph.sqlite"
)


INELIGIBLE_PREFIXES = (
    "/File:",
    "/Image:",
    "/Special:",
    "/Category:",
    "/Wikipedia:",
    "/Help:",
    "/Template:",
    "/Talk:",
    "/Portal:",
    "/Module:",
)


@dataclass(frozen=True)
class SkeletonConfig:
    max_nodes: int = 80
    max_neighbors_per_mode: int = 40
    max_scan_rows: int = 4000
    path_limit: int = 20
    beam_width: int = 12
    contact_sheet_limit: int = 20
    candidate_scan_limit: int = 300
    min_contact_images: int = 4
    request_timeout: int = 60
    metadata_distractors: bool = False
    skip_semantic_judge: bool = False


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def eligible_entity(entity: str) -> bool:
    value = str(entity or "")
    low = value.casefold()
    if not value.startswith("/") or value.startswith(INELIGIBLE_PREFIXES):
        return False
    if "list_of" in low or low.startswith("/list_") or "(disambiguation)" in low:
        return False
    return True


def entity_label(entity: str) -> str:
    return str(entity or "").lstrip("/").replace("_", " ")


def _identity_tokens(value: str) -> List[str]:
    """Match orthographic variants, not guessed synonyms or substring fragments."""
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    tokens = re.findall(r"[^\W\d_]+|\d+", value, flags=re.UNICODE)
    return [
        t[:-1]
        if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is"))
        else t
        for t in tokens
    ]


def _identity_mentioned(text: str, label: str) -> bool:
    # Parenthetical Wiki disambiguators are not required parts of a public name.
    label = re.sub(r"\s*\([^)]*\)", "", str(label or ""))
    tokens, needle = _identity_tokens(text), _identity_tokens(label)
    return bool(needle) and any(
        tokens[i : i + len(needle)] == needle
        for i in range(len(tokens) - len(needle) + 1)
    )


class UpstreamQualityError(ValueError):
    """A fixed description/relation cannot be repaired by the prose writer."""


class VisualGraphStore:
    def __init__(self, sqlite_path: str):
        resolved = Path(sqlite_path).expanduser().resolve()
        self.conn = sqlite3.connect("file:{}?mode=ro".format(resolved), uri=True)
        self.conn.row_factory = sqlite3.Row

    def __enter__(self) -> "VisualGraphStore":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.conn.close()

    def entity_stats(self, entity: str) -> Dict[str, Any]:
        row = self.conn.execute(
            "SELECT source_url, page_id, wikidata_id, title, image_count, image_edge_count "
            "FROM entities WHERE source_url = ?",
            (entity,),
        ).fetchone()
        if not row:
            return {"source_url": entity, "image_count": 0, "image_edge_count": 0}
        return dict(row)

    @staticmethod
    def _aggregate_edges(
        rows: Iterable[sqlite3.Row], neighbor_key: str, direction: str
    ) -> List[Dict[str, Any]]:
        grouped: Dict[str, List[str]] = {}
        for row in rows:
            try:
                urls = json.loads(row["urls_json"] or "[]")
            except (json.JSONDecodeError, TypeError):
                urls = []
            if classify_recall_image({"urls": urls}).get("excluded"):
                continue
            if is_page_level_long_caption(row["caption"]):
                continue
            neighbor = str(row[neighbor_key])
            grouped.setdefault(neighbor, []).append(str(row["image_id"]))
        return [
            {
                "dst": neighbor,
                "direction": direction,
                "support_image_ids": sorted(set(image_ids)),
                "image_support": len(set(image_ids)),
            }
            for neighbor, image_ids in grouped.items()
        ]

    def image_neighbors(
        self, entity: str, config: SkeletonConfig
    ) -> List[Dict[str, Any]]:
        forward_rows = self.conn.execute(
            "SELECT e.target_url, e.image_id, i.urls_json, i.caption FROM image_edges e "
            "JOIN image_evidence i ON i.image_id = e.image_id WHERE e.source_url = ? "
            "ORDER BY e.target_url, e.image_id LIMIT ?",
            (entity, config.max_scan_rows),
        ).fetchall()
        reverse_rows = self.conn.execute(
            "SELECT e.source_url, e.image_id, i.urls_json, i.caption FROM image_edges e "
            "JOIN image_evidence i ON i.image_id = e.image_id WHERE e.target_url = ? "
            "ORDER BY e.source_url, e.image_id LIMIT ?",
            (entity, config.max_scan_rows),
        ).fetchall()
        rows = self._aggregate_edges(forward_rows, "target_url", "forward")
        rows.extend(self._aggregate_edges(reverse_rows, "source_url", "reverse"))
        by_neighbor: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            neighbor = row["dst"]
            if neighbor == entity or not eligible_entity(neighbor):
                continue
            current = by_neighbor.get(neighbor)
            if current is None or row["image_support"] > current["image_support"]:
                by_neighbor[neighbor] = row
        return list(by_neighbor.values())

    def image(self, image_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT image_id, source_url, urls_json, caption FROM image_evidence WHERE image_id = ?",
            (image_id,),
        ).fetchone()
        if not row:
            return None
        try:
            urls = json.loads(row["urls_json"] or "[]")
        except json.JSONDecodeError:
            urls = []
        if is_page_level_long_caption(row["caption"]):
            return None
        return {
            "image_id": str(row["image_id"]),
            "source_url": str(row["source_url"]),
            "urls": [str(url) for url in urls if url],
            "caption": str(row["caption"] or ""),
            # The path edge already supplies the linked entity. Querying all targets
            # by image_id is a full image_edges scan because the source DB has no
            # image_id index, and is unnecessary for contact-sheet construction.
            "entities": [],
        }

    def source_images(self, entity: str, limit: int = 300) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT image_id FROM image_evidence WHERE source_url = ? ORDER BY image_id LIMIT ?",
            (entity, limit),
        )
        images = [image for image in (self.image(str(row[0])) for row in rows) if image]
        by_id = {str(image["image_id"]): image for image in images}
        edge_rows = self.conn.execute(
            "SELECT image_id, target_url FROM image_edges WHERE source_url = ? "
            "ORDER BY image_id, target_url LIMIT ?",
            (entity, max(4000, limit * 10)),
        )
        for row in edge_rows:
            image = by_id.get(str(row[0]))
            if image is not None:
                image.setdefault("entities", []).append(str(row[1]))
        for image in images:
            image["entities"] = sorted(set(image.get("entities") or []))
        return images

    def reverse_images(self, entity: str, limit: int = 300) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT DISTINCT image_id FROM image_edges WHERE target_url = ? ORDER BY image_id LIMIT ?",
            (entity, limit),
        )
        images = [image for image in (self.image(str(row[0])) for row in rows) if image]
        for image in images:
            image["entities"] = sorted(
                set(list(image.get("entities") or []) + [entity])
            )
        return images

    def hydrate_image_entities(self, images):
        """Complete links only for selected images on their recorded source page."""
        groups = {}
        for image in images:
            groups.setdefault(image.get("source_url"), {})[str(image["image_id"])] = (
                image
            )
        for source, by_id in groups.items():
            ids = list(by_id)
            for start in range(0, len(ids), 300):
                batch = ids[start : start + 300]
                sql = (
                    "SELECT image_id,target_url FROM image_edges WHERE source_url=? AND image_id IN ("
                    + ",".join("?" for _ in batch)
                    + ")"
                )
                for image_id, target in self.conn.execute(sql, [source] + batch):
                    image = by_id[str(image_id)]
                    image["entities"] = sorted(
                        set(image.get("entities") or []) | {str(target)}
                    )
        return images


def image_identity_keys(image):
    keys = set()
    for field in ("image_id", "image_key"):
        if image.get(field):
            keys.add((field, str(image[field])))
    for url in image.get("urls") or []:
        if url:
            keys.add(("original_url", derive_original_url(str(url))))
    return keys


def _dedupe_images(images: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    seen_ids = set()
    seen_originals = set()
    output = []
    for image in images:
        image_id = str(image.get("image_id") or "")
        if not image_id or image_id in seen_ids:
            continue
        if classify_recall_image(image).get("excluded"):
            continue
        urls = image.get("urls") or []
        original = derive_original_url(str(urls[0])) if urls else ""
        if original and original in seen_originals:
            continue
        seen_ids.add(image_id)
        if original:
            seen_originals.add(original)
        output.append(dict(image))
    return output


def _resolve_image(
    image: Mapping[str, Any], resolver: PublicImageResolver
) -> Optional[Dict[str, Any]]:
    resolved = resolver.resolve(image)
    if not resolved.get("resolved"):
        return None
    return {**dict(image), **resolved}


def write_model_image(
    content: bytes, target: Path, max_side: int = 960
) -> Dict[str, Any]:
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(BytesIO(content)) as source:
        original_width, original_height = source.size
        if max(original_width, original_height) <= max_side:
            target.write_bytes(content)
            return {
                "resized": False,
                "original_width": original_width,
                "original_height": original_height,
                "width": original_width,
                "height": original_height,
            }
        image = ImageOps.exif_transpose(source).copy()
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    if image.mode in {"RGBA", "LA"} or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        image = background
    else:
        image = image.convert("RGB")
    image.save(target, format="JPEG", quality=85, optimize=True)
    return {
        "resized": True,
        "original_width": original_width,
        "original_height": original_height,
        "width": image.width,
        "height": image.height,
    }


class ImageServiceError(RuntimeError):
    """Transient image transport/backend failure, not a graph/visual rejection."""

    def __init__(self, url, status_code=None, attempts=1, detail=""):
        self.record = {
            "failure_category": "image_service",
            "retryable": True,
            "url": url,
            "http_status": status_code,
            "request_attempts": attempts,
            "detail": detail,
        }
        super().__init__("image service unavailable: " + json.dumps(self.record))


def _download_image(url: str, target: Path, timeout: int) -> Path:
    if target.exists() and target.stat().st_size > 0:
        write_model_image(target.read_bytes(), target)
        return target
    import time

    for attempt in range(1, 4):
        try:
            from image_url_resolver import download_image_bytes

            try:
                data = download_image_bytes(url, timeout)
            except requests.HTTPError as exc:
                status = exc.response.status_code
                if status in (401, 403, 408, 429) or status >= 500:
                    raise ImageServiceError(
                        url, status, attempt, "HTTP " + str(status)
                    ) from exc
                raise
            write_model_image(data, target)
            return target
        except (requests.Timeout, requests.ConnectionError, ImageServiceError) as exc:
            error = (
                exc
                if isinstance(exc, ImageServiceError)
                else ImageServiceError(url, None, attempt, str(exc))
            )
            if attempt == 3:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.with_name(target.name + ".image_service_error.json").write_text(
                    json.dumps(error.record, indent=2)
                )
                raise error from exc
            time.sleep(attempt)


def select_distractors(
    images: Sequence[Mapping[str, Any]],
    target_image_id: str,
    limit: int = 6,
) -> List[Dict[str, Any]]:
    selected = [
        dict(row) for row in images if str(row.get("image_id")) != str(target_image_id)
    ][:limit]
    if len(selected) < 1:
        raise ValueError("fewer than one distractor: {}".format(len(selected)))
    return selected


def distractor_slot_count(count: int) -> int:
    if count < 1 or count > 6:
        raise ValueError("distractor count must be between 1 and 6")
    if count == 1:
        return 1
    if count == 2:
        return 2
    if count <= 4:
        return 4
    return 6


def _load_bounded_thumbnail(path: Path, max_side: int = 350) -> Image.Image:
    """Load an image and only downscale it, preserving aspect ratio."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return image.copy()


def _compact_grid_layout(
    sizes: Sequence[Tuple[int, int]], cols: int, gap: int = 4
) -> Tuple[Tuple[int, int], List[Tuple[int, int]]]:
    """Pack variable-aspect thumbnails into compact rows without fixed-size cells."""
    positions: List[Tuple[int, int]] = []
    canvas_width = 1
    y = 0
    for start in range(0, len(sizes), cols):
        row = sizes[start : start + cols]
        row_width = sum(width for width, _ in row) + gap * max(0, len(row) - 1)
        row_height = max(height for _, height in row)
        canvas_width = max(canvas_width, row_width)
        x = 0
        for width, height in row:
            positions.append((x, y + (row_height - height) // 2))
            x += width + gap
        y += row_height + gap
    return (canvas_width, max(1, y - gap)), positions


def _render_distractor_sheet(
    images: Sequence[Mapping[str, Any]],
    output_path: Path,
    image_dir: Path,
    timeout: int,
) -> List[Dict[str, Any]]:
    ordered = sorted(
        images,
        key=lambda row: hashlib.sha256(str(row["image_id"]).encode()).hexdigest(),
    )
    slots = distractor_slot_count(len(ordered))
    cols = 1 if slots == 1 else (2 if slots <= 4 else 3)
    gap = 4
    prepared = []
    mapping = []
    for index, row in enumerate(ordered):
        local_path = image_dir / (str(row["image_key"]) + ".img")
        _download_image(str(row["public_image_url"]), local_path, timeout)
        prepared.append(_load_bounded_thumbnail(local_path))
        mapping.append(
            {
                "slot": index,
                "image_id": row["image_id"],
                "image_key": row["image_key"],
                "public_image_url": row["public_image_url"],
                "source_url": row.get("source_url"),
                "caption": row.get("caption"),
                "entities": row.get("entities") or [],
            }
        )
    canvas_size, positions = _compact_grid_layout(
        [image.size for image in prepared], cols, gap=gap
    )
    canvas = Image.new("RGB", canvas_size, (238, 238, 238))
    for image, position in zip(prepared, positions):
        canvas.paste(image, position)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="JPEG", quality=88)
    return mapping


def realize_path_edge(
    edge: Mapping[str, Any],
    store: VisualGraphStore,
    resolver: PublicImageResolver,
    output_dir: Path,
    hop_index: int,
    config: SkeletonConfig,
    entity_meta: Optional[Mapping[str, Mapping[str, Any]]] = None,
    forbidden_images: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    identity.validate_path([str(edge["src"]), str(edge["dst"])], supplied=entity_meta)
    forbidden_keys = (
        set().union(*(image_identity_keys(i) for i in forbidden_images))
        if forbidden_images
        else set()
    )
    target = None
    for image_id in list(edge.get("support_image_ids") or [])[:3]:
        candidate = store.image(str(image_id))
        if candidate and not classify_recall_image(candidate).get("excluded"):
            if image_identity_keys(candidate) & forbidden_keys:
                continue
            target = _resolve_image(candidate, resolver)
            if target and image_identity_keys(target) & forbidden_keys:
                target = None
        if target:
            break
    if not target:
        raise ValueError("no resolvable support image")
    target["entities"] = sorted(
        set(list(target.get("entities") or []) + [str(edge["src"]), str(edge["dst"])])
    )

    if edge.get("direction") == "forward":
        pool = store.source_images(str(edge["src"]), limit=config.candidate_scan_limit)
        pool_mode = "source_images"
    else:
        pool = store.reverse_images(str(edge["src"]), limit=config.candidate_scan_limit)
        pool_mode = "reverse_images"
    pool = _dedupe_images([target] + pool)
    store.hydrate_image_entities(pool)
    all_entities = {str(edge["src"]), str(edge["dst"])} | {
        e for row in pool for e in image_entities(row)
    }
    entity_meta = identity.metadata(all_entities, entity_meta)
    target_key = identity.key(str(edge["dst"]), entity_meta)
    anchor_key = identity.key(str(edge["src"]), entity_meta)
    pool = [
        row
        for row in pool
        if str(row["image_id"]) == str(target["image_id"])
        or (
            target_key
            not in {identity.key(e, entity_meta) for e in image_entities(row)}
            and bool(
                {identity.key(e, entity_meta) for e in image_entities(row)}
                - {target_key, anchor_key}
            )
            and not (image_identity_keys(row) & forbidden_keys)
        )
    ]
    if config.metadata_distractors:
        other = [
            row for row in pool if str(row.get("image_id")) != str(target["image_id"])
        ]
        ranked = rank_images_by_metadata(
            target,
            other,
            exclude_entities=[str(edge["src"])],
            entity_meta=entity_meta,
        )
        pool = [target] + ranked[: max(config.contact_sheet_limit * 5, 20)]
    batch_resolved = resolver.resolve_many(pool)
    resolved = []
    seen_image_keys = set()
    for image in pool:
        if image["image_id"] == target["image_id"]:
            item = target
        else:
            resolution = batch_resolved.get(str(image["image_id"]))
            item = {**dict(image), **resolution} if resolution else None
        if (
            not item
            or item["image_key"] in seen_image_keys
            or image_identity_keys(item) & forbidden_keys
        ):
            continue
        seen_image_keys.add(item["image_key"])
        resolved.append(item)
        if len(resolved) >= config.contact_sheet_limit + 1:
            break
    if target["image_id"] not in {row["image_id"] for row in resolved}:
        resolved.insert(0, target)
        resolved = resolved[: config.contact_sheet_limit + 1]
    distractors = select_distractors(
        resolved, str(target["image_id"]), limit=config.contact_sheet_limit
    )

    target_path = output_dir / "target_images" / "hop_{}.img".format(hop_index)
    _download_image(
        str(target["public_image_url"]), target_path, config.request_timeout
    )
    sheet_path = output_dir / "contact_sheets" / "hop_{}.jpg".format(hop_index)
    mapping = _render_distractor_sheet(
        distractors,
        sheet_path,
        output_dir / "resolved_images",
        config.request_timeout,
    )
    map_path = output_dir / "contact_sheet_maps" / "hop_{}.json".format(hop_index)
    write_json(map_path, mapping)
    return {
        "hop": hop_index,
        "from_entity": edge["src"],
        "to_entity": edge["dst"],
        "direction": edge["direction"],
        "pool_mode": pool_mode,
        "target_image": target,
        "target_image_path": str(target_path),
        "contact_sheet_path": str(sheet_path),
        "contact_sheet_map_path": str(map_path),
        "distractor_count": len(mapping),
        "mapping": mapping,
        "distractor_selection": "metadata_similarity"
        if config.metadata_distractors
        else "source_order",
        "identity_filter_version": identity.VERSION,
    }


def _target_and_sheet_json(
    client: LLMClient,
    prompt: str,
    target_path: Path,
    sheet_path: Path,
) -> Dict[str, Any]:
    content = [
        {"type": "text", "text": prompt},
        {
            "type": "image_url",
            "image_url": {"url": client._image_to_data_url(target_path)},
        },
        {
            "type": "image_url",
            "image_url": {"url": client._image_to_data_url(sheet_path)},
        },
    ]
    return parse_json_response(
        client._post_chat([{"role": "user", "content": content}])
    )


def generate_visual_description(
    client: LLMClient, transition: Mapping[str, Any]
) -> Dict[str, Any]:
    prompt = """You will see two images in order. The first is the target image to describe; the second is an unnumbered collage of related distractor images.
Describe only the first image. Use the second image to choose a concise but sufficiently informative combination of visual details that clearly distinguishes the target from the supplied distractors, not to produce an exhaustive caption. Prioritize clarity and reliable discrimination over brevity.
Write a concise, natural referring description built around a few clear, complementary visual characteristics. Often two to four characteristics are useful, but this is NOT a fixed count, a checklist, or a required sentence structure. As a soft drafting guide, roughly 35-50 English words often suffice; exceed that when a close distractor requires another selector. Keep helpful scene context, but avoid stacking minor features after the target is already distinguishable. There is no hard word quota, and clarity takes priority over brevity.
Compare the candidates before choosing details. Prefer distinctive combinations of objects, actions, layout and relative positions over an inventory of everything visible. Omit generic sky, lighting, background vegetation, surface materials, minor clothing details and peripheral objects unless they actually distinguish a close distractor. A feature shared by all candidates is useful only as a brief scene anchor, not as a long description.
Avoid redundant elaboration, but keep helpful scene context and complementary distinguishing details when they make the image easier to identify reliably. Do not compress the description merely to minimize length or rely on one vague property merely to be short. Preserve supported object relationships and selectors needed to make the description unambiguous. Do not add any unobserved feature to make the target unique.
Choose a combination of visible features that distinguishes the target from the supplied distractors. Never refer to collage positions or labels. Do not transcribe identifying text or numbers (titles, dates, names, registrations, serial numbers or model numbers), even as a secondary detail. Describe appearance and spatial composition instead. If text is visible, its placement or visual form may be described without copying its contents.
Write the visual description and all feature phrases in English, using only pixels visible in the first image.
Do not use person identities, place names, organization names, event names, model names, filenames, captions, URLs, or encyclopedic knowledge. Do not infer facts that are not visible. Avoid exact historical periods, inferred materials and technical specifications: describe period-style clothing rather than a century, reddish columns rather than assumed marble, and only count components actually visible rather than inferred from an object's type.
Describe appearance, not recognition: use broad object nouns, not technical subtypes, genre labels, named mechanisms, scientific interpretations or dictionary definitions of what the object is. Select image-specific arrangement, pose, color or surroundings rather than explaining an object's function. A photo of a device can be matched without naming its operating principle. Do not hide a name by replacing it with its defining explanation.
The private next-entity label appended below is ONLY a do-not-disclose constraint, never visual evidence. Do not name, paraphrase, define or explain that identity in either output field; do not infer appearance from it. Keep enough actual image detail to discriminate the supplied candidates, without supplying the result of the intended identification. If the label is a number/count, do not give that answer count as a clue; use other visible details.
Use counts, objects, actions, colors and spatial composition selectively, only where useful for identifying this image. Do not enumerate these categories as a mandatory checklist.
visible_features is a compact record of the SAME discriminative information expressed in visual_description, not an extra inventory. Every listed feature must already occur in the natural-language description, with no additional colors, counts, positions or negatives. Do not repeat the whole description as multiple overlapping features. Neither output has a fixed feature count.
Return strict JSON only:
{{"visual_description":"...","visible_features":["..."],"confidence":0.0}}
"""
    next_label = entity_label(str(transition["to_entity"]))
    prompt += "\nPrivate forbidden next-entity label (not evidence): " + json.dumps(
        next_label
    )
    for attempt in range(2):
        result = _target_and_sheet_json(
            client,
            prompt,
            Path(str(transition["target_image_path"])),
            Path(str(transition["contact_sheet_path"])),
        )
        description = str(result.get("visual_description") or "").strip()
        features = result.get("visible_features")
        if (
            not description
            or not isinstance(features, list)
            or not features
            or not all(isinstance(f, str) and f.strip() for f in features)
        ):
            raise ValueError("invalid visual description/features")
        if not any(
            _identity_mentioned(s, next_label) for s in [description] + features
        ):
            break
        if attempt:
            raise UpstreamQualityError(
                "visual_description: next identity disclosed after local retry"
            )
        prompt += "\nYour prior output disclosed the forbidden identity. Re-describe the pixels with broad nouns and distinguishing appearance, without that identity or its definition."
    return {
        "visual_description": description,
        "visible_features": list(result.get("visible_features") or []),
        "confidence": result.get("confidence"),
    }


SKELETON_STEP_IDS = ("X1", "X2", "X3")

RELATION_SKELETON_VERSION = "fixed_visual_relation_v3"

SKELETON_DEPENDENCIES = (None, "X1", "X2")

SKELETON_TEXT_FIELDS = (
    "visual_clause",
    "referent_type",
    "output_type",
    "search_transition",
    "pictured_object",
    "identity_bridge",
    "relation_evidence",
    "output_granularity",
    "public_input_relation",
    "public_identity_relation",
)


def validate_reasoning_skeleton(
    skeleton: Mapping[str, Any],
    transitions: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    if len(transitions) != 3:
        raise ValueError("reasoning skeleton requires exactly three transitions")
    if skeleton.get("passed") is not True or skeleton.get("missing_information"):
        raise ValueError("reasoning skeleton has unsupported relationships")
    if skeleton.get("relation_version") != RELATION_SKELETON_VERSION:
        raise ValueError("stale relation skeleton; regenerate from transitions")
    steps = list(skeleton.get("steps") or [])
    if len(steps) != 3:
        raise ValueError("reasoning skeleton requires exactly three steps")
    answer_type = str(skeleton.get("answer_type") or "").strip()
    if not answer_type:
        raise ValueError("reasoning skeleton requires answer_type")

    for index, (step, transition) in enumerate(zip(steps, transitions)):
        # Visual conditions belong to the visual-description stage, never this LLM.
        step["visual_clause"] = str(transition.get("visual_description") or "")
        step["required_visual_features"] = list(
            transition.get("visible_features") or []
        )
        if not step["required_visual_features"] and step["visual_clause"].strip():
            step["required_visual_features"] = [step["visual_clause"]]
        step["visual_condition_origin"] = "transition_verbatim"
        # Compatibility for existing skeleton consumers; not a generated search plan.
        step["search_transition"] = (
            str(steps[index + 1].get("public_input_relation") or "")
            if index < 2
            else "return the identified output"
        )
        expected_id = SKELETON_STEP_IDS[index]
        expected_dependency = SKELETON_DEPENDENCIES[index]
        if str(step.get("step_id") or "") != expected_id:
            raise ValueError(
                "step {} requires step_id {}".format(index + 1, expected_id)
            )
        if step.get("depends_on") != expected_dependency:
            raise ValueError("step {} has invalid depends_on".format(expected_id))
        for field in SKELETON_TEXT_FIELDS:
            if not str(step.get(field) or "").strip():
                raise ValueError("step {} requires {}".format(expected_id, field))

        features = [
            str(value).strip()
            for value in (step.get("required_visual_features") or [])
            if str(value).strip()
        ]
        if not features:
            raise ValueError(
                "step {} requires an existing visual condition".format(expected_id)
            )
        # Bind authoritative endpoints ourselves, not by requiring LLM copying.
        step["from_entity"] = transition.get("from_entity")
        step["to_entity"] = transition["to_entity"]
    public_text = json.dumps(public_reasoning_skeleton(skeleton), ensure_ascii=False)
    for transition in transitions:
        if _identity_mentioned(public_text, entity_label(transition["to_entity"])):
            raise UpstreamQualityError(
                "reasoning_skeleton: hidden identity in public fields or fixed visual description"
            )
    return dict(skeleton)


def generate_reasoning_skeleton(
    client: LLMClient,
    seed: str,
    transitions: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    planning_input = {
        "public_seed": entity_label(seed),
        "hidden_chain_for_planning_only": [
            entity_label(str(row["to_entity"])) for row in transitions
        ],
        "hops": [
            {
                "step_id": SKELETON_STEP_IDS[index],
                "from_entity_for_planning_only": entity_label(
                    str(row.get("from_entity") or "")
                ),
                "to_entity_for_planning_only": entity_label(str(row["to_entity"])),
                "image_edge_direction": str(row.get("direction") or ""),
                "image_source_for_relation_only": (row.get("target_image") or {}).get(
                    "source_url"
                ),
                "image_entities_for_relation_only": (row.get("target_image") or {}).get(
                    "entities", []
                ),
                "caption_for_relation_understanding_only": str(
                    (row.get("target_image") or {}).get("caption") or ""
                ),
                "visual_description": str(row.get("visual_description") or ""),
                "visible_features": list(row.get("visible_features") or []),
            }
            for index, row in enumerate(transitions)
        ],
    }
    schema = {
        "passed": True,
        "missing_information": [],
        "answer_type": "generic entity type",
        "steps": [
            {
                "step_id": sid,
                "depends_on": SKELETON_DEPENDENCIES[index],
                "referent_type": "generic type of pictured object",
                "output_type": "generic type of next entity",
                "public_input_relation": "supported relation between the known entity and this pictured object",
                "public_identity_relation": "supported relation from this pictured object to the unknown output",
                "pictured_object": "private identification of the pictured object",
                "identity_bridge": "private explanation of how the pictured object yields the output",
                "relation_evidence": "specific evidence in supplied context",
                "output_granularity": "private distinction between instance/category/creator/location",
            }
            for index, sid in enumerate(SKELETON_STEP_IDS)
        ],
    }
    prompt = """Build only the RELATIONAL skeleton for three already-defined visual transitions.
Write English and strict JSON. Do not write the question.
The visual_description and visible_features were determined by an earlier image-comparison stage. They are FIXED input, not material for you to select, summarize, improve, broaden or narrow. Do NOT output visual_clause or required_visual_features; the program attaches the original text and full feature list verbatim.
For each hop explain: known entity -> pictured object matched by the fixed visual condition -> next entity.
public_input_relation describes ONLY the supported relation between the known entity and the depicted object (e.g. 'a work held by that museum', 'a portrait depicting that person'). It is NOT a search strategy: do not choose new sources, add new constraints, or prescribe actions.
public_identity_relation explains how the pictured object yields the next entity (e.g. 'the creator of that work', 'the building containing that depicted room'). Do not confuse the depicted person with the artist, or the object with its manufacturer, or an instance with its category. Respect solving direction independently of stored edge direction.
Review the whole dependency chain before writing each relation: the output of this hop must be exactly the object consumed by the next hop. Make each public_identity_relation self-contained about WHICH object in the matched image is used and WHICH relation yields the output. Preserve any necessary object selector already supported by the supplied evidence: for example, if the private bridge identifies the woman seated on the right, write 'the woman seated on the right in the matched painting', NOT merely 'a person in the painting'. Such a selector disambiguates the referent inside an already matched image; it does not rewrite the fixed image-matching description. Never invent position, appearance or identity from an entity name alone. If the necessary selector is unsupported, report missing_information.
Privacy means replacing hidden identities with unambiguous backward references, NOT deleting the relation or its object selector. 'The woman on the right', 'the creator of that work', and 'the museum holding that work' are allowed when supported; her name, biography or a named museum that bypasses the visual step are not. Use antecedents that distinguish the pictured object from its creator/subject/holder. Before returning, compare each private identity_bridge with its public_identity_relation: preserve the supported selection and role, remove only identifying names and unnecessary facts.
If a caption explicitly orders depicted objects left-to-right, an output appearing third in that list can be referred to as 'the third [object] from the left'; preserve that supported positional selector while removing the names. Do not weaken it to 'a building in the skyline'. Removing an identity clue outside the image and removing a selector INSIDE an already matched image are different operations: only the former reduces leakage. If several objects satisfy your public_identity_relation, it is incomplete even if the private output is known.
These two public fields, referent_type, output_type and answer_type may use generic roles and anaphora only. Do not include hidden names, work titles, dates, venues, model numbers or extra identifying facts. The initial known entity is the public seed; subsequent ones are the preceding outputs.
Before returning, read ONLY the public fields as the question writer will see them. Replace every hidden-chain identity, including aliases and identifying components of longer phrases, with its supported role-based reference. For example use 'the rulers of that polity', not a named polity embedded in the relation. Generic type fields must not spell out a hidden category answer either. Keep names and identity evidence exclusively in private audit fields; do not repair a leak by deleting the relation or its necessary within-image selector.
Keep each public relation minimal: express the relationship, not surrounding history. For example use 'a painting depicting that force', NOT 'a painting of that force during an earlier conflict'; use 'an artwork created by that artist', NOT 'an artwork created for an exhibition'. Omit contextual qualifiers such as earlier/later, famous, permanent, royal, or a particular event unless removing them changes the entity-to-object relationship itself. Do not invent a narrower search domain from caption context.
pictured_object, identity_bridge, relation_evidence and output_granularity are private audit fields and may identify entities. Cite the provided evidence supporting BOTH public relations. A page co-occurrence or hyperlink alone does not prove ownership, authorship, location or manufacture. Do not invent a relation for fluent prose. Set passed=false and explain missing_information if the necessary relationship is unsupported.
In particular, a year-page link does not prove completion in that year; an art-topic page does not prove a work's style or period; an artist in a caption is not automatically the depicted sitter. A historical display/location caption does not prove current occupancy or permanent ownership: retain the supported temporal scope without publishing identifying dates. Use the depicted-time relation by default: 'the museum housed in the building in that illustration', NOT 'the museum currently occupying that building'. Words such as currently, today, still and permanent require explicit temporal support in the raw caption; a caption merely naming an institution in a building does not provide it. Do not turn gallery-page inclusion into physical museum custody. When the supplied caption explicitly states the relation, that is sufficient evidence; do not require a second independent source or external research. Correct a public formulation using supplied evidence when possible, otherwise reject the unsupported bridge rather than disguising it as 'associated with'.
For broad category outputs, use a generic question type rather than naming a near-equivalent subtype or definition: do not ask for 'the type of sugar-based confectionery sculpture' when that wording already gives the category. If an accurate role/selector cannot be expressed without effectively giving the answer, reject the bridge. Do not invent a narrower target answer to rescue it.
Preserve the evidence's certainty and attribution. 'May reflect', 'possibly inspired by', 'attributed to' and similar wording must not become 'is', 'depicts', 'created by' or a confirmed real-world reference. If the evidence explicitly names a proposed association, express that same qualified association in the public relation and preserve it through the chain. If the step requires a definite identity that the qualified evidence cannot support, set passed=false rather than inventing certainty. Never replace a weak relationship with a stronger one merely to connect the graph.
Do not fix any questionable visual description yourself. Preserve its stage ownership; missing evidence must be reported instead of silently changing the condition.
Do not turn image recognition into a supplied conclusion: public fields must not introduce technical interpretations, mechanism names, genre definitions or diagnostic terminology absent from the visual description. For a graph, use 'the device producing the plotted measurement', not a private name for the measurement that gives away the device. Even a true caption fact is unsafe if it independently identifies a hidden output. If the fixed visual description already names/defines an output, set passed=false with missing_information rather than propagating it.
Check the substantive relation, not merely graph adjacency. In particular, a number linked to an image need not count the component you chose; a diagram's design pattern is not necessarily the count of physical parts. Do not invent an equality, ownership or creator relation to join the chain. If supplied evidence is insufficient or contradictory, reject. Necessary supported within-image selectors remain allowed.
Test each public bridge assuming the preceding entity is already known: does the public relationship alone select the next entity, making the matched image optional? Do not publish unique biographical, institutional, model-variant or historical relationships as substitutes for image selection. The matched pictured object must mediate the transition. Prefer a supported object-bound relation when the supplied evidence genuinely supports it; do not replace a specific relation with vague 'associated with', invent multiple alternatives, or remove an essential selector just to appear visual. If there is no accurate, sufficiently specified image-mediated formulation, set passed=false with missing_information. Keep the fixed visual conditions unchanged.
Return the following schema, exactly three X1-X3 steps:
{schema}

Input:
{payload}
""".format(
        schema=json.dumps(schema, ensure_ascii=False),
        payload=json.dumps(planning_input, ensure_ascii=False, indent=2),
    )
    result = parse_json_response(
        client._post_chat([{"role": "user", "content": prompt}])
    )
    result["relation_version"] = RELATION_SKELETON_VERSION
    return validate_reasoning_skeleton(result, transitions)


PROHIBITED_WORKFLOW_PHRASES = (
    "as a search target",
    "the entity corresponding to this image",
    "among its related images",
    "continue searching",
    "the entity corresponding to the target image",
)


def validate_natural_question(question: str, hidden_labels: Sequence[str]) -> str:
    value = str(question or "").strip()
    if not value:
        raise ValueError("empty natural question")
    for phrase in PROHIBITED_WORKFLOW_PHRASES:
        if phrase in value:
            raise ValueError("workflow phrase leaked: {}".format(phrase))
    for label in hidden_labels:
        normalized = str(label or "").strip()
        if normalized and _identity_mentioned(value, normalized):
            raise ValueError("hidden entity leaked in question")
    return value


def validate_semantic_judgment(
    judgment: Mapping[str, Any],
    skeleton: Mapping[str, Any],
    question: Optional[str] = None,
) -> Dict[str, Any]:
    issues = [
        str(value).strip()
        for value in (judgment.get("issues") or [])
        if str(value).strip()
    ]
    safety = judgment.get("safety_checks")
    if not isinstance(safety, Mapping):
        raise ValueError("semantic validation missing safety_checks")
    failures = []
    for name in (
        "no_answer_disclosure",
        "no_terminal_shortcut",
        "supported_relations",
        "necessary_visual_steps",
    ):
        check = safety.get(name)
        if not isinstance(check, Mapping) or type(check.get("passed")) is not bool:
            raise ValueError(
                "semantic validation missing boolean safety check: " + name
            )
        if not str(check.get("reason") or "").strip():
            raise ValueError("semantic validation missing reason: " + name)
        if check["passed"] is False:
            origin = check.get("origin")
            if origin not in ("visual_description", "skeleton", "question", "path"):
                raise ValueError("semantic validation missing failure origin: " + name)
            # Never send private judge reasoning to the public prose writer.
            failures.append((origin, name))
    # A later failed gate can identify an upstream defect even when the first
    # failed gate attributes a surface symptom to prose. Do not try to rewrite it.
    for origin, name in failures:
        if origin != "question":
            raise UpstreamQualityError("{}: {}".format(origin, name))
    if failures:
        raise ValueError("semantic validation failed: {}: {}".format(*failures[0]))
    if judgment.get("passed") is not True or issues:
        raise ValueError(
            "semantic validation failed: overall verdict/issues inconsistent or rejected"
        )
    if judgment.get("english_only") is not True:
        raise ValueError("semantic validation failed: output is not fully English")

    def quote_present(quote: Any, text: str) -> bool:
        normalize = lambda value: " ".join(
            unicodedata.normalize("NFKC", str(value or "")).casefold().split()
        )
        # Ellipses may elide text, but every quoted fragment must actually occur
        # in order. Do not rewrite a valid QA just for a judge's excerpt formatting.
        chunks = [
            normalize(c)
            for c in re.split(r"\.\.\.|…", str(quote or ""))
            if normalize(c)
        ]
        text, position = normalize(text), 0
        if not chunks:
            return False
        for chunk in chunks:
            found = text.find(chunk, position)
            if found < 0:
                return False
            position = found + len(chunk)
        return True

    seed_check = judgment.get("public_seed")
    if not isinstance(seed_check, Mapping) or seed_check.get("preserved") is not True:
        raise ValueError("semantic validation failed: public seed is not preserved")
    if not str(seed_check.get("question_evidence") or "").strip():
        raise ValueError(
            "semantic validation failed: public seed lacks question evidence"
        )
    if question is not None and not quote_present(
        seed_check.get("question_evidence"), question
    ):
        raise ValueError(
            "semantic validation failed: seed evidence is not an actual question quote"
        )

    judged_steps = judgment.get("steps")
    if not isinstance(judged_steps, Mapping):
        raise ValueError("semantic validation failed: missing step judgments")
    for step in skeleton.get("steps") or []:
        step_id = str(step.get("step_id") or "")
        step_check = judged_steps.get(step_id)
        if not isinstance(step_check, Mapping) or step_check.get("passed") is not True:
            raise ValueError(
                "semantic validation failed: {} did not pass".format(step_id)
            )
        if step_check.get("dependency_preserved") is not True:
            raise ValueError(
                "semantic validation failed: {} dependency is not preserved".format(
                    step_id
                )
            )
        if "fixed_description_preserved" not in step_check:
            raise ValueError(
                "semantic validation missing fixed_description_preserved for {}".format(
                    step_id
                )
            )
        if step_check.get("fixed_description_preserved") is not True:
            raise ValueError(
                "semantic validation failed: {} fixed visual description was changed or shortened".format(
                    step_id
                )
            )
        checks = step_check.get("feature_checks")
        if not isinstance(checks, list):
            raise ValueError(
                "semantic validation failed: {} lacks feature checks".format(step_id)
            )
        indexed = {
            str(row.get("expected_feature") or "").strip(): row
            for row in checks
            if isinstance(row, Mapping)
        }
        for expected in step.get("required_visual_features") or []:
            feature = str(expected).strip()
            check = indexed.get(feature)
            if not check:
                raise ValueError(
                    "semantic validation failed: {} lacks check for {}".format(
                        step_id, feature
                    )
                )
            if check.get("grounded_in_visual_description") is not True:
                raise ValueError(
                    "semantic validation failed: {} is not visually grounded: {}".format(
                        step_id, feature
                    )
                )
            if check.get("preserved_in_question") is not True:
                raise ValueError(
                    "semantic validation failed: {} is absent from question: {}".format(
                        step_id, feature
                    )
                )
            if not str(check.get("visual_evidence") or "").strip():
                raise ValueError(
                    "semantic validation failed: {} lacks visual evidence for {}".format(
                        step_id, feature
                    )
                )
            if not str(check.get("question_evidence") or "").strip():
                raise ValueError(
                    "semantic validation failed: {} lacks question evidence for {}".format(
                        step_id, feature
                    )
                )
            if question is not None and not quote_present(
                check.get("question_evidence"), question
            ):
                raise ValueError(
                    "semantic validation failed: {} feature evidence is not an actual question quote".format(
                        step_id
                    )
                )
            visual_text = (
                str(step.get("visual_clause") or "")
                + "\n"
                + "\n".join(step.get("required_visual_features") or [])
            )
            if not quote_present(check.get("visual_evidence"), visual_text):
                raise ValueError(
                    "semantic validation failed: {} visual evidence is not an actual source quote".format(
                        step_id
                    )
                )
    return dict(judgment)


def _semantic_judgment_prompt(
    seed: str,
    transitions: Sequence[Mapping[str, Any]],
    skeleton: Mapping[str, Any],
    candidate: Mapping[str, Any],
    terminal_probe: Optional[Mapping[str, Any]] = None,
) -> str:
    payload = {
        "public_seed": entity_label(seed),
        "visual_sources": {
            SKELETON_STEP_IDS[index]: {
                "visual_description": str(row.get("visual_description") or ""),
                "visible_features": list(row.get("visible_features") or []),
                "private_caption": (row.get("target_image") or {}).get("caption", ""),
            }
            for index, row in enumerate(transitions)
        },
        "reasoning_skeleton": skeleton,
        # Do not feed an earlier validator's pass/coverage back into a fresh audit.
        "candidate_question": {
            key: candidate.get(key) for key in ("question", "answer_type")
        },
        "blind_terminal_probe": terminal_probe,
    }
    return """Act as a strict semantic validator for a three-hop visual question. Do not rewrite the question.
Exact string matching is not required. Accept clear aliases, translations, grammatical inflections, and semantically equivalent paraphrases.
Check all of the following:
1. The public seed is explicitly and unambiguously recoverable from the question. A recognized English alias or translation is acceptable.
2. Every required_visual_feature is grounded in its own step's visual_description or visible_features.
3. Every required_visual_feature is meaningfully preserved in the question, even when paraphrased.
Also check the FULL fixed visual_clause against the question, including details not repeated in required_visual_features. Every distinct visual constraint must survive; merging synonymous text is fine, deleting 'background' details or changing matching granularity is not. Add fixed_description_preserved (boolean) to EACH step and set it false for any lost, narrowed or broadened condition. Do not accept a visually plausible shorter substitute.
4. X2 clearly depends on the object identified by X1, and X3 clearly depends on the object identified by X2.
5. All generated natural-language content in the candidate question is English.
6. Each pictured_object-to-output identity_bridge and output_granularity is preserved, with no invented ownership, location, authorship, or category/instance substitution. Set the affected step's passed=false on a relation error. The question must not pretend an input image is supplied.
7. Private relation_evidence supports a relationship but MUST NOT be reproduced as additional identifying clues. Check public_input_relation and public_identity_relation against private evidence: reject invented relations, leaked hidden names, distinctive dates, venues, titles or facts that bypass a visual selection. Generic supported relations (artist of a work, museum holding a work) are allowed. Do not require the question to repeat private dates or evidence. If the last answer can plainly be obtained from the public seed alone plus a direct factual relation in the question, reject that bypass. This is a limited semantic audit, not proof against all web shortcuts.
8. The question should be readable, with unambiguous noun references. Describe issues using step IDs and generic roles, NEVER quote hidden identities or private identifying facts into feedback, which may be sent to a repair writer.
9. Explicitly audit four safety_checks, independently of feature preservation:
- no_answer_disclosure: reject a hidden output stated through spelling/plural variants, a synonym, technical subtype, definition or an equivalent interpretation. This includes category answers already named in visual clauses, type fields and relation wording; absence of the exact entity string is not enough.
- no_terminal_shortcut: mentally remove the earlier hops and unresolved antecedents, retaining the terminal description and final ask. Reject if these alone state or strongly determine the reference answer from ordinary/domain knowledge, or provide a direct identifying nonvisual fact that bypasses the preceding chain. Give a concrete reason, not merely 'could be searched'. Do NOT reject simply because an image can be found by ImageSearch and its title reveals the answer; that is acceptable. No ImageRead usage requirement. Unproven memorization or a speculative query is not proof of a shortcut.
- supported_relations: compare each actual bridge with the private caption AND visual description. An entity hyperlink is not evidence for the chosen relation. Reject contradictions, invented component counts/equalities, assumed manufacture/ownership and strengthening of uncertain evidence. Repeating an assertion in the skeleton's own relation_evidence does not independently verify it.
  Specifically reject historical-to-current location claims, year-page-to-completion-year equality, art-topic membership-to-style classification, and creator-to-sitter substitutions unless the provided source explicitly supports them. For any 'currently/today/still/permanent' claim, quote the raw caption's temporal support in your reason; a caption merely saying 'Museum in former School building' cannot support current occupancy. The skeleton's assertion is not a source. Explicit caption support is enough; do not demand extra sources. Check whether an ordinary type label in the final ask already supplies the expected broad answer.
- necessary_visual_steps: grammatical 'that object' dependencies alone are insufficient. Reject a step where its output is already given elsewhere in the question, or the supplied relationship determines the same output without identifying the matched image. Preserve genuine selectors and distinguish image-based retrieval from explicit text-only definitions.
For EACH safety check return passed (JSON boolean), origin ('none' on pass, or the earliest defective source: 'visual_description', 'skeleton', 'question', 'path'), and a specific reason. Safety failures override fixed-description preservation: do not approve a leak just because faithfully copying it was requested. A leak inherited from a fixed visual clause originates in visual_description; a new identifying relation/type originates in skeleton; only a new prose embellishment originates in question. Unsupported topology originates in path. Do not invent missing facts to rescue a candidate. Overall passed requires all four checks and all other checks to pass. On failure record the findings, not a rewrite.
blind_terminal_probe, when present, came from a separate call shown ONLY the last public step, no hidden identity, earlier chain or images. Compare its answer against the actual final output, allowing genuine aliases but NOT a related entity or a broader category. If its certainty is 'determined' and it correctly identified the answer from the supplied text/knowledge, no_terminal_shortcut must fail with origin='path': this is observed bypass evidence, not speculation. A wrong guess or abstention is not evidence of safety; still perform all checks. Do not use the probe's asserted facts as relation evidence.

For each expected feature, copy expected_feature exactly from the skeleton, then quote short VERBATIM excerpts from the visual source and question. Prefer one contiguous excerpt; if eliding text with an ellipsis, each quoted fragment must be copied exactly in its original order. Do not paraphrase the evidence. Set passed=true only if every check passes; issues must be empty on pass.
Return strict JSON only in this schema:
{{"passed":true,"english_only":true,"safety_checks":{{"no_answer_disclosure":{{"passed":true,"origin":"none","reason":"..."}},"no_terminal_shortcut":{{"passed":true,"origin":"none","reason":"..."}},"supported_relations":{{"passed":true,"origin":"none","reason":"..."}},"necessary_visual_steps":{{"passed":true,"origin":"none","reason":"..."}}}},"public_seed":{{"preserved":true,"match_type":"exact|alias|translation|paraphrase","question_evidence":"..."}},"steps":{{"X1":{{"passed":true,"dependency_preserved":true,"fixed_description_preserved":true,"feature_checks":[{{"expected_feature":"...","grounded_in_visual_description":true,"preserved_in_question":true,"visual_evidence":"...","question_evidence":"..."}}]}},"X2":{{"passed":true,"dependency_preserved":true,"fixed_description_preserved":true,"feature_checks":[]}},"X3":{{"passed":true,"dependency_preserved":true,"fixed_description_preserved":true,"feature_checks":[]}}}},"issues":[]}}

Input:
{payload}
""".format(payload=json.dumps(payload, ensure_ascii=False, indent=2))


def public_reasoning_skeleton(skeleton: Mapping[str, Any]) -> Dict[str, Any]:
    """Only these fields may reach the prose writer; evidence stays private."""
    fields = (
        "step_id",
        "depends_on",
        "visual_clause",
        "required_visual_features",
        "referent_type",
        "output_type",
        "public_input_relation",
        "public_identity_relation",
    )
    return {
        "answer_type": skeleton["answer_type"],
        "steps": [{key: step[key] for key in fields} for step in skeleton["steps"]],
    }


def validate_visual_necessity_verdict(
    verdict: Mapping[str, Any], skeleton: Mapping[str, Any], public_seed: str = ""
) -> Dict[str, Any]:
    if type(verdict.get("passed")) is not bool:
        raise ValueError("skeleton necessity: missing boolean verdict")
    rows = verdict.get("steps")
    if not isinstance(rows, list) or [
        r.get("step_id") for r in rows if isinstance(r, dict)
    ] != list(SKELETON_STEP_IDS):
        raise ValueError("skeleton necessity: incomplete ordered step coverage")
    public = json.dumps(
        {"public_seed": public_seed, "skeleton": public_reasoning_skeleton(skeleton)},
        ensure_ascii=False,
    )
    rejected = []
    for row in rows:
        if (
            type(row.get("passed")) is not bool
            or not str(row.get("reason") or "").strip()
        ):
            raise ValueError("skeleton necessity: incomplete step verdict")
        quotes = row.get("public_evidence")
        if isinstance(quotes, list):
            # Accept field-labelled quotations, not arbitrary paraphrases or private identities.
            quotes = [
                re.sub(
                    r"^(?:public_seed|public_input_relation|public_identity_relation|referent_type|output_type|visual_clause):\s*",
                    "",
                    q,
                ).strip()
                if isinstance(q, str)
                else q
                for q in quotes
            ]
            row["public_evidence"] = quotes
        if (
            not isinstance(quotes, list)
            or not quotes
            or any(
                not isinstance(q, str) or not q.strip() or q not in public
                for q in quotes
            )
        ):
            raise ValueError("skeleton necessity: evidence must quote public fields")
        if row["passed"] is False:
            if not str(row.get("text_only_derivation") or "").strip():
                raise ValueError("skeleton necessity: rejected without concrete bypass")
            rejected.append(row["step_id"])
    if verdict["passed"] != (not rejected):
        raise ValueError("skeleton necessity: inconsistent aggregate verdict")
    if rejected:
        error = UpstreamQualityError(
            "reasoning_skeleton: unnecessary_visual_steps " + ",".join(rejected)
        )
        error.necessity_verdict = dict(verdict)
        raise error
    return dict(verdict)


def judge_skeleton_visual_necessity(
    client: LLMClient,
    seed: str,
    skeleton: Mapping[str, Any],
    transitions: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    payload = {
        "public_seed": entity_label(seed),
        "public_skeleton": public_reasoning_skeleton(skeleton),
        "private_comparison_only": [
            {
                "step_id": sid,
                "assumed_current_entity": entity_label(str(t.get("from_entity") or "")),
                "expected_next_entity": entity_label(str(t["to_entity"])),
            }
            for sid, t in zip(SKELETON_STEP_IDS, transitions)
        ],
    }
    prompt = """Independently audit whether each image selection is necessary in a three-hop PUBLIC relational skeleton. This is not a check that visual descriptions are present or fluent.
For each hop, assume the solver has correctly obtained its current entity. Temporarily remove this hop's visual description: do the remaining PUBLIC relationship and known current entity already identify the next entity? Also inspect all public fields for definitions or identity clues that bypass this hop. Evaluate X1, X2, X3 separately, including the terminal step.
The assumed_current_entity is a GIVEN for that hop, not something to re-identify in its photo. A photo of an already named aircraft does not become necessary to look up that aircraft's category. Likewise, with a known civilian model, a relation asking for its military trainer derivative can be a direct factual lookup even though the derivative's name is not literally written in the public fields. 'The answer is not explicitly stated' is NOT a valid reason for passing. Ordinary text lookup is permitted in this thought experiment; you are not confined to literal name matching.
First attempt the factual lookup mentally using the given current entity and public relation, and record any concrete result in text_only_derivation. Reject only a demonstrated public-clue derivation to the expected output, not an imagined possible search or your inability to name competitors. For a pass, explain the unresolved pictured-object selection; named alternative entities are optional, not required. Several photos of the same entity do not by themselves establish ambiguity. If you cannot establish a concrete bypass, pass this limited check with an explicit uncertainty reason rather than inventing either a bypass or competing objects. This does not override unsupported-relation or direct-disclosure failures checked elsewhere.
Private comparison identities are supplied solely to verify your conclusion. Their appearance here is NOT disclosure. Do not cite private names, private captions, or a previous output that the solver has not yet obtained as public evidence. An obscure relationship recalled only because you saw the expected answer is not by itself a demonstrated shortcut. Supply a concrete text-only derivation grounded in quoted PUBLIC clues plus the assumed current entity.
Reject unique-fact bridges such as a known aircraft's explicitly specified military trainer variant, or a known person's uniquely identifiable designed park, when these determine the next output without selecting the described image. A generic category or role alone is not automatically a leak. If several plausible objects remain and the picture condition is needed to select one, pass and explain what it distinguishes. Do not invent competing alternatives to justify a pass.
Keep supported image-object selectors: 'the woman on the right in the matched painting' is not identity leakage. Do not reject merely because an ImageSearch result title could reveal the answer; that is allowed. No ImageRead requirement. Searchability alone, a speculative famous guess, or seeing the private reference answer is insufficient to reject. A pass is not proof of safety.
Return strict JSON: {"passed":true,"steps":[{"step_id":"X1","passed":true,"public_evidence":["exact nonempty substring from a public skeleton field"],"text_only_derivation":"empty if no demonstrated bypass, otherwise concrete derivation","reason":"why selecting the picture is or is not necessary"}, ... X2 and X3 in order]}. Overall passed is true iff all three pass. Do not rewrite any field or invent evidence.
Input:\n""" + json.dumps(payload, ensure_ascii=False, indent=2)
    verdict = parse_json_response(
        client._post_chat([{"role": "user", "content": prompt}])
    )
    return validate_visual_necessity_verdict(verdict, skeleton, entity_label(seed))


def _constrained_question_prompt(
    seed: str,
    skeleton: Mapping[str, Any],
    hidden_labels: Sequence[str],
) -> str:
    payload = {
        "public_seed": entity_label(seed),
        "reasoning_skeleton": public_reasoning_skeleton(skeleton),
    }
    return """Write one natural, coherent English question from the structured reasoning skeleton.
You may improve wording, references, and transitions, but may not delete, merge, or abstract away any visual step.
The visual_clause and full required_visual_features are fixed outputs of prior image understanding, attached by the program. Preserve ALL their visual constraints, including positions, colors, counts, negatives and object relationships; do not select only salient details, broaden or narrow the matching set. You may combine duplicate expressions and change grammar/anaphora, not omit distinct conditions. Each later step must clearly depend on the object identified in the preceding step.
The public seed must remain explicit and unambiguous, but an established English alias is acceptable.
Use public_input_relation and public_identity_relation to connect known entity -> visually matched object -> unknown output. These are object relationships, not search instructions or extra filters. A work is not its artist; a building is not the street containing it. Only introduce facts present in these public fields; do not infer identifying information from your own knowledge. No input image is supplied: introduce images through the known entity, not 'this image' without an antecedent.
Preserve every object selector in the public relations, even when absent from the fixed visual_clause. For example, connect 'a painting showing [fixed description]' to 'the woman seated on its right', not 'a person in it'. Keep the image-matching condition and the selected object's identity relation distinct but grammatically connected. Do not flatten a precise anaphoric reference into an ambiguous 'it/they/that person'; each selected output must remain the next step's input. Do not invent a selector missing from the public skeleton.
Write a readable question, preferably two or three short sentences followed by the final ask. Use natural noun phrases such as 'that museum', 'works by this artist', or 'photographs of that building'. Do not write a giant nested if/then sentence. Do not mention Wikipedia, articles, figure numbers, collages, X1/X2/X3, or generation workflow. Do not use 'as a search target', 'the entity corresponding to this image', or 'continue searching'. Unknown outputs must remain unnamed. Do not replace a visual condition with its answer, or add a nonvisual fact that uniquely identifies it.
Integrate visual descriptions into natural referring expressions, rather than commands 'First find photographs ... to identify ... Next locate ... to find ...'. A useful form is 'A painting by [public artist] shows [features]. In the museum holding it, another work ... . Who created ...?' Adapt to the supported relationships; do not copy the example's facts. Express each visual condition once. visual_clause and required_visual_features are two representations of the SAME condition, not separate passages to recite: integrate overlapping information without repeating it. Preserve every distinct constraint and necessary object selector.
Keep connective prose concise but explicit: use supported role-based references to carry one hop's output into the next. Do not restate an entire scene when a clear reference suffices. Do not add scene-setting, explanations of why a clue works, summaries of intermediate results, or instructions telling the reader to perform the implied lookup. Prefer natural phrasing over verbose relative-clause chains, but never collapse distinct objects, obscure a pronoun's antecedent, or bypass a visual dependency merely to shorten the question. Do not invent background facts. A complete question of roughly 150-180 English words is a soft preference, NOT an acceptance rule. If the fixed conditions need more space, exceed it. Reduce repetitive connective prose, not fixed visual details or supported role selectors. Never omit a hop to meet the preference.
Carry qualified relations into the question without strengthening them: a proposed inspiration remains a proposed inspiration, not a verified depiction. Omit empty bridge sentences such as 'this belongs to a specific model/genre'; directly use 'other aircraft of the same model' or 'another work of that genre' when the relationship is already clear. This removes filler, not a reasoning dependency.
Mandatory style: do not use First, Next, Then, identify, locate, browse, search, confirm, or note as imperative solving instructions. State the depicted scenes and their supported relationships declaratively; reserve the question for the final unknown. Do not add an explanatory sentence merely telling the reader to obtain an intermediate entity. The preceding image's owner/creator/object must be the grammatical anchor of the following description, not a detached list of tasks.
Do not explain what a visual pattern means, name its technical subtype, or add a functional/genre definition. Those are potential answers, not connective prose. The final ask must use the supplied relationship to the matched object, not a supplied classification disguised as a question. Do not enrich a generic public type with specialist terminology. If the fixed material itself leaks an answer or contains a contradictory relation, do not silently remove clues or invent a bridge: the validator must reject that upstream defect.
Keep the terminal image grammatically scoped to the preceding unresolved output, rather than adding a standalone summary or a second independent identification riddle. Do not expand an anaphor into a geographic region, nationality, era, famous work, unique achievement or model family from your own knowledge. Ask about the supported selected object IN the visually matched scene, not the sole object satisfying a biographical or technical fact about the previous entity. This is not permission to invent an in-image identity relationship: preserve the supplied relationship exactly in meaning. Do not claim the preceding steps are necessary merely by writing 'that'; do not disguise a defective bridge with generic wording. Preserve all fixed visual conditions and all supported selectors.
Copy answer_type exactly from the skeleton. Return strict JSON only: {{"question":"...","answer_type":"..."}}

Input:
{payload}
""".format(payload=json.dumps(payload, ensure_ascii=False, indent=2))

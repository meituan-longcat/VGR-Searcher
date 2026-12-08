"""Shared graph access and model evidence logging."""

from __future__ import annotations



import time

from urllib.parse import quote

from graph_query_service import GraphQueryClient

from image_recall_filter import classify_recall_image

from image_url_resolver import derive_original_url

from artifact_io import atomic_json

from three_hop_visual_qa import eligible_entity, parse_json_response

from visual_relation_motif_qa import MotifGraphStore


def original_key(row):
    urls = row.get("urls") or []
    for url in urls:
        try:
            return derive_original_url(url) or url
        except Exception:
            continue
    return str(row.get("image_id") or "")


def wiki_url(entity):
    return "https://en.wikipedia.org/wiki/" + quote(entity.lstrip("/"), safe="()_:-")


class ServiceStore(MotifGraphStore):
    """Resident service handles topology; indexed SQLite hydrates image metadata only."""

    def __init__(self, sqlite_path, socket_path):
        super().__init__(sqlite_path)
        self.service = GraphQueryClient(socket_path, timeout=120)
        self.service.health()
        self.hydration_cache = {}
        self.stats_cache = {}

    def incident_references(self, entity, limit=1200):
        neighbors = self.service.request(
            {
                "op": "image_neighbors",
                "entity": entity,
                "config": {"max_scan_rows": limit},
            }
        )
        grouped = {}
        for neighbor in neighbors:
            dst = neighbor["dst"]
            if not eligible_entity(dst) or ":" in dst.lstrip("/"):
                continue
            if dst not in self.stats_cache:
                self.stats_cache[dst] = self.entity_stats(dst)
            if int(self.stats_cache[dst].get("image_count") or 0) < 3:
                continue
            for iid in neighbor.get("support_image_ids", []):
                if iid not in self.hydration_cache:
                    self.hydration_cache[iid] = self.image(iid)
                source = self.hydration_cache[iid]
                if not source or classify_recall_image(source).get("excluded"):
                    continue
                row = grouped.setdefault(
                    iid, {**source, "entities": [], "anchor_candidates": []}
                )
                row["anchor_candidates"].append(dst)
                row["entities"] = sorted(set(row["entities"] + [entity, dst]))
        return list(grouped.values())


def image_dimensions(path):
    from PIL import Image

    with Image.open(path) as im:
        return list(im.size)


def call_json(client, prompt, output, stage, images=()):
    output.mkdir(parents=True, exist_ok=True)
    (output / (stage + "_prompt.txt")).write_text(prompt, encoding="utf-8")
    started = time.time()
    content = [{"type": "text", "text": prompt}]
    for image in images:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": client._image_to_data_url(image)},
            }
        )
    raw = client._post_chat(
        [{"role": "user", "content": content if images else prompt}]
    )
    (output / (stage + "_raw.txt")).write_text(raw, encoding="utf-8")
    result = parse_json_response(raw)
    atomic_json(output / (stage + ".json"), result)
    atomic_json(
        output / (stage + "_call.json"),
        {
            "model": client.model,
            "seconds": time.time() - started,
            "image_paths": [str(p) for p in images],
        },
    )
    return result

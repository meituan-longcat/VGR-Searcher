"""Shared bounded sampling without absolute heat thresholds or score ranking."""

import hashlib
import random
import visual_identity as identity

VERSION = "distinct_entity_median3_v2_image_guard"


def rng_for(value):
    return random.Random(int(hashlib.sha256(str(value).encode()).hexdigest(), 16))


def choose_edge(rows, meta, heat_lookup, rng, forbidden=()):
    """Rows contain dst and edge metadata; query only drawn identities."""
    blocked = {identity.key(e, meta) for e in forbidden}
    grouped = {}
    for row in rows:
        key = identity.key(row["dst"], meta)
        if key not in blocked:
            grouped.setdefault(key, []).append(row)
    keys = sorted(grouped)
    drawn = rng.sample(keys, min(3, len(keys)))
    sampled = [dict(rng.choice(grouped[key])) for key in drawn]
    heats = {row["dst"]: int(heat_lookup(row["dst"])) for row in sampled}
    sampled.sort(key=lambda row: heats[row["dst"]])
    winner = sampled[len(sampled) // 2] if sampled else None
    audit = {
        "mode": VERSION,
        "candidate_entity_count": len(keys),
        "heat": heats,
        "sample": [
            {
                "entity": row["dst"],
                "heat": heats[row["dst"]],
                "direction": row.get("direction"),
                "image_id": (row.get("target_image") or {}).get("image_id"),
                "support_image_ids": row.get("support_image_ids", []),
            }
            for row in sampled
        ],
        "chosen_entity": winner["dst"] if winner else None,
    }
    return winner, audit


def plan_paths(
    seed,
    neighbor_lookup,
    meta_lookup,
    heat_lookup,
    path_limit,
    forbidden_entities=(),
    forbidden_image_ids=(),
):
    """One random walk per budgeted attempt; three visual edges per full path."""
    rng = rng_for(seed + "|" + VERSION)
    paths, seen = [], set()
    neighbors, metadata, heats = {}, {}, {}

    def meta_for(names):
        missing = sorted(set(names) - set(metadata))
        if missing:
            metadata.update(meta_lookup(missing))
        return metadata

    def heat_for(entity):
        if entity not in heats:
            heats[entity] = heat_lookup(entity)
        return heats[entity]

    for attempt in range(path_limit):
        entities, edges = [seed], []
        used_images = set(forbidden_image_ids)
        for hop in range(3):
            current = entities[-1]
            if current not in neighbors:
                neighbors[current] = neighbor_lookup(current)
            rows = [
                {
                    **row,
                    "support_image_ids": [
                        i for i in row["support_image_ids"] if i not in used_images
                    ],
                }
                for row in neighbors[current]
            ]
            rows = [row for row in rows if row["support_image_ids"]]
            blocked = entities + list(forbidden_entities)
            meta = meta_for(blocked + [row["dst"] for row in rows])
            edge, audit = choose_edge(rows, meta, heat_for, rng, forbidden=blocked)
            if edge is None:
                break
            edges.append(
                {
                    **edge,
                    "src": current,
                    "score": 0.0,
                    "score_components": {},
                    "sampling": audit,
                }
            )
            entities.append(edge["dst"])
            used_images.update(edge["support_image_ids"])
        if len(edges) != 3:
            continue
        signature = tuple(
            (e["src"], e["dst"], e["direction"], tuple(e["support_image_ids"]))
            for e in edges
        )
        if signature in seen:
            continue
        seen.add(signature)
        paths.append(
            {
                "entities": entities,
                "edges": edges,
                "score": 0.0,
                "sampling_version": VERSION,
                "sampling_attempt": attempt,
            }
        )
    return paths

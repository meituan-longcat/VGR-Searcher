"""Incremental mixed recall/visual walks with injected original median sampling.

No model or storage calls are made here. Dependencies supply graph rows, metadata,
original entity identity and median choice, and visual asset preparation.
"""

import hashlib
import random


class IneligibleVisual(Exception):
    """An expected visual quality rejection; technical exceptions must propagate."""


def sample_paths(
    seed,
    solve_kinds,
    neighbor_lookup,
    meta_lookup,
    heat_lookup,
    choose_edge,
    identity_key,
    visual_check,
    path_limit=3,
    max_resamples=5,
    forbidden_entities=(),
    forbidden_image_ids=(),
    rng=None,
    on_event=None,
):
    """Yield prepared three-hop proposals, expanding outward from the answer.

    ``meta_lookup(names)`` returns a metadata mapping. ``choose_edge`` has the
    original median_entity_sampling signature and returns ``(row, audit)``.
    ``visual_check(solve_edge, one_based_index, accepted_assets)`` returns an
    opaque prepared transition. Accepted assets are keyed by solve IDs X1..X3.
    Retry limits apply per hop; path_limit bounds complete or aborted attempts.
    """
    if len(solve_kinds) != 3 or any(k not in "VT" for k in solve_kinds):
        raise ValueError("solve_kinds must contain exactly three V/T kinds")
    if path_limit < 0 or max_resamples < 0:
        raise ValueError("sampling budgets must be nonnegative")
    if rng is None:
        rng = random.Random(
            int(hashlib.sha256((str(seed) + "|mixed_median3").encode()).hexdigest(), 16)
        )
    metadata, neighbors, heats, tried = {}, {}, {}, {}

    def meta_for(names):
        missing = sorted(set(names) - set(metadata))
        if missing:
            metadata.update(meta_lookup(missing))
        return metadata

    def heat_for(entity):
        if entity not in heats:
            heats[entity] = heat_lookup(entity)
        return heats[entity]

    def signature(edge, kind):
        return (
            kind,
            identity_key(edge["dst"], metadata),
            edge.get("direction", "forward") if kind == "V" else "forward",
            tuple(edge.get("support_image_ids", ())) if kind == "V" else (),
        )

    for attempt in range(path_limit):
        entities, edges, assets, sampling = [seed], [], {}, []
        used_images = set(forbidden_image_ids)
        prefix = ()

        def emit(event):
            event = {"path_attempt": attempt, **event}
            sampling.append(event)
            if on_event:
                on_event(event)

        for outward_index, kind in enumerate(reversed(solve_kinds)):
            current = entities[-1]
            lookup_key = (current, kind)
            if lookup_key not in neighbors:
                neighbors[lookup_key] = list(neighbor_lookup(current, kind))
            blocked = entities + list(forbidden_entities)
            meta_for(blocked + [row["dst"] for row in neighbors[lookup_key]])
            blocked_keys = {identity_key(entity, metadata) for entity in blocked}
            context = (identity_key(seed, metadata), prefix, kind)
            rejected = tried.setdefault(context, set())
            accepted = False
            for retry in range(max_resamples + 1):
                rows = []
                for raw in neighbors[lookup_key]:
                    row = dict(raw)
                    if identity_key(row["dst"], metadata) in blocked_keys:
                        continue
                    if kind == "V":
                        row["support_image_ids"] = [
                            i
                            for i in row.get("support_image_ids", ())
                            if i not in used_images
                        ]
                        if not row["support_image_ids"]:
                            continue
                    if signature(row, kind) not in rejected:
                        rows.append(row)
                edge, audit = choose_edge(
                    rows, metadata, heat_for, rng, forbidden=blocked
                )
                solve_index = 3 - outward_index
                emit(
                    {
                        "event": "selection",
                        "solve_step_index": solve_index,
                        "kind": kind,
                        "retry": retry,
                        "audit": audit,
                    }
                )
                if edge is None:
                    break
                edge = {**edge, "src": current, "kind": kind}
                edge_signature = signature(edge, kind)
                solve_edge = {
                    **edge,
                    "src": edge["dst"],
                    "dst": current,
                    "direction": (
                        "reverse"
                        if edge.get("direction", "forward") == "forward"
                        else "forward"
                    )
                    if kind == "V"
                    else "forward",
                }
                if kind == "V":
                    try:
                        transition = visual_check(solve_edge, solve_index, dict(assets))
                    except IneligibleVisual as exc:
                        rejected.add(edge_signature)
                        emit(
                            {
                                "event": "visual_rejected",
                                "solve_step_index": solve_index,
                                "retry": retry,
                                "entity": edge["dst"],
                                "reason": str(exc),
                            }
                        )
                        continue
                    assets[f"X{solve_index}"] = transition
                    used_images.update(edge["support_image_ids"])
                edges.append(solve_edge)
                entities.append(edge["dst"])
                prefix += (edge_signature,)
                accepted = True
                # Only the final extension is exhausted on a complete path.
                # Earlier choices can be reused with different downstream choices.
                if outward_index == 2:
                    rejected.add(edge_signature)
                break
            if not accepted:
                emit({"event": "path_aborted", "solve_step_index": 3 - outward_index})
                break
        if len(edges) != 3:
            continue
        steps = []
        for index, edge in enumerate(reversed(edges), 1):
            steps.append(
                {
                    "step_id": f"X{index}",
                    "kind": edge["kind"],
                    "depends_on": None if index == 1 else f"X{index - 1}",
                    "edge": edge,
                }
            )
        emit({"event": "path_complete"})
        yield {
            "proposal": {
                "public_anchor": entities[-1],
                "answer_entity": seed,
                "entities": list(reversed(entities)),
                "steps": steps,
            },
            "prepared_assets": assets,
            "sampling": sampling,
        }

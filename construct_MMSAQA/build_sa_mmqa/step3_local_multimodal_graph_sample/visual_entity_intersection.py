#!/usr/bin/env python3
"""Independent visual branch predicates, followed by a grounded entity intersection."""

from __future__ import annotations

from llm_client import validation_client

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import html
import itertools
import json
import os
from pathlib import Path
import re
import time

from joint_visual_disambiguation import (
    ServiceStore,
    original_key,
    wiki_url,
    call_json,
    image_dimensions,
)
from image_metadata_similarity import (
    image_entities,
    rank_images_by_metadata,
    is_page_level_long_caption,
    caption_tokens,
)
from image_recall_filter import classify_recall_image
from three_hop_visual_qa import (
    DEFAULT_IMAGE_SQLITE,
    PublicImageResolver,
    LLMClient,
    entity_label,
    eligible_entity,
    _download_image,
    ImageServiceError,
)
from visual_relation_motif_qa import _resolve_rows
from visual_relation_motif_v2 import (
    MotifV2Config,
    _render_candidate_sheet,
)
from artifact_io import atomic_json
import visual_entity_intersection_prompts as prompts
import visual_identity as identity
import median_entity_sampling as median_sampling

VERSION = "visual_intersection_v1"
QUESTION_VERSION = "intersection_public_relations_v2_english_only"
MAX_REVISE_CALLS = 4
PUBLIC_FORBIDDEN = re.compile(
    r"\b(wikipedia|wiki|article|webpage|collage|confuser|target image|candidate set)\b",
    re.I,
)


class TargetUnavailable(ValueError):
    def __init__(self, image_id, message):
        self.image_id = image_id
        super().__init__(message)


def usable(row):
    return (
        bool(row.get("urls"))
        and not classify_recall_image(row).get("excluded")
        and not is_page_level_long_caption(row.get("caption"))
    )


def mentioned(entity, caption):
    name = entity_label(entity).split(" (")[0].casefold()
    return len(name) >= 4 and name in html.unescape(str(caption or "")).casefold()


class IntersectionStore(ServiceStore):
    def __init__(self, sqlite_path, socket_path):
        super().__init__(sqlite_path, socket_path)
        self.pool_cache = {}

    def anchor_heat(self, entity):
        return self.service.entity_heat(entity)

    def pool(self, anchor):
        if anchor not in self.pool_cache:
            rows = self.source_images(anchor, limit=200) + self.reverse_images(
                anchor, limit=200
            )
            self.hydrate_image_entities(rows)
            unique = {}
            for row in rows:
                if not usable(row):
                    continue
                key = original_key(row)
                if key not in unique:
                    unique[key] = dict(row)
                else:
                    unique[key]["entities"] = sorted(
                        set(unique[key].get("entities", []))
                        | set(row.get("entities", []))
                    )
            self.pool_cache[anchor] = list(unique.values())
        return self.pool_cache[anchor]


def candidates_for(row, anchor, hidden, meta=None, limit=12):
    # Exclude the WHOLE image if ANY associated entity is T (including QID aliases).
    # Its other entity links must not contribute to B ranking or competitor pools.
    entities = image_entities(row)
    if meta is None:
        meta = identity.metadata(list(entities) + [anchor, hidden])
    excluded = {identity.key(anchor, meta), identity.key(hidden, meta)}
    if identity.key(hidden, meta) in {
        identity.key(e, meta) for e in entities
    } or mentioned(hidden, row.get("caption")):
        return []
    candidates = [
        e
        for e in entities
        if identity.key(e, meta) not in excluded
        and eligible_entity(e)
        and ":" not in e.lstrip("/")
    ]
    candidates.sort(key=lambda e: (-int(mentioned(e, row.get("caption"))), e))
    return candidates if limit is None else candidates[:limit]


def heat_reference_order(seed, references, store, attempt):
    rows = []
    for row in references:
        if usable(row):
            for anchor in row.get("anchor_candidates") or []:
                rows.append({"dst": anchor, "target_image": row})
    meta = identity.metadata([seed] + [row["dst"] for row in rows])
    winner, audit = median_sampling.choose_edge(
        rows,
        meta,
        store.anchor_heat,
        median_sampling.rng_for(seed + "|A|" + str(attempt)),
        forbidden=[seed],
    )
    return ([(winner["dst"], winner["target_image"])] if winner else []), audit


def max_shared_branch(seed, references, order, store, cache, attempt):
    """Choose B by unique non-T shared identities, never target-image similarity."""
    if not order:
        return []
    a, image_a = order[0]
    names = {seed, a} | {
        e
        for row in references
        for e in list(row.get("anchor_candidates") or []) + list(image_entities(row))
    }
    meta = identity.metadata(names)
    blocked = {identity.key(seed, meta), identity.key(a, meta)}
    by_b = {}
    for row in references:
        if not usable(row) or original_key(row) == original_key(image_a):
            continue
        # Preserve the existing guard against reusing an A-linked image as B's target.
        if identity.key(a, meta) in {
            identity.key(e, meta) for e in image_entities(row)
        }:
            continue
        for b in row.get("anchor_candidates") or []:
            key = identity.key(b, meta)
            if key not in blocked and eligible_entity(b) and ":" not in b.lstrip("/"):
                by_b.setdefault(key, []).append((b, row))

    def pool_keys(anchor):
        if anchor not in cache:
            pool = store.pool(anchor)
            pm = identity.metadata(
                {seed, anchor} | {e for row in pool for e in image_entities(row)}
            )
            cache[anchor] = {
                identity.key(e, pm)
                for row in pool
                for e in candidates_for(row, anchor, seed, meta=pm, limit=None)
            }
        return cache[anchor]

    a_keys = pool_keys(a)
    rng = median_sampling.rng_for(seed + "|max_shared_B|" + str(attempt))
    keys = sorted(by_b)
    rng.shuffle(keys)
    winner = None
    best = -1
    scores = []
    for key in keys:
        pairs = sorted(by_b[key], key=lambda p: (p[0], original_key(p[1])))
        b = pairs[0][0]
        common = (a_keys & pool_keys(b)) - blocked - {key}
        count = len(common)
        scores.append({"entity": b, "qid_or_entity": key, "shared_count": count})
        if count > best:
            best = count
            winner = (b, rng.choice(pairs)[1], sorted(common))
    if winner is None:
        return []
    b, image_b, common = winner
    edges = [
        {
            "role": "branch_" + side,
            "anchor_entity": anchor,
            "output_entity": seed,
            "target_image": dict(image),
        }
        for side, anchor, image in [("a", a, image_a), ("b", b, image_b)]
    ]
    return [
        {
            "motif": "join",
            "seed_entity": seed,
            "public_entities": [a, b],
            "answer_entities": [seed],
            "edges": edges,
            "score": best,
            "path_similarity": {"used_for_selection": False},
            "b_selection": {
                "mode": "max_shared_non_target_qids",
                "shared_count": best,
                "shared_qids_or_entities": common,
                "candidate_scores": scores,
                "tie_break": "seeded_random",
                "image_selection": "seeded_random_valid_support",
            },
        }
    ]


def enrich_plans(seed, store):
    config = MotifV2Config()
    references = store.incident_references(seed, config.incident_scan_limit)
    store.hydrate_image_entities(references)
    proposals = []
    pool_key_cache = {}
    # Bounded metadata-only retries of the first edge, not extra model calls.
    for attempt in range(6):
        order, audit = heat_reference_order(seed, references, store, attempt)
        group = max_shared_branch(
            seed, references, order, store, pool_key_cache, attempt
        )
        if not group:
            if not order:
                break
            first_id = order[0][1]["image_id"]
            references = [row for row in references if row["image_id"] != first_id]
            continue
        for plan in group:
            chosen = plan["public_entities"][0]
            plan["anchor_selection"] = {
                **audit,
                "chosen_a": chosen,
                "chosen_a_heat": audit["heat"][chosen],
            }
        proposals.extend(group)
        first_id = group[0]["edges"][0]["target_image"]["image_id"]
        references = [row for row in references if row["image_id"] != first_id]
    output, seen = [], set()
    for raw in proposals:
        a, b = raw["public_entities"]
        try:
            identity.validate_branches(a, b, seed)
        except ValueError:
            continue
        if (a, b) in seen:
            continue
        seen.add((a, b))
        if original_key(raw["edges"][0]["target_image"]) == original_key(
            raw["edges"][1]["target_image"]
        ):
            continue
        raw_pools = {s: store.pool(e) for s, e in [("A", a), ("B", b)]}
        names = {a, b, seed} | {
            e
            for pool in raw_pools.values()
            for row in pool
            for e in image_entities(row)
        }
        meta = identity.metadata(names)
        canonical = {}
        for e in sorted(names):
            canonical.setdefault(identity.key(e, meta), e)
        blocked = {identity.key(e, meta) for e in (a, b, seed)}
        pools = {}
        entity_sets = []
        for side, anchor in [("A", a), ("B", b)]:
            rows = []
            for row in raw_pools[side]:
                entities = sorted(
                    {
                        canonical[identity.key(e, meta)]
                        for e in candidates_for(
                            row, anchor, seed, meta=meta, limit=None
                        )
                        if identity.key(e, meta) not in blocked
                    }
                )
                if entities:
                    rows.append({**row, "candidate_entities": entities})
            pools[side] = rows
            entity_sets.append({e for row in rows for e in row["candidate_entities"]})
        common = sorted(entity_sets[0] & entity_sets[1])
        # Two different shared alternatives are needed for two-sided ablations.
        output.append(
            {
                **raw,
                "common_alternatives": common,
                "pools": pools,
                "raw_candidate_entities": {
                    "A": sorted(entity_sets[0] | {seed}),
                    "B": sorted(entity_sets[1] | {seed}),
                },
            }
        )
    output.sort(key=lambda p: -len(p["common_alternatives"]))
    return output


def ranked_competitors(target, pool, common, anchor, hidden):
    ranked = rank_images_by_metadata(target, pool, exclude_entities=[anchor, hidden])
    rank = {original_key(row): i for i, row in enumerate(ranked)}
    groups = {}
    for row in ranked:
        if original_key(row) == original_key(target):
            continue
        for entity in row["candidate_entities"]:
            groups.setdefault(entity, []).append(row)
    entity_order = sorted(
        groups, key=lambda e: (e not in common, rank[original_key(groups[e][0])], e)
    )
    ordered, seen = [], set()
    for depth in range(2):
        for entity in entity_order:
            if depth < len(groups[entity]):
                row = groups[entity][depth]
                key = original_key(row)
                if key not in seen:
                    ordered.append(row)
                    seen.add(key)
    return ordered


def materialize_target(side, seed, plan, resolver, output):
    edge = plan["edges"][0 if side == "A" else 1]
    target = dict(edge["target_image"])
    resolved = _resolve_rows([target], resolver, 1)
    if not resolved:
        raise TargetUnavailable(
            target["image_id"], "target image cannot be resolved: " + side
        )
    target = {**resolved[0], "slot": "T", "candidate_entities": [seed]}
    folder = output / side
    folder.mkdir(parents=True, exist_ok=True)
    target_path = folder / "target.jpg"
    try:
        _download_image(str(target["public_image_url"]), target_path, 45)
    except ImageServiceError:
        raise
    except Exception as exc:
        raise TargetUnavailable(
            target["image_id"], "target download failed: " + side + ": " + str(exc)
        ) from exc
    target["local_path"] = str(target_path)
    if max(image_dimensions(target_path)) > 960:
        raise ValueError("target exceeds 960 pixels")
    return target


def materialize_branch(side, seed, plan, resolver, output, target):
    edge = plan["edges"][0 if side == "A" else 1]
    anchor = edge["anchor_entity"]
    folder = output / side
    ordered = ranked_competitors(
        target, plan["pools"][side], set(plan["common_alternatives"]), anchor, seed
    )
    rows, seen, counts = [], {original_key(target)}, Counter()
    for offset in range(0, min(len(ordered), 30), 6):
        for row in _resolve_rows(ordered[offset : offset + 6], resolver, 6):
            key = original_key(row)
            if key in seen or row["image_key"] == target["image_key"]:
                continue
            candidates = row.get("candidate_entities") or candidates_for(
                row, anchor, seed
            )
            meta = identity.metadata(
                list(candidates) + list(plan["public_entities"]) + [seed]
            )
            blocked = {
                identity.key(e, meta) for e in list(plan["public_entities"]) + [seed]
            }
            candidates = [e for e in candidates if identity.key(e, meta) not in blocked]
            if not candidates or all(counts[e] >= 2 for e in candidates):
                continue
            path = folder / "images" / (str(row["image_key"]) + ".img")
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                _download_image(str(row["public_image_url"]), path, 45)
                if max(image_dimensions(path)) > 960:
                    continue
            except ImageServiceError:
                # Do not silently turn a transport outage into too few competitors.
                raise
            except Exception:
                continue
            row.update(
                slot="C" + str(len(rows) + 1),
                local_path=str(path),
                candidate_entities=candidates,
            )
            rows.append(row)
            seen.add(key)
            counts.update(candidates)
            if len(rows) == 6:
                break
        if len(rows) == 6:
            break
    if len(rows) < 2:
        raise ValueError("fewer than two grounded non-target image candidates: " + side)
    sheet = folder / "competitors.jpg"
    rows = _render_candidate_sheet(rows, sheet, folder / "images", 45)
    pack = {
        "side": side,
        "anchor": anchor,
        "target_entity": seed,
        "target": target,
        "competitors": rows,
        "sheet_path": str(sheet),
        "topology_common_alternatives": plan["common_alternatives"],
    }
    atomic_json(folder / "images.json", pack)
    return pack


def context_for(pack):
    return {
        "public_anchor": entity_label(pack["anchor"]),
        "hidden_target_entity": pack["target_entity"],
        "image_order": ["separate target image T", "competitor sheet C1-C6"],
        "images": [
            {
                "id": row["slot"],
                "candidate_entities": row["candidate_entities"],
                "caption": row.get("caption"),
                "source": row.get("source_url"),
            }
            for row in [pack["target"]] + pack["competitors"]
        ],
    }


def assess_branch(result, pack):
    if result.get("passed") is not True:
        raise ValueError("branch rejected: " + str(result.get("issues")))
    for field in (
        "public_context",
        "public_condition",
        "subject_kind",
        "referent_role",
    ):
        if not isinstance(result.get(field), str) or not result[field].strip():
            raise ValueError("missing branch field: " + field)
    public = result["public_context"] + " " + result["public_condition"]
    if PUBLIC_FORBIDDEN.search(public) or mentioned(pack["target_entity"], public):
        raise ValueError("public branch text exposes source/target")
    mapping = {row["slot"]: row for row in [pack["target"]] + pack["competitors"]}
    rows = result.get("rows")
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise ValueError("missing image assessments")
    ids = [r.get("id") for r in rows]
    if len(ids) != len(mapping) or set(ids) != set(mapping):
        raise ValueError("branch must assess every image exactly once")
    universe, selected, excluded = set(), set(), []
    by_id = {r["id"]: r for r in rows}
    for iid, row in by_id.items():
        if row.get("identity_supported") is not True:
            if iid == "T":
                raise ValueError("target identity is not grounded")
            excluded.append(iid)
            continue
        entity = row.get("entity")
        if (
            not isinstance(entity, str)
            or entity not in mapping[iid]["candidate_entities"]
            or not row.get("identity_evidence")
        ):
            raise ValueError("unsupported pictured identity: " + iid)
        relation = row.get("identity_relation")
        if (
            not isinstance(relation, str)
            or not relation.strip()
            or relation in ("unknown", "associated_topic")
        ):
            raise ValueError("missing grounded image-to-entity relation: " + iid)
        # The compared entity need not be the visible subject (e.g. artwork -> creator).
        # Legacy direct-depiction records are safe to migrate; other roles need a new judgement.
        if "resolves_to_hidden_target" not in row and relation == "depicted_subject":
            row["resolves_to_hidden_target"] = row.get("depicts_hidden_target")
        if type(row.get("resolves_to_hidden_target")) is not bool:
            raise ValueError("missing hidden target assessment: " + iid)
        if iid != "T" and (
            entity == pack["target_entity"] or row["resolves_to_hidden_target"]
        ):
            excluded.append(iid)
            continue
        if type(row.get("matches")) is not bool or not row.get("visual_evidence"):
            raise ValueError("uncertain visual membership: " + iid)
        universe.add(entity)
        if row["matches"]:
            selected.add(entity)
    if (
        by_id["T"].get("entity") != pack["target_entity"]
        or by_id["T"].get("matches") is not True
        or by_id["T"].get("resolves_to_hidden_target") is not True
    ):
        raise ValueError(
            "target image must map to the hidden entity and satisfy the condition"
        )
    if len(universe) < 3:
        raise ValueError("fewer than three supported entities in branch universe")
    # A too-specific first predicate makes the other side redundant. Let the
    # paired recovery state machine handle it; final acceptance still requires
    # at least two matching entities per branch in intersection_check().
    result["locally_unique_condition"] = len(selected) == 1
    result["grounded_universe"] = sorted(universe)
    result["matching_entities"] = sorted(selected)
    result["unsupported_competitor_ids"] = excluded
    return result


def coordinate(a, b, target, attempts=None):
    attempts = attempts or {}
    sa, sb = set(a["matching_entities"]), set(b["matching_entities"])
    conflicts = sorted((sa & sb) - {target})
    if not conflicts:
        intersection_check(a, b, target)
        return {}
    if len(conflicts) > 12:
        raise ValueError("too many conflicts for bounded coordination")
    proposals = []
    for assignment in itertools.product(("A", "B"), repeat=len(conflicts)):
        drops = {
            s: {e for e, side in zip(conflicts, assignment) if side == s}
            for s in ("A", "B")
        }
        narrowed = [
            dict(r, matching_entities=sorted(set(r["matching_entities"]) - drops[s]))
            for s, r in (("A", a), ("B", b))
        ]
        try:
            intersection_check(*narrowed, target)
        except ValueError:
            continue
        hints = {
            s: {
                "shared_conflicts": conflicts,
                "exclude_entities": sorted(drops[s]),
                "retain_target": target,
                "previous_matching_entities": r["matching_entities"],
                "instruction": "Narrow only if visible evidence supports it; retain at least one non-target entity.",
            }
            for s, r in (("A", a), ("B", b))
            if drops[s]
        }
        score = (
            sum(attempts.get(s, 0) for s in hints),
            len(hints),
            max(map(len, drops.values())),
            assignment,
        )
        proposals.append((score, hints))
    if not proposals:
        raise ValueError(
            "no narrowing-only allocation preserves two-sided ambiguity and necessity"
        )
    return min(proposals, key=lambda p: p[0])[1]


def intersection_check(a, b, target):
    ua, ub = set(a["grounded_universe"]), set(b["grounded_universe"])
    sa, sb = set(a["matching_entities"]), set(b["matching_entities"])
    if len(sa) < 2 or len(sb) < 2 or sa & sb != {target}:
        raise ValueError(
            "final conditions do not leave a unique entity intersection with branch alternatives"
        )
    no_a, no_b = ua & sb, sa & ub
    if len(no_a) < 2 or len(no_b) < 2:
        raise ValueError(
            "one visual condition is redundant in local candidate ablation"
        )
    return {
        "unfiltered_A": sorted(ua),
        "unfiltered_B": sorted(ub),
        "filtered_A": sorted(sa),
        "filtered_B": sorted(sb),
        "intersection": [target],
        "without_A_condition": sorted(no_a),
        "without_B_condition": sorted(no_b),
        "scope": "inspected grounded candidates, not all web images",
    }


def branch_call(
    client, pack, output, phase, previous=None, hints=None, *, stage=None, restart=False
):
    context = context_for(pack)
    if previous is not None:
        context.update(
            previous_condition={
                k: previous[k]
                for k in (
                    "public_context",
                    "public_condition",
                    "subject_kind",
                    "referent_role",
                )
            },
            coordination_hints=hints,
            previous_rows=previous["rows"],
        )
    prompt = (
        prompts.REDESCRIBE
        if restart
        else prompts.DESCRIBE
        if phase == 1
        else prompts.REFINE
    )
    stage = stage or "round_" + str(phase)
    result = call_json(
        client,
        prompt.replace("{context}", json.dumps(context, ensure_ascii=False)),
        output / pack["side"],
        stage,
        [Path(pack["target"]["local_path"]), Path(pack["sheet_path"])],
    )
    result = assess_branch(result, pack)
    if previous is not None:
        if restart:
            validate_mapping(previous, result)
        else:
            validate_narrowing(previous, result)
    atomic_json(output / pack["side"] / (stage + "_assessed.json"), result)
    return result


def validate_mapping(previous, current):
    original = {r["id"]: r for r in previous["rows"]}
    for row in current["rows"]:
        prior = original[row["id"]]
        if row.get("identity_supported") is True:
            if prior.get("identity_supported") is not True or any(
                row.get(k) != prior.get(k) for k in ("entity", "identity_relation")
            ):
                raise ValueError(
                    "refinement changed image-to-entity mapping: " + row["id"]
                )


def validate_narrowing(previous, current):
    validate_mapping(previous, current)
    original = {r["id"]: r for r in previous["rows"]}
    for row in current["rows"]:
        if (
            row.get("matches") is True
            and original[row["id"]].get("matches") is not True
        ):
            raise ValueError("refinement expanded image membership: " + row["id"])
    if not set(current["matching_entities"]) <= set(previous["matching_entities"]):
        raise ValueError("refinement expanded entity membership")


def resolve_branches(seed, packs, first, output, client):
    final = dict(first)
    initial = sorted(
        set(first["A"]["matching_entities"]) & set(first["B"]["matching_entities"])
    )
    trace = {
        "initial_intersection": initial,
        "initial_matching_entities": {
            s: r["matching_entities"] for s, r in first.items()
        },
        "refined_sides": [],
        "redescribe_calls": 0,
        "redescribe_used": False,
        "revision_calls": 0,
        "max_revision_calls": MAX_REVISE_CALLS,
        "history": [],
        "mode": "redundancy_recovery_then_directed_narrowing",
        "scope": "inspected candidates only",
    }
    attempts = Counter()

    def save():
        atomic_json(output / "condition_selection.json", trace)

    def reject(reason):
        trace.update(status="rejected", rejection_reason=reason)
        save()
        raise ValueError(reason)

    save()
    while True:
        sa, sb = (set(final[s]["matching_entities"]) for s in ("A", "B"))
        ua, ub = (set(final[s]["grounded_universe"]) for s in ("A", "B"))
        trace["current_intersection"] = sorted(sa & sb)
        try:
            proof = intersection_check(final["A"], final["B"], seed)
        except ValueError:
            proof = None
        if proof is not None:
            trace.update(
                status="passed",
                final_intersection=proof["intersection"],
                second_round_skipped=not (
                    trace["redescribe_calls"] or trace["revision_calls"]
                ),
            )
            save()
            return final, proof, trace

        redundant = [
            s for s, values in (("A", ua & sb), ("B", sa & ub)) if len(values) < 2
        ]
        if redundant:
            if trace["redescribe_used"]:
                reject(
                    "visual condition still redundant after one paired re-description"
                )
            trace["redescribe_used"] = True
            info = {
                "redundant_sides": redundant,
                "current_intersection": sorted(sa & sb),
                "without_A_condition": sorted(ua & sb),
                "without_B_condition": sorted(sa & ub),
                "shared_grounded_entities": sorted(ua & ub),
                "instruction": "Choose a new truthful predicate; do not force any entity to match.",
            }
            event = {
                "action": "redescribe_both",
                "diagnostic": info,
                "completed_sides": [],
            }
            trace["history"].append(event)
            replacements = {}
            for side in ("A", "B"):
                trace["redescribe_calls"] += 1
                save()
                try:
                    replacements[side] = branch_call(
                        client,
                        packs[side],
                        output,
                        1,
                        final[side],
                        info,
                        stage="redescribe_1",
                        restart=True,
                    )
                except Exception as exc:
                    reject(
                        "paired re-description failed: "
                        + side
                        + ": "
                        + type(exc).__name__
                        + ": "
                        + str(exc)
                    )
                event["completed_sides"].append(side)
                save()
            final = replacements
            continue

        if trace["revision_calls"] >= MAX_REVISE_CALLS:
            reject("revision budget exhausted without a unique necessary intersection")
        try:
            hints = coordinate(final["A"], final["B"], seed, attempts)
        except ValueError as exc:
            reject(str(exc))
        if not hints:
            reject("no conflict-directed revision available")
        side = min(hints, key=lambda s: (attempts[s], s))
        attempts[side] += 1
        trace["revision_calls"] += 1
        stage = "revise_%02d" % trace["revision_calls"]
        hint = dict(
            hints[side],
            attempt=trace["revision_calls"],
            max_attempts=MAX_REVISE_CALLS,
            previous_revision_feedback=[
                e for e in trace["history"] if e["action"] == "revise"
            ][-3:],
        )
        event = {
            "action": "revise",
            "side": side,
            "stage": stage,
            "exclude_entities": hint["exclude_entities"],
            "before": final[side]["matching_entities"],
        }
        trace["history"].append(event)
        save()
        try:
            revised = branch_call(
                client, packs[side], output, 2, final[side], hint, stage=stage
            )
        except Exception as exc:
            event.update(
                status="rejected_revision", error=type(exc).__name__ + ": " + str(exc)
            )
        else:
            final[side] = revised
            event.update(status="assessed", after=revised["matching_entities"])
            if side not in trace["refined_sides"]:
                trace["refined_sides"].append(side)
        save()


def build_case(seed, plan, resolver, output, model):
    identity.validate_branches(*plan["public_entities"], seed)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(
        output / "selected_path.json", {k: v for k, v in plan.items() if k != "pools"}
    )
    # Verify both fixed targets before spending time downloading competitor pools.
    targets = {
        side: materialize_target(side, seed, plan, resolver, output)
        for side in ("A", "B")
    }
    if targets["A"]["image_key"] == targets["B"]["image_key"]:
        raise ValueError("two branches resolve to the same target image")
    packs = {
        side: materialize_branch(side, seed, plan, resolver, output, targets[side])
        for side in ("A", "B")
    }
    common = set(
        e for r in packs["A"]["competitors"] for e in r["candidate_entities"]
    ) & set(e for r in packs["B"]["competitors"] for e in r["candidate_entities"])
    if len(common) < 2:
        raise ValueError(
            "resolved pictures have fewer than two shared non-target candidate entities"
        )
    client = LLMClient(model=model, timeout=120, max_tokens=6500)
    vision = validation_client(timeout=120, max_tokens=6500)
    first = {side: branch_call(vision, packs[side], output, 1) for side in ("A", "B")}
    return finish_case(seed, packs, first, output, client)


def finish_case(seed, packs, first, output, client):
    final, proof, selection = resolve_branches(seed, packs, first, output, client)
    for side in final:
        atomic_json(output / side / "final_assessed.json", final[side])
    atomic_json(output / "intersection.json", proof)
    context = {
        "public_anchors": {s: entity_label(packs[s]["anchor"]) for s in packs},
        "branches": final,
        "intersection": proof,
        "answer": entity_label(seed),
    }
    context["image_relation_evidence"] = {
        side: [
            {
                "caption": row.get("caption"),
                "source_url": row.get("source_url"),
                "candidate_entities": row.get("candidate_entities"),
                "entities": row.get("entities"),
            }
            for row in [packs[side]["target"]] + packs[side]["competitors"]
        ]
        for side in packs
    }
    question = compose_public_question(seed, context, output, client)
    question.update(
        seed=seed,
        pipeline_version=VERSION,
        status="draft_for_review",
        public_anchors=context["public_anchors"],
        branch_conditions={s: final[s]["public_condition"] for s in final},
        local_intersection=proof,
        output_dir=str(output),
        visual_calls=2 + selection["redescribe_calls"] + selection["revision_calls"],
        text_calls=2,
        redescribe_calls=selection["redescribe_calls"],
        revision_calls=selection["revision_calls"],
        refined_sides=selection["refined_sides"],
        online_validation="not_run",
        human_review="pending",
    )
    atomic_json(output / "question.json", question)
    return question


def compose_public_question(seed, context, output, client):
    """Reuse fixed branch assessments; expose only minimal relations to the writer."""
    skeleton = call_json(
        client,
        prompts.SKELETON.replace("{context}", json.dumps(context, ensure_ascii=False)),
        output,
        "question_skeleton",
    )
    if (
        skeleton.get("passed") is not True
        or skeleton.get("missing_information")
        or skeleton.get("roles_preserved") is not True
        or skeleton.get("candidate_memberships_preserved") is not True
    ):
        raise ValueError("question skeleton rejected fixed roles or memberships")
    public = {"asked_entity_kind": skeleton.get("asked_entity_kind"), "branches": {}}
    if not str(public["asked_entity_kind"] or "").strip():
        raise ValueError("missing compatible output kind")
    for side in ("A", "B"):
        suffix = side.lower()
        audit = skeleton.get("private_relation_" + suffix) or {}
        if not isinstance(audit, dict) or not all(
            str(audit.get(k) or "").strip()
            for k in ("pictured_object_role", "candidate_identity_role", "evidence")
        ):
            raise ValueError("missing private relation evidence: " + side)
        branch = {
            "public_anchor": context["public_anchors"][side],
            "condition": context["branches"][side]["public_condition"],
        }
        for field in (
            "public_input_relation",
            "public_identity_relation",
            "output_type",
        ):
            value = str(skeleton.get(field + "_" + suffix) or "").strip()
            if not value:
                raise ValueError("missing public relation: " + side + ":" + field)
            branch[field] = value
        public["branches"][side] = branch
        # Attach authoritative conditions ourselves, not via model copying.
        skeleton["condition_" + suffix] = branch["condition"]
    private_names = {seed}
    for branch in context["branches"].values():
        private_names.update(branch.get("grounded_universe") or [])
        private_names.update(
            row.get("entity") for row in branch.get("rows", []) if row.get("entity")
        )
    anchors = {str(x).casefold() for x in context["public_anchors"].values()}
    hidden = [
        name for name in private_names if entity_label(name).casefold() not in anchors
    ]

    def check_public(text):
        if PUBLIC_FORBIDDEN.search(text) or any(
            mentioned(name, text) for name in hidden
        ):
            raise ValueError("public wording leaks private entity or source framing")

    check_public(json.dumps(public, ensure_ascii=False))
    skeleton["question_version"] = QUESTION_VERSION
    atomic_json(output / "question_skeleton_bound.json", skeleton)
    atomic_json(output / "public_question_context.json", public)
    question = call_json(
        client,
        prompts.NATURALIZE.replace("{context}", json.dumps(public, ensure_ascii=False)),
        output,
        "question_draft",
    )
    if (
        question.get("passed") is not True
        or not isinstance(question.get("question"), str)
        or not question["question"].strip()
    ):
        raise ValueError("natural question missing or rejected")
    if any(
        question.get(k) is not True
        for k in (
            "both_conditions_preserved",
            "roles_preserved",
            "no_extra_identifying_facts",
        )
    ):
        raise ValueError("natural question lost fixed conditions or roles")
    check_public(question["question"])
    question.pop("question_zh", None)
    # Ignore any unsolicited inferred answer; bind the authoritative private one.
    question.pop("answer_zh", None)
    question.update(answer=context["answer"], question_version=QUESTION_VERSION)
    return question


def process_seed(index, seed, args):
    output = (
        Path(args.output_dir)
        / "seeds"
        / ("%04d_" % index + seed.lstrip("/").replace("/", "_"))
    )
    output.mkdir(parents=True, exist_ok=True)
    status = output / "status.json"
    if status.exists():
        cached = json.loads(status.read_text())
        if (
            cached.get("pipeline_version") != VERSION
            or cached.get("question_version") != QUESTION_VERSION
        ):
            raise ValueError("pipeline version differs; use a new output folder")
        if cached.get("status") != "retryable_image_service":
            return cached
    resolver = PublicImageResolver()
    failures = []
    attempted_choices = 0
    print(
        json.dumps({"event": "seed_start", "seed": seed, "seed_index": index}),
        flush=True,
    )
    try:
        with IntersectionStore(args.image_sqlite, args.graph_socket) as store:
            plans = enrich_plans(seed, store)
            atomic_json(
                output / "candidate_paths.json",
                {
                    "paths": [
                        {k: v for k, v in p.items() if k != "pools"} for p in plans
                    ]
                },
            )
            viable = [
                p
                for p in plans
                if len(p["common_alternatives"]) >= 2
                and all(len(p["pools"][s]) >= 2 for s in ("A", "B"))
            ]
            if args.plan_only:
                result = {
                    "status": "planned",
                    "seed": seed,
                    "seed_index": index,
                    "viable": len(viable),
                }
            else:
                result = {
                    "status": "no_candidate" if not viable else "failed",
                    "seed": seed,
                    "seed_index": index,
                }
                result["candidate_choices"] = len(viable)
                # Every selected A/B pair consumes one attempt, including missing
                # target resources. Never silently explore beyond the seed budget.
                for attempt, plan in enumerate(viable[: args.attempts], 1):
                    attempted_choices += 1
                    print(
                        json.dumps(
                            {
                                "event": "attempt_start",
                                "seed": seed,
                                "attempt": attempt,
                                "public_entities": plan.get("public_entities"),
                            }
                        ),
                        flush=True,
                    )
                    folder = output / ("attempt_%02d" % attempt)
                    try:
                        question = build_case(seed, plan, resolver, folder, args.model)
                        result.update(status="success", question=question)
                        break
                    except ImageServiceError as exc:
                        failure = {"attempt": attempt, **exc.record}
                        atomic_json(folder / "image_service_failure.json", failure)
                        result.update(
                            status="retryable_image_service",
                            error=str(exc),
                            image_service_failure=failure,
                            failure_category="image_service",
                            retryable=True,
                        )
                        attempted_choices -= 1
                        break
                    except Exception as exc:
                        failure = {
                            "attempt": attempt,
                            "error": type(exc).__name__ + ": " + str(exc),
                            "failure_category": "construction_rejection",
                            "retryable": False,
                        }
                        failures.append(failure)
                        atomic_json(folder / "failure.json", failure)
                        print(
                            json.dumps(
                                {"event": "attempt_failed", "seed": seed, **failure}
                            ),
                            flush=True,
                        )
    except Exception as exc:
        result = {
            "status": "error",
            "seed": seed,
            "seed_index": index,
            "error": type(exc).__name__ + ": " + str(exc),
        }
    finally:
        resolver.close()
    result.update(
        failures=failures,
        attempted_choices=attempted_choices,
        max_entity_choices=args.attempts,
        pipeline_version=VERSION,
        question_version=QUESTION_VERSION,
    )
    atomic_json(status, result)
    print(
        json.dumps(
            {
                "event": "seed_done",
                "seed": seed,
                "status": result["status"],
                "failures": len(failures),
            }
        ),
        flush=True,
    )
    return result

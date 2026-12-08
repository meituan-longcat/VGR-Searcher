"""Entity eligibility and candidate-pool filtering."""

import copy



def entity_admitted(entity, meta):
    """Exclude non-article and non-entity seeds."""
    e = str(entity or "").strip().casefold()
    if not e.startswith("/") or ":" in e or e.lstrip("/").isdigit():
        return False
    if (
        "list_of" in e
        or e.startswith(
            ("/list_", "/lists_", "/index_of_", "/outline_of_", "/timeline_of_")
        )
        or "(disambiguation)" in e
    ):
        return False
    return bool(meta.get("wikidata_id")) and not any(
        q in str(meta.get("p31", "")) for q in ("Q13406463", "Q4167410")
    )


def filter_canonical_pools(plan, seed, meta):
    """Recheck eligibility after canonicalizing entity aliases."""
    plan = copy.deepcopy(plan)
    sets = {}
    for side, pool in plan["pools"].items():
        for row in pool:
            row["candidate_entities"] = [
                e
                for e in row["candidate_entities"]
                if entity_admitted(e, meta.get(e, {}))
            ]
        plan["pools"][side] = [r for r in pool if r["candidate_entities"]]
        sets[side] = {e for r in plan["pools"][side] for e in r["candidate_entities"]}
    plan["common_alternatives"] = sorted(sets["A"] & sets["B"])
    plan["raw_candidate_entities"] = {s: sorted(v | {seed}) for s, v in sets.items()}
    return plan

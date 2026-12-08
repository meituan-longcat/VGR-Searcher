"""Branch generation and acceptance verification."""

from llm_client import validation_model

import json

from pathlib import Path

import sys

import threading

import time

from types import SimpleNamespace


def read(path):
    return json.loads(Path(path).read_text())


def verify_candidate(result, root):
    """Verify the question, grounded candidate sets, and recorded judgments."""
    try:
        from minimal_quality import VERSION, validate_fidelity

        q = result["question"]
        if (
            result["status"] != "success"
            or q.get("status") != "pipeline_passed"
            or q.get("accepted") is not True
            or q.get("quality_version") != VERSION
        ):
            return None
        out = Path(q["output_dir"]).resolve()
        out.relative_to(root.resolve())
        if read(out / "question.json") != q:
            return None
        payload = read(out / "fidelity_input.json")
        if payload["final_question"] != q["question"] or payload[
            "public_skeleton"
        ] != read(out / "public_question_context.json"):
            return None
        if (
            json.loads(
                (out / "wording_fidelity_prompt.txt")
                .read_text()
                .rsplit("\nInput:\n", 1)[1]
            )
            != payload
        ):
            return None
        audit = read(out / "wording_fidelity.json")
        if (
            audit != q["wording_fidelity"]
            or not (out / "wording_fidelity_raw.txt").read_text().strip()
        ):
            return None
        validate_fidelity(audit)
        call = read(out / "wording_fidelity_call.json")
        if call.get("model") != validation_model() or call.get("image_paths") != []:
            return None
        context = payload["fixed_context"]
        if (
            context["answer"] != q["answer"]
            or context["public_anchors"] != q["public_anchors"]
        ):
            return None
        proof = read(out / "intersection.json")
        if proof != q["local_intersection"] or proof != context["intersection"]:
            return None
        sets = {
            k: set(proof[k])
            for k in ("unfiltered_A", "unfiltered_B", "filtered_A", "filtered_B")
        }
        if sets["filtered_A"] & sets["filtered_B"] != {q["seed"]}:
            return None
        if (
            min(
                len(sets["filtered_A"]),
                len(sets["filtered_B"]),
                len(sets["unfiltered_A"] & sets["filtered_B"]),
                len(sets["filtered_A"] & sets["unfiltered_B"]),
            )
            < 2
        ):
            return None
        if (
            proof["intersection"] != [q["seed"]]
            or set(proof["without_A_condition"])
            != sets["unfiltered_A"] & sets["filtered_B"]
            or set(proof["without_B_condition"])
            != sets["filtered_A"] & sets["unfiltered_B"]
        ):
            return None
        canonical = proof["canonical_entities"]
        if canonical[q["seed"]] != q["seed"]:
            return None
        for side in ("A", "B"):
            branch = read(out / side / "final_assessed.json")
            pack = read(out / side / "images.json")
            if branch.get("passed") is not True:
                return None
            if (
                branch != context["branches"][side]
                or branch["public_condition"] != q["branch_conditions"][side]
            ):
                return None
            evidence = [
                dict(
                    caption=r.get("caption"),
                    source_url=r.get("source_url"),
                    candidate_entities=r.get("candidate_entities"),
                    entities=r.get("entities"),
                )
                for r in [pack["target"]] + pack["competitors"]
            ]
            if context["image_relation_evidence"][side] != evidence:
                return None
            images = {r["slot"]: r for r in [pack["target"]] + pack["competitors"]}
            rows = branch["rows"]
            if len(rows) != len(images) or {r["id"] for r in rows} != set(images):
                return None
            universe, selected = set(), set()
            for r in rows:
                if type(r.get("identity_supported")) is not bool:
                    return None
                if not r["identity_supported"]:
                    if r["id"] == "T":
                        return None
                    continue
                entity = r["entity"]
                if (
                    entity not in images[r["id"]]["candidate_entities"]
                    or not r.get("identity_evidence")
                    or not r.get("identity_relation")
                    or r["identity_relation"] in ("unknown", "associated_topic")
                ):
                    return None
                if type(r.get("resolves_to_hidden_target")) is not bool:
                    return None
                if r["id"] == "T":
                    if (
                        entity != q["seed"]
                        or r.get("matches") is not True
                        or r["resolves_to_hidden_target"] is not True
                    ):
                        return None
                elif entity == q["seed"] or r["resolves_to_hidden_target"]:
                    continue
                if type(r.get("matches")) is not bool or not r.get("visual_evidence"):
                    return None
                universe.add(canonical[entity])
                if r["matches"]:
                    selected.add(canonical[entity])
            if (
                len(universe) < 3
                or universe != sets["unfiltered_" + side]
                or selected != sets["filtered_" + side]
            ):
                return None
            if (
                set(branch["grounded_universe"]) != universe
                or set(branch["matching_entities"]) != selected
            ):
                return None
        blind = q["full_question_blind"]
        folder = out / "full_question_blind"
        if (
            read(folder / "result.json") != blind
            or blind["status"] != "survived_full_question"
            or blind["correct"] is not False
        ):
            return None
        if read(folder / "solver_input.json") != {
            "model": validation_model(),
            "messages": [{"role": "user", "content": q["question"]}],
        }:
            return None
        raw = read(folder / "solver_response.json")["raw_response"]
        if not isinstance(raw, str) or not raw.strip():
            return None
        if read(folder / "grade_input.json")["model"] != validation_model():
            return None
        if json.loads(
            read(folder / "grade_input.json")["messages"][1]["content"]
        ) != dict(
            question=q["question"], reference_answer=q["answer"], solver_response=raw
        ):
            return None
        grade = read(folder / "grade_output.json")["parsed"]
        if (
            grade["correct"] is not False
            or not isinstance(grade.get("reason"), str)
            or not grade["reason"].strip()
            or any(
                grade[k] != blind[k] for k in ("correct", "reason", "extracted_answer")
            )
        ):
            return None
        return q
    except (OSError, KeyError, ValueError, TypeError, AttributeError, ImportError):
        return None


def run_seed(q, index, row, args, root, max_tries=3):
    """Retry only explicit image-service infrastructure failures; preserve each try."""
    history = []
    for attempt in range(max_tries):
        local = SimpleNamespace(**vars(args))
        if attempt:
            local.output_dir = str(root / ("cases_infra_retry_%d" % attempt))
        result = q.process_seed(index, row["seed"], local)
        history.append(
            dict(
                attempt=attempt,
                output_dir=local.output_dir,
                status=result.get("status"),
            )
        )
        if result.get("status") != "retryable_image_service":
            break
    result = dict(result, retry_history=history)
    if result.get("status") == "retryable_image_service":
        result.update(infrastructure_retry_exhausted=True)
    return result


def setup():
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    from graph_query_service import GraphQueryClient

    original = GraphQueryClient.request
    slots = threading.BoundedSemaphore(1)

    def bounded(self, payload):
        with slots:
            for n in range(5):
                try:
                    return original(self, payload)
                except BlockingIOError:
                    if n == 4:
                        raise
                    time.sleep(0.1 * (n + 1))

    GraphQueryClient.request = bounded
    import visual_entity_intersection as q
    import minimal_quality

    return minimal_quality.install(q)

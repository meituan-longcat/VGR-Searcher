"""Verify linear questions against their saved filtering evidence."""

from llm_client import validation_model

import json

from pathlib import Path

PATTERNS = ("VVV", "TVV", "VTV")




def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def candidate(attempt, result, root):
    """Read every gate's evidence; malformed/missing evidence is never a pass."""
    if (
        attempt.get("status") != "pipeline_passed"
        or attempt.get("accepted") is not True
    ):
        return None
    try:
        folder = Path(attempt["path"]).resolve()
        folder.relative_to(Path(root).resolve())
        q = read(folder / "question.json")
        proposal = read(folder / "proposal.json")
        audit = q["semantic_validation"]
        blind = q["full_question_blind"]
        if q["status"] != "pipeline_passed" or q["accepted"] is not True:
            return None
        if not all(
            x.get("passed") is True
            for x in (audit, audit["visual_necessity"], audit["semantic_validation"])
        ):
            return None
        if read(folder / "visual_necessity.json") != audit["visual_necessity"]:
            return None
        if read(folder / "semantic_judgment.json") != audit["semantic_validation"]:
            return None
        if blind["status"] != "survived_full_question" or blind["correct"] is not False:
            return None
        b = folder / "full_question_blind"
        if read(b / "result.json") != blind:
            return None
        solver = read(b / "solver_input.json")
        response = read(b / "solver_response.json")["raw_response"]
        if solver != dict(
            model=validation_model(), messages=[dict(role="user", content=q["question"])]
        ):
            return None
        if not isinstance(response, str) or not response.strip():
            return None
        grade_input = read(b / "grade_input.json")
        grade_output = read(b / "grade_output.json")
        grade = grade_output["parsed"]
        messages = grade_input["messages"]
        if (
            grade_input["model"] != validation_model()
            or len(messages) != 2
            or messages[0]["role"] != "system"
            or messages[1]["role"] != "user"
        ):
            return None
        if json.loads(messages[1]["content"]) != dict(
            question=q["question"],
            reference_answer=q["answer"],
            solver_response=response,
        ):
            return None
        if (
            not isinstance(grade_output["raw_response"], str)
            or not grade_output["raw_response"].strip()
        ):
            return None
        if (
            grade["correct"] is not False
            or not isinstance(grade["reason"], str)
            or not grade["reason"].strip()
            or not isinstance(grade["extracted_answer"], str)
        ):
            return None
        if any(grade[k] != blind[k] for k in ("correct", "reason", "extracted_answer")):
            return None
        pattern = result["pattern"]
        if pattern not in PATTERNS or proposal.get("pattern", pattern) != pattern:
            return None
        entities = proposal["entities"]
        if (
            not isinstance(entities, list)
            or len(entities) != 4
            or not all(isinstance(e, str) and e for e in entities)
        ):
            return None
        steps = proposal["steps"]
        if len(steps) != 3 or "".join(step["kind"] for step in steps) != pattern:
            return None
        if (
            proposal["public_anchor"] != entities[0]
            or proposal["answer_entity"] != entities[-1]
        ):
            return None
        if any(
            step["edge"]["src"] != entities[i] or step["edge"]["dst"] != entities[i + 1]
            for i, step in enumerate(steps)
        ):
            return None
        if not all(
            isinstance(q[k], str) and q[k].strip() for k in ("question", "answer")
        ):
            return None
        return dict(
            case_path=str(folder),
            domain=result["domain"],
            pattern=pattern,
            question=q["question"],
            answer=q["answer"],
            entities=entities,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None

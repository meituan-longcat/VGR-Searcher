"""Apply tool-free answering and independent answer grading to a draft."""

from llm_client import validation_client
from full_question_blind import run_full_question_blind


def make_terminal_export(case_id, public_skeleton, reference_answer):
    last = public_skeleton["steps"][-1]
    kind = last.get("kind", "V")
    fields = (
        (
            "visual_clause",
            "referent_type",
            "output_type",
            "public_input_relation",
            "public_identity_relation",
        )
        if kind == "V"
        else ("text_relation",)
    )
    if kind not in ("V", "T"):
        raise ValueError("unknown terminal kind")
    terminal = {"kind": kind}
    for key in fields:
        value = last.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError("missing terminal field: " + key)
        terminal[key] = value
    answer_type = public_skeleton.get("answer_type")
    if not isinstance(answer_type, str) or not answer_type.strip():
        raise ValueError("missing answer type")
    return dict(
        case_id=case_id,
        stage="pending_local_terminal_tools",
        assistant_turn_limit=6,
        solver_input=dict(terminal_step=terminal, requested_answer_type=answer_type),
        scoring_only=dict(reference_answer=reference_answer),
        result_policy=dict(
            correct="filtered_terminal_shortcut",
            incorrect_or_normal_budget_exhaustion="no_obvious_terminal_shortcut",
            infrastructure_failure="terminal_check_incomplete",
        ),
    )


def check_candidate(case, candidate, public_skeleton, qa, out, save):
    grader = validation_client(temperature=0, max_tokens=3000, timeout=180)
    result = run_full_question_blind(
        candidate["question"],
        candidate["answer"],
        case.client,
        grader,
        qa.parse_json_response,
        out / "full_question_blind",
    )
    if result["status"] == "survived_full_question":
        save(
            out / "terminal_filter_export.json",
            make_terminal_export(str(out), public_skeleton, candidate["answer"]),
        )
    return dict(
        candidate,
        status="audited_draft"
        if result["status"] == "survived_full_question"
        else result["status"],
        accepted=False,
        full_question_blind=result,
        terminal_tool_check="pending_local"
        if result["status"] == "survived_full_question"
        else "not_run",
    )

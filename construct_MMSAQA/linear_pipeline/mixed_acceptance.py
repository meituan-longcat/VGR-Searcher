"""Admission after independent typed audit and complete-question blind filter."""


def finalize(candidate, audit):
    if (
        audit.get("passed") is not True
        or audit.get("visual_necessity", {}).get("passed") is not True
        or audit.get("semantic_validation", {}).get("passed") is not True
    ):
        raise ValueError("independent audit must pass before admission")
    blind = candidate.get("full_question_blind", {})
    status = blind.get("status")
    if status == "survived_full_question" and blind.get("correct") is False:
        return dict(
            candidate,
            status="pipeline_passed",
            accepted=True,
            semantic_validation=audit,
            terminal_tool_check="pending_local",
            acceptance_scope="local_semantic_visual_and_tool_free_checks; not_global_uniqueness",
        )
    if status in ("filtered_full_question", "blind_check_incomplete"):
        return dict(
            candidate,
            status=status,
            accepted=False,
            terminal_tool_check="not_run",
            semantic_validation=audit,
        )
    raise ValueError("missing or inconsistent full-question blind decision")

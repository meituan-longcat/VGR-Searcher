"Text-evidence validation and typed candidate paths."

from collections.abc import Mapping


class MixedQualityRejection(ValueError):
    """A schema-valid mixed judgment rejects sample quality."""


def validate_text_semantics(judgment, skeleton, question):
    text_checks = judgment.get("text_steps")
    if not isinstance(text_checks, Mapping):
        raise ValueError("missing typed text judgments")
    failures = []
    for step in skeleton["steps"]:
        if step["kind"] != "T":
            continue
        check = text_checks.get(step["step_id"])
        if not isinstance(check, Mapping):
            raise ValueError("missing text judgment")
        for key in (
            "passed",
            "dependency_preserved",
            "relation_preserved",
            "quantifier_preserved",
        ):
            if type(check.get(key)) is not bool:
                raise ValueError("invalid text judgment boolean: " + key)
            if check[key] is not True:
                failures.append((step["step_id"], key))
        quote = check.get("question_evidence")
        if not isinstance(quote, str) or not quote.strip() or quote not in question:
            raise ValueError("text relation evidence is not an actual question quote")
    if failures:
        raise MixedQualityRejection(
            "text semantic quality rejection: {}: {}".format(*failures[0])
        )
    return dict(judgment)


def validate_mixed_semantics(judgment, skeleton, question, legacy):
    validate_text_semantics(judgment, skeleton, question)
    projection = dict(
        skeleton, steps=[s for s in skeleton["steps"] if s["kind"] == "V"]
    )
    return legacy.validate_semantic_judgment(judgment, projection, question)

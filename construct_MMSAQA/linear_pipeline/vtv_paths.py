"Evidence binding for visual-text-visual paths."

from collections.abc import Mapping


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def materialize_evidence(spans, ids):
    """Keep each contiguous run of source lines as its own literal citation."""
    if (
        not isinstance(ids, list)
        or not ids
        or len(ids) > 12
        or any(not isinstance(i, str) or not i or i not in spans for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("invalid evidence span IDs")
    result = []
    for evidence_id in ids:
        row = spans[evidence_id]
        if (
            not isinstance(row, Mapping)
            or not _nonempty(row.get("source_url"))
            or type(row.get("line")) is not int
            or row["line"] < 0
            or not _nonempty(row.get("text"))
        ):
            raise ValueError("invalid source evidence row")
        if (
            result
            and result[-1]["source_url"] == row["source_url"]
            and result[-1]["line"] + len(result[-1]["evidence_ids"]) == row["line"]
        ):
            result[-1]["evidence_ids"].append(evidence_id)
            result[-1]["quote"] += "\n" + row["text"]
            result[-1]["source_text"] = result[-1]["quote"]
        else:
            result.append(
                dict(
                    source_url=row["source_url"],
                    line=row["line"],
                    evidence_ids=[evidence_id],
                    quote=row["text"],
                    source_text=row["text"],
                )
            )
    return result

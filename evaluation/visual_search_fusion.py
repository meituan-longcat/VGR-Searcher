"""Five-query visual search with deterministic reciprocal-rank fusion."""

import json
import time
import threading
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit
from requests import RequestException
from parallel_tools import ordered_parallel_map
from search_provider import image_result, result_rows

SEARCH_COUNT = 5
MAX_RETRIES_PER_SEARCH = 5
RETRY_DELAYS_SECONDS = (1, 2, 4, 8, 16)
PER_SEARCH_LIMIT = 5
DEFAULT_RESULT_LIMIT = 10
MAX_RESULT_LIMIT = SEARCH_COUNT * PER_SEARCH_LIMIT
RRF_K = 60
STOP_CODES = {401, 403, 429}
POLICY = "visual-search-union5-parallel-rrf60-retry5-softfail-v3"


def canonical_url(value):
    if not isinstance(value, str):
        return ""
    try:
        parts = urlsplit(value.strip())
        if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
            return ""
        if parts.username is not None or parts.password is not None:
            return ""
        host = parts.hostname.lower()
        if ":" in host:
            host = f"[{host}]"
        port = parts.port
        if port is not None and (parts.scheme.lower(), port) not in (
            ("http", 80),
            ("https", 443),
        ):
            host += f":{port}"
        return urlunsplit(
            (parts.scheme.lower(), host, parts.path or "/", parts.query, "")
        )
    except ValueError:
        return ""


def match_key(item):
    return (
        canonical_url(item.get("url")),
        canonical_url(item.get("image_url"))
        or canonical_url(item.get("thumbnail_url")),
    )


def fuse_results(rounds):
    grouped = {}
    for index, items in enumerate(rounds, start=1):
        seen = set()
        for rank, item in enumerate(items[:PER_SEARCH_LIMIT], start=1):
            key = match_key(item)
            if key in seen:
                continue
            seen.add(key)
            representative_order = (
                rank,
                json.dumps(item, ensure_ascii=False, sort_keys=True),
            )
            record = grouped.setdefault(
                key,
                {
                    "key": key,
                    "ranks": [],
                    "rounds": [],
                    "item": item,
                    "representative_order": representative_order,
                },
            )
            record["ranks"].append(rank)
            record["rounds"].append(index)
            if representative_order < record["representative_order"]:
                record["item"] = item
                record["representative_order"] = representative_order
    for record in grouped.values():
        record["score"] = sum(
            (1.0 / (RRF_K + rank) for rank in sorted(record["ranks"]))
        )
    ordered = sorted(
        grouped.values(), key=lambda r: (-r["score"], min(r["ranks"]), r["key"])
    )
    provenance = [
        {
            "key": row["key"],
            "rounds": row["rounds"],
            "ranks": row["ranks"],
            "score": row["score"],
        }
        for row in ordered
    ]
    return ([row["item"] for row in ordered], provenance)


def parse_results(payload):
    try:
        rows = result_rows(payload, "visual_matches")
    except (ValueError, TypeError, AttributeError):
        return ("schema_error", None, [])
    adopted = [image_result(row) for row in rows[:PER_SEARCH_LIMIT]]
    if any(not any(match_key(item)) for item in adopted):
        return ("schema_error", None, [])
    return ("nonempty" if adopted else "empty", 0, adopted)


@dataclass
class SearchBatch:
    images: list
    audit: dict
    failed: bool


def _wait_for_retry(stop, seconds):
    return stop.wait(seconds)


def collect_searches(post_once, result_limit=DEFAULT_RESULT_LIMIT):
    """Run five searches and fuse successful responses without recording raw service payloads."""
    if (
        isinstance(result_limit, bool)
        or not isinstance(result_limit, int)
        or (not 1 <= result_limit <= MAX_RESULT_LIMIT)
    ):
        raise ValueError(
            f"VISUAL_SEARCH_MAX_RESULTS must be between 1 and {MAX_RESULT_LIMIT}"
        )
    stop = threading.Event()

    def collect_slot(index):
        slot_started = time.monotonic()
        (attempts, images) = ([], [])
        outcome = {"round": index, "status": "cancelled", "adopted_count": 0}
        for attempt in range(1, MAX_RETRIES_PER_SEARCH + 2):
            if stop.is_set():
                break
            started = time.monotonic()
            outcome = {"round": index, "attempt": attempt}
            images = []
            try:
                response = post_once()
            except RequestException as exc:
                outcome.update(status="transport_error", exception=type(exc).__name__)
            else:
                outcome["http_status"] = response.status_code
                if response.status_code != 200:
                    outcome["status"] = "http_error"
                    if response.status_code in STOP_CODES:
                        stop.set()
                else:
                    try:
                        payload = response.json()
                    except ValueError:
                        outcome["status"] = "invalid_json"
                    else:
                        (status, code, images) = parse_results(payload)
                        outcome.update(status=status, business_code=code)
                        if code in STOP_CODES:
                            stop.set()
            outcome.update(
                elapsed_seconds=round(time.monotonic() - started, 6),
                adopted_count=len(images),
            )
            attempts.append(outcome)
            if stop.is_set() or outcome["status"] in ("empty", "nonempty"):
                break
            if attempt <= MAX_RETRIES_PER_SEARCH:
                delay = RETRY_DELAYS_SECONDS[attempt - 1]
                outcome["retry_delay_seconds"] = delay
                if _wait_for_retry(stop, delay):
                    break
        return (
            images,
            dict(
                outcome,
                attempts=attempts,
                slot_elapsed_seconds=round(time.monotonic() - slot_started, 6),
            ),
        )

    collected = ordered_parallel_map(
        collect_slot, range(1, SEARCH_COUNT + 1), max_workers=SEARCH_COUNT
    )
    rounds = [images for (images, _) in collected]
    outcomes = [outcome for (_, outcome) in collected]
    (union, provenance) = fuse_results(rounds)
    valid_count = sum((row["status"] in ("empty", "nonempty") for row in outcomes))
    images = union[:result_limit]
    failed = not images and valid_count != SEARCH_COUNT
    return SearchBatch(
        images=images,
        failed=failed,
        audit={
            "policy": POLICY,
            "planned_searches": SEARCH_COUNT,
            "max_retries_per_search": MAX_RETRIES_PER_SEARCH,
            "requests": sum((len(row["attempts"]) for row in outcomes)),
            "retries": sum((max(0, len(row["attempts"]) - 1) for row in outcomes)),
            "valid_responses": valid_count,
            "nonempty_responses": sum(
                (row["status"] == "nonempty" for row in outcomes)
            ),
            "halted": stop.is_set(),
            "partial": valid_count != SEARCH_COUNT,
            "failed": failed,
            "empty_fallback": failed,
            "union_count": len(union),
            "returned_count": len(images),
            "truncated_count": max(0, len(union) - result_limit),
            "outcomes": outcomes,
            "ranking": provenance,
        },
    )

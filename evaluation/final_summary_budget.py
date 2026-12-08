"""Estimate context budgets and roll back complete tool rounds before closing."""

import base64
import copy
import hashlib
import io
import json
import math
from functools import lru_cache
from PIL import Image
from artifact_io import json_safe_unicode
from final_summary import prefill_message
from image_compat import prepare_image_messages
from net import FrameworkError

MARGIN = 10240
POLICY = "whole_tool_round_rollback_v1"
MESSAGE_OVERHEAD = 256
REQUEST_OVERHEAD = 2048


def fingerprint(messages):
    return hashlib.sha256(
        json.dumps(
            json_safe_unicode(messages),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


@lru_cache(maxsize=32)
def _image_budget(url):
    if not isinstance(url, str) or not url.startswith("data:image/"):
        raise FrameworkError(
            "Final-summary budget requires embedded images; remote image size is unknown"
        )
    try:
        (header, data) = url.split(",", 1)
        if not header.endswith(";base64"):
            raise ValueError("not base64")
        with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as im:
            (w, h) = im.size
        return math.ceil(w / 14) * math.ceil(h / 14) + 1024
    except Exception as exc:
        raise FrameworkError("Cannot budget final-summary image dimensions") from exc


def estimate_messages(messages):
    (prepared, _) = prepare_image_messages(json_safe_unicode(messages))
    total = 0
    for message in prepared:
        item = dict(message)
        content = item.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    image = part.get("image_url")
                    url = image.get("url") if isinstance(image, dict) else image
                    total += _image_budget(url)
                    parts.append({"type": "text", "text": "[image]"})
                else:
                    parts.append(part)
            item["content"] = parts
        total += len(json.dumps(item, ensure_ascii=False).encode()) + MESSAGE_OVERHEAD
    return total


def estimate_input(messages, tools, anchors):
    """Use a provider-reported prefix count when its message fingerprint still matches."""
    for anchor in sorted(anchors, key=lambda a: a["length"], reverse=True):
        n = anchor["length"]
        if (
            anchor["prompt_tokens"] is not None
            and n <= len(messages)
            and (fingerprint(messages[:n]) == anchor["sha256"])
        ):
            return (
                anchor["prompt_tokens"] + estimate_messages(messages[n:]),
                "usage_prefix+utf8_image_estimate",
            )
    return (
        REQUEST_OVERHEAD
        + len(json.dumps(tools, ensure_ascii=False).encode())
        + estimate_messages(messages),
        "full_utf8_image_estimate",
    )


def remember_input(messages, usage, state, anchors):
    count = (usage or {}).get("prompt_tokens")
    if type(count) is not int or count <= 0:
        count = None
    sha = fingerprint(messages)
    anchors[:] = [a for a in anchors if a["sha256"] != sha]
    anchors.append(
        {
            "length": len(messages),
            "sha256": sha,
            "prompt_tokens": count,
            "responses_state": copy.deepcopy(state),
        }
    )


def remember_output(messages, tools, usage, state, anchors):
    usage = usage or {}
    (p, c) = (usage.get("prompt_tokens"), usage.get("completion_tokens"))
    if type(p) is int and p > 0 and (type(c) is int) and (c >= 0):
        (visible, _) = estimate_input(messages, tools, anchors)
        remember_input(
            messages,
            {"prompt_tokens": max(visible, p + c + MESSAGE_OVERHEAD)},
            state,
            anchors,
        )


def complete_rounds(messages):
    """Treat a parallel call batch and all its results as one indivisible round."""
    rounds = []
    i = 0
    while i < len(messages):
        message = messages[i]
        if message.get("role") == "tool":
            raise FrameworkError("Final-summary history contains an orphan tool result")
        calls = (
            message.get("tool_calls") if message.get("role") == "assistant" else None
        )
        if not calls:
            i += 1
            continue
        ids = [c.get("id") for c in calls]
        if not all(ids) or len(set(ids)) != len(ids):
            raise FrameworkError("Final-summary history has invalid tool call IDs")
        end = i + 1
        found = []
        while end < len(messages) and messages[end].get("role") == "tool":
            found.append(messages[end].get("tool_call_id"))
            end += 1
        if len(found) != len(ids) or set(found) != set(ids):
            raise FrameworkError(
                "Final-summary history has an incomplete tool result batch"
            )
        rounds.append((i, end))
        i = end
    return rounds


def closing_messages(messages, mode, prompt):
    result = copy.deepcopy(messages)
    if mode == "prefill":
        return [*result, prefill_message()]
    if result and result[-1].get("role") == "tool":
        content = result[-1]["content"]
        if isinstance(content, list):
            content.append({"type": "text", "text": "\n\n" + prompt})
        else:
            result[-1]["content"] = str(content) + "\n\n" + prompt
    else:
        result.append({"role": "user", "content": prompt})
    return result


def plan_closing(messages, tools, anchors, *, limit, mode, prompt, responses=False):
    """Reserve output space by removing complete rounds without modifying the input history."""
    budget = limit - MARGIN
    rounds = complete_rounds(messages)
    candidate = closing_messages(messages, mode, prompt)
    (before, source) = estimate_input(candidate, tools, anchors)
    if before <= budget:
        return None
    retained = list(messages)
    removed = []
    restored_state = None
    while True:
        candidate = closing_messages(retained, mode, prompt)
        (count, source) = estimate_input(candidate, tools, anchors)
        if count <= budget:
            break
        if not rounds:
            raise FrameworkError(
                "Initial question/tools plus final summary cannot fit the 10240-token reserve"
            )
        (start, end) = rounds.pop()
        if responses:
            sha = fingerprint(retained[:start])
            matching = [
                a for a in anchors if a["length"] == start and a["sha256"] == sha
            ]
            if not matching:
                raise FrameworkError(
                    "Responses rollback requires the saved pre-round state; cannot reuse a newer response ID"
                )
            restored_state = copy.deepcopy(matching[-1]["responses_state"])
        removed.append({"start": start, "messages": copy.deepcopy(retained[start:end])})
        del retained[start:end]
    outgoing = retained if mode == "prefill" else candidate
    return (
        outgoing,
        restored_state,
        {
            "policy": POLICY,
            "mode": mode,
            "reserve_tokens": MARGIN,
            "input_budget": budget,
            "before_budget_tokens": before,
            "closing_budget_tokens": count,
            "count_source": source,
            "removed_rounds": removed,
            "removed_round_count": len(removed),
        },
    )

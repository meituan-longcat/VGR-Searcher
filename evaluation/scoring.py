"""Single-judge Vision-DeepResearch scoring against the full submitted answer."""

import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from artifact_io import atomic_json
from error_diagnostics import exception_diagnostics
from llm import auxiliary_chat
from prompts import VDR_PROMPT, VDR_SYSTEM_PROMPT
from runner import completed_trajectory, final_answer, parse_row, selected_rows

PROMPT_ID = "vision-deepresearch-official-answer-v1"
VERDICT = re.compile(r"^\s*correct:\s*\[?(yes|no)\]?\s*$", re.I | re.M)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def judge_messages(question, reference, response):
    return [
        {"role": "system", "content": VDR_SYSTEM_PROMPT},
        {"role": "user", "content": VDR_PROMPT.format(
            question=question, reference_answer=reference, assistant_answer=response)},
    ]


def score_item(idx, row, key, directory, cfg):
    task = f"{key}_{idx}"
    identity = {"idx": idx, "original_id": row.get("original_id", row.get("id", idx))}
    problem, _, reference = parse_row(row)
    if not reference.strip() or row.get("has_ground_truth") is False:
        return {**identity, "status": "no_reference"}
    trajectory = completed_trajectory(directory, task)
    if trajectory is None:
        attempts = sorted((directory / "attempts" / task).glob("*.json"))
        status = "missing"
        if (directory / "terminal_failures" / (task + ".json")).exists():
            status = "context_overflow"
        elif attempts:
            latest = json.loads(attempts[-1].read_text())
            status = "context_overflow" if latest["status"] == "context_overflow" else "generation_incomplete"
        return {**identity, "status": status}

    response = final_answer(json.loads(trajectory.read_text()))
    messages = judge_messages(problem, reference, response)
    binding = {
        "provider": "vllm", "model": cfg.aux_model_name, "prompt": PROMPT_ID,
        "endpoint_sha256": digest(cfg.aux_api_base.rstrip("/")),
        "response_sha256": digest(response),
        "prompt_sha256": digest(json.dumps(messages, ensure_ascii=False, separators=(",", ":"))),
    }
    grade_path = directory / "grades" / (task + ".json")
    grade_path.parent.mkdir(exist_ok=True)
    failures = []
    if grade_path.exists():
        record = json.loads(grade_path.read_text())
        if all(record.get(k) == v for k, v in binding.items()):
            if type(record.get("correct")) is bool:
                return {**identity, "status": "correct" if record["correct"] else "incorrect"}
            failures = record.get("failed_requests", [])
    record = {**identity, **binding, "trajectory": trajectory.name, "failed_requests": failures}
    for attempt in range(4):
        try:
            raw = auxiliary_chat(messages, cfg, max_tokens=32768, temperature=0.0, timeout=300)
            match = VERDICT.search(raw)
            if match:
                correct = match[1].lower() == "yes"
                atomic_json(grade_path, {**record, "correct": correct, "grading_response": raw})
                return {**identity, "status": "correct" if correct else "incorrect"}
            failures.append({"reason": "invalid_verdict", "grading_response": raw})
        except Exception as exc:
            failures.append(exception_diagnostics(exc))
        atomic_json(grade_path, record)
        if attempt < 3:
            time.sleep(2 ** attempt)
    return {**identity, "status": "judge_failure"}


def metrics(items):
    counts = Counter(item["status"] for item in items)
    graded = counts["correct"] + counts["incorrect"]
    eligible = len(items) - counts["no_reference"]
    return {
        "selected": len(items), "eligible": eligible, "graded": graded,
        "correct": counts["correct"], "incorrect": counts["incorrect"],
        "accuracy_graded": counts["correct"] / graded if graded else None,
        "accuracy": counts["correct"] / eligible if eligible and graded == eligible else None,
        "coverage": graded / eligible if eligible else None,
        "counts": dict(counts),
    }


def score(dataset, key, cfg, *, log_dir, num_examples=None, jobs=16):
    directory = Path(log_dir)
    rows = selected_rows(dataset, num_examples, log_dir, key)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        items = list(pool.map(lambda pair: score_item(pair[0], pair[1], key, directory, cfg), enumerate(rows)))
    groups = defaultdict(list)
    for row, item in zip(rows, items):
        benchmark = row.get("benchmark") or row.get("dataset") or key
        level = row.get("level", row.get("difficulty"))
        name = f"{benchmark}/{level}" if level is not None else str(benchmark)
        groups[name].append(item)
    report = {"prompt": PROMPT_ID, "judge_model": cfg.aux_model_name,
              **metrics(items), "groups": {group: metrics(values) for group, values in groups.items()},
              "items": items}
    path = directory / "scores" / (key + ".json")
    path.parent.mkdir(exist_ok=True)
    atomic_json(path, report)
    return report

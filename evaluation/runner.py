"""Batch trajectory generation, checkpoint recovery, and completion tracking."""

import ast
import csv
import hashlib
import json
import logging
import random
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from artifact_io import atomic_json
from error_diagnostics import exception_diagnostics
from net import FrameworkError, setup_logging

logger = logging.getLogger("search_agent.runner")


def load_csv(path, num_examples=None):
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            examples = json.load(f)
        if not isinstance(examples, list) or not all(
            (isinstance(x, dict) for x in examples)
        ):
            raise ValueError("JSON dataset must be an array of objects")
    elif path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            examples = [json.loads(line) for line in f if line.strip()]
    else:
        with open(path, encoding="utf-8-sig", newline="") as stream:
            examples = list(csv.DictReader(stream))
    if num_examples:
        random.Random(0).shuffle(examples)
        examples = examples[:num_examples]
    return examples


def parse_row(row):
    problem = next(
        (
            value
            for key in ("question", "query")
            if isinstance(value := row.get(key), str) and value.strip()
        ),
        None,
    )
    if problem is None:
        raise ValueError("Each input row requires a nonempty question or query")
    images = row.get("images") or row.get("image") or []
    if isinstance(images, str):
        images = ast.literal_eval(images) if images.lstrip().startswith(("[", "{")) else [images]
    if not isinstance(images, list):
        images = [images] if images else []
    answer = row.get("answer", "")
    if answer is None:
        answer = ""
    aliases = row.get("answer_aliases") or row.get("answers")
    if isinstance(aliases, str) and aliases.lstrip().startswith("["):
        aliases = ast.literal_eval(aliases)
    if isinstance(aliases, list):
        if isinstance(answer, str) and answer.startswith("["):
            try:
                if json.loads(answer) == aliases:
                    answer = ""
            except ValueError:
                pass
        accepted = []
        for candidate in [answer, *aliases]:
            if candidate is None:
                continue
            candidate = str(candidate).strip()
            if candidate and candidate not in accepted:
                accepted.append(candidate)
        if accepted:
            answer = (
                "Any one of the following semantically equivalent answers is correct: "
                + json.dumps(accepted, ensure_ascii=False)
            )
    return (problem, images, str(answer))


def bind_manifest(path, manifest, description):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError(f"{description} differs from the saved run. Use a new key or directory.")
    else:
        atomic_json(path, manifest)


def generation_settings(cfg):
    fields = (
        "provider", "model_name", "temperature", "top_p", "top_k", "min_p",
        "presence_penalty", "repetition_penalty", "enable_thinking", "max_token_length",
        "max_assistant_turns", "empty_output_retry", "tool_name_list", "keep_roadmap",
        "final_summary_context_length", "final_summary_mode", "aux_model_name",
        "visual_search_max_results", "browse_max_tries",
    )
    result = {name: getattr(cfg, name) for name in fields}
    for name in ("api_base", "aux_api_base"):
        result[name + "_sha256"] = hashlib.sha256(getattr(cfg, name).encode()).hexdigest()
    return result


def selected_rows(dataset, num_examples, log_dir, key):
    """Bind the output indices to the exact ordered source rows across restarts."""
    rows = load_csv(str(dataset), num_examples)
    if not rows:
        raise ValueError("Dataset is empty")
    for row in rows:
        parse_row(row)
    encoded = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    manifest = {"row_count": len(rows), "ordered_rows_sha256": hashlib.sha256(encoded.encode()).hexdigest()}
    path = Path(log_dir, "inputs", key + ".json")
    bind_manifest(path, manifest, "The ordered input")
    return rows


def final_answer(messages):
    if not isinstance(messages, list) or not messages or not isinstance(messages[-1], dict):
        return None
    last = messages[-1]
    content = last.get("content")
    if last.get("role") == "assistant" and not last.get("tool_calls") and isinstance(content, str) and content.strip():
        return content
    return None


def completed_trajectory(directory, task):
    for path in sorted(directory.glob(task + "_*.json")):
        if path.name.endswith(".turns.json"):
            continue
        with path.open(encoding="utf-8") as stream:
            if final_answer(json.load(stream)) is not None:
                return path
    return None


def attempt_worker(spec):
    from agent import Agent
    from config import Config
    from context_overflow import ContextOverflowError
    from summary_tokenizer import SummaryTokenizer

    cfg = Config(**spec["config"])
    prefix = spec["prefix"]
    try:
        agent = Agent(cfg, save_log_path=prefix + ".log",
                      summary_tokenizer=SummaryTokenizer(cfg.context_tokenizer_path))
        messages = agent.search(spec["problem"], spec["images"] or None)
        if final_answer(messages) is None:
            raise FrameworkError("Empty or invalid final answer")
        atomic_json(prefix + ".turns.json", agent.turn_records)
        atomic_json(prefix + ".json", messages)
        return {"status": "ok"}
    except ContextOverflowError as exc:
        return {"status": "context_overflow", "evidence": exc.evidence}
    except Exception as exc:
        return {"status": "error", "evidence": exception_diagnostics(exc)}


def process_example(idx, row, key, cfg, directory, resume_latest_cache, lock_fd):
    task = f"{key}_{idx}"
    trajectory = completed_trajectory(directory, task)
    if trajectory:
        return "ok", str(trajectory)
    terminal = directory / "terminal_failures" / (task + ".json")
    history = directory / "attempts" / task
    history.mkdir(parents=True, exist_ok=True)
    if terminal.exists():
        return "context_overflow", task
    previous = sorted(history.glob("*.json"))
    if previous:
        last = json.loads(previous[-1].read_text())
        if last["status"] == "context_overflow":
            return "context_overflow", task
    problem, images, _ = parse_row(row)
    for attempt in range(len(previous) + 1, cfg.max_attempts + 1):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S%f")
        prefix = directory / f"{task}_{stamp}"
        cache = max(directory.glob(task + "_*.cache"), default=None)
        if resume_latest_cache and cfg.continue_from_checkpoint and cache is not None:
            shutil.copyfile(cache, str(prefix) + ".cache")
        path = history / f"{attempt:06d}.json"
        record = {"attempt": attempt, "trajectory_prefix": prefix.name, "status": "running"}
        atomic_json(path, record)
        spec = {"config": asdict(cfg), "prefix": str(prefix), "problem": problem, "images": images,
                "record_path": str(path), "record": record}
        try:
            # A separate worker can be terminated and reaped before the next attempt.
            with open(str(prefix) + ".log", "a", encoding="utf-8") as log:
                result = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve())],
                    input=json.dumps(spec), text=True, stdout=log, stderr=log,
                    timeout=cfg.example_timeout_sec if cfg.example_timeout_sec > 0 else None,
                    pass_fds=() if lock_fd is None else (lock_fd,),
                )
            record = json.loads(path.read_text())
            if result.returncode or record["status"] == "running":
                record.update(status="error", exit_code=result.returncode)
        except subprocess.TimeoutExpired:
            record.update(status="timeout")
        except OSError as exc:
            record.update(status="error", evidence=exception_diagnostics(exc))
        atomic_json(path, record)
        if record["status"] == "ok":
            return "ok", str(prefix)
        if record["status"] == "context_overflow":
            terminal.parent.mkdir(exist_ok=True)
            atomic_json(terminal, {**record, "task": task, "cause": "model_context_overflow"})
            return "context_overflow", task
        logger.warning("%s attempt %d/%d: %s", task, attempt, cfg.max_attempts, record["status"])
        if attempt < cfg.max_attempts:
            time.sleep(cfg.retry_delay_sec)
    return "attempts_exhausted", task


def run(csv_path, key, cfg, *, num_examples=None, jobs=8, log_dir, resume_latest_cache=True, lock_fd=None):
    directory = Path(log_dir)
    setup_logging(log_dir)
    rows = selected_rows(csv_path, num_examples, log_dir, key)
    bind_manifest(directory / "settings" / (key + ".json"), generation_settings(cfg), "Generation settings")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = pool.map(lambda item: process_example(
            item[0], item[1], key, cfg, directory, resume_latest_cache, lock_fd), enumerate(rows))
        buckets = {}
        for status, payload in results:
            buckets.setdefault(status, []).append(payload)
    return buckets


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    spec = json.load(sys.stdin)
    atomic_json(spec["record_path"], {**spec["record"], **attempt_worker(spec)})

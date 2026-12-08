#!/usr/bin/env python3
"""Public-dump preparation, graph service and question construction entry point."""

import argparse
from collections import deque
import hashlib
import json
import os
import random
import unicodedata
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent


def configure(work):
    work = Path(work).resolve()
    os.environ["MMSA_CONSTRUCT_ROOT"] = str(ROOT)
    os.environ["MMSA_TEXT_GRAPH"] = str(work / "pages.sqlite")
    os.environ["MMSA_IMAGE_SQLITE"] = str(work / "image_graph/image_graph.sqlite")
    os.environ["MMSA_PAGES_DB"] = str(work / "pages.sqlite")
    os.environ.setdefault("MMSA_IMAGE_CACHE", str(work / "image_cache"))
    # Short, stable socket paths also work on systems with a 104-byte Unix socket limit.
    key = hashlib.sha256(str(work).encode()).hexdigest()[:16]
    os.environ.setdefault("MMSA_GRAPH_SOCKET", "/tmp/mmqa-graph-" + key + ".sock")
    for folder in (
        "step2_image_graph_index",
        "step3_local_multimodal_graph_sample",
        "step4_local_multimodal_qa_construct",
    ):
        sys.path.insert(0, str(ROOT / "build_sa_mmqa" / folder))
    return work


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def select_seeds(rows, shuffle_seed):
    """Deduplicate answer identities and interleave shuffled domain groups."""
    groups, seen = {}, set()
    for row in sorted(rows, key=lambda r: (r["domain"], r["seed"])):
        identity = row.get("wikidata_id") or row["seed"]
        if identity in seen:
            continue
        seen.add(identity)
        groups.setdefault(row["domain"], []).append(row)
    for domain, group in groups.items():
        random.Random(str(shuffle_seed) + "|" + domain).shuffle(group)
    active = deque(iter(groups[d]) for d in sorted(groups))
    ordered = []
    while active:
        group = active.popleft()
        row = next(group, None)
        if row is not None:
            ordered.append(row)
            active.append(group)
    return ordered


def pattern_order(patterns, index):
    offset = index % len(patterns)
    return patterns[offset:] + patterns[:offset]


def generate(args, work):
    if not os.environ.get("OPENAI_BASE_URL") or not os.environ.get(
        "MMSA_TEACHER_MODEL"
    ):
        raise ValueError("Set OPENAI_BASE_URL and MMSA_TEACHER_MODEL before generation")
    from graph_query_service import GraphQueryClient

    health = GraphQueryClient(os.environ["MMSA_GRAPH_SOCKET"]).health()
    if (Path(health["text_graph"]) != work / "pages.sqlite" or
            Path(health["image_sqlite"]) != work / "image_graph/image_graph.sqlite"):
        raise ValueError("The graph service must use the same --work directory")
    if not (work / "pages.sqlite").is_file():
        raise ValueError("Run prepare first")
    if args.target < 1 or args.attempts < 1:
        raise ValueError("target and attempts must be positive")
    if args.mode == "linear" and (
        not args.patterns or len(set(args.patterns)) != len(args.patterns)
    ):
        raise ValueError("patterns must be nonempty and distinct")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Generation requires a new or empty output directory")
    source = Path(args.seeds) if args.seeds else work / "seeds.jsonl"
    rows = []
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("seed"), str)
                or not row["seed"].startswith("/")
            ):
                raise ValueError(
                    "Each seed must be a JSON object with a /Wikipedia_title seed"
                )
            rows.append(
                dict(
                    seed=row["seed"],
                    domain=str(row.get("domain") or "general"),
                    wikidata_id=row.get("wikidata_id"),
                )
            )
    source_count = len(rows)
    rows = select_seeds(rows, args.shuffle_seed)
    sys.path.insert(0, str(ROOT / (args.mode + "_pipeline")))
    if args.mode == "linear":
        from linear_runtime import run_case
        from acceptance import candidate
    else:
        from branch_runtime import setup, run_seed, verify_candidate

        q = setup()
    dump(
        output / "manifest.json",
        dict(
            mode=args.mode,
            target=args.target,
            attempts=args.attempts,
            patterns=args.patterns if args.mode == "linear" else None,
            seed_count=len(rows),
            source_seed_count=source_count,
            shuffle_seed=args.shuffle_seed,
            seeds_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            model=os.environ["MMSA_TEACHER_MODEL"],
            validation_model=os.getenv("MMSA_VALIDATION_MODEL") or os.environ["MMSA_TEACHER_MODEL"],
        ),
    )
    (output / "cases").mkdir()
    accepted, qualified, processed = 0, 0, 0
    seen, seen_paths = set(), set()
    with (
        (output / "questions.jsonl").open("w", encoding="utf-8") as questions,
        (output / "filtering.jsonl").open("w", encoding="utf-8") as filtering,
    ):
        for index, row in enumerate(rows):
            for pattern in (
                pattern_order(args.patterns, index)
                if args.mode == "linear"
                else ["branch"]
            ):
                case_id = "%06d_%s" % (index, pattern)
                case_row = dict(row, case_id=case_id)
                try:
                    if args.mode == "linear":
                        result = run_case(
                            case_row, pattern, output / "cases", args.attempts
                        )
                        candidates = [
                            c
                            for a in result.get("attempts", [])
                            if (c := candidate(a, result, output)) is not None
                        ]
                    else:
                        options = SimpleNamespace(
                            output_dir=str(output / "cases"),
                            image_sqlite=os.environ["MMSA_IMAGE_SQLITE"],
                            graph_socket=os.environ["MMSA_GRAPH_SOCKET"],
                            plan_only=False,
                            attempts=args.attempts,
                            model=os.environ["MMSA_TEACHER_MODEL"],
                        )
                        result = run_seed(q, index, row, options, output)
                        checked = verify_candidate(result, output)
                        if checked and checked["seed"] != row["seed"]:
                            checked = None
                        candidates = (
                            [
                                dict(
                                    question=checked["question"],
                                    answer=checked["answer"],
                                    case_path=checked["output_dir"],
                                    domain=row["domain"],
                                    pattern="branch",
                                )
                            ]
                            if checked
                            else []
                        )
                    dump(output / "results" / (case_id + ".json"), result)
                    status = "rejected"
                    if not candidates and result.get("status") in (
                        "success",
                        "pipeline_passed",
                    ):
                        status = "invalid_gate_evidence"
                    if result.get("status") == "error":
                        status = "error"
                    for value in candidates:
                        key = " ".join(
                            unicodedata.normalize("NFKC", value["question"])
                            .casefold()
                            .split()
                        )
                        if args.mode == "linear":
                            path_key = (value["pattern"], tuple(value["entities"]))
                        else:
                            plan = json.loads(
                                (
                                    Path(value["case_path"]) / "selected_path.json"
                                ).read_text()
                            )
                            path_key = (row["seed"], *sorted(plan["public_entities"]))
                        if key in seen or path_key in seen_paths:
                            status = "duplicate"
                            continue
                        seen.add(key)
                        seen_paths.add(path_key)
                        qualified += 1
                        if accepted >= args.target:
                            status = "accepted_not_exported"
                            break
                        value.update(id=case_id, seed=row["seed"], images=[])
                        value["case_path"] = str(
                            Path(value["case_path"]).relative_to(output)
                        )
                        questions.write(json.dumps(value, ensure_ascii=False) + "\n")
                        questions.flush()
                        accepted += 1
                        status = "accepted"
                        break
                    record = dict(
                        id=case_id,
                        seed=row["seed"],
                        pattern=pattern,
                        status=status,
                        pipeline_status=result.get("status"),
                        evidence="results/" + case_id + ".json",
                    )
                except Exception as error:
                    record = dict(
                        id=case_id,
                        seed=row["seed"],
                        pattern=pattern,
                        status="error",
                        error=f"{type(error).__name__}: {error}",
                    )
                filtering.write(json.dumps(record, ensure_ascii=False) + "\n")
                filtering.flush()
                processed += 1
                dump(
                    output / "summary.json",
                    dict(
                        accepted=accepted,
                        qualified=qualified,
                        processed=processed,
                        target=args.target,
                        status="running",
                    ),
                )
            if accepted >= args.target:
                dump(
                    output / "summary.json",
                    dict(
                        accepted=accepted,
                        qualified=qualified,
                        processed=processed,
                        target=args.target,
                        status="complete",
                    ),
                )
                return 0
    dump(
        output / "summary.json",
        dict(
            accepted=accepted,
            qualified=qualified,
            processed=processed,
            target=args.target,
            status="seeds_exhausted",
        ),
    )
    return 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser(
        "prepare", help="Parse Wikidata JSON and Wikipedia pages-articles XML dumps"
    )
    prep.add_argument("--wikipedia", required=True)
    prep.add_argument("--wikidata", required=True)
    prep.add_argument("--text-records", nargs="+", help="Optional normalized JSONL text-link shards")
    prep.add_argument("--image-records", nargs="+", help="Optional normalized JSONL image-link shards")
    prep.add_argument("--work", required=True)
    serve = sub.add_parser(
        "serve", help="Run the local graph service until interrupted"
    )
    serve.add_argument("--work", required=True)
    for name in ("linear", "branch"):
        p = sub.add_parser(
            name, help="Generate questions and export filtering evidence"
        )
        p.add_argument("--work", required=True)
        p.add_argument(
            "--seeds", help="Optional JSONL subset; defaults to prepared seeds"
        )
        p.add_argument("--output", required=True)
        p.add_argument("--target", type=int, default=10)
        p.add_argument("--attempts", type=int, default=3 if name == "linear" else 6)
        p.add_argument("--shuffle-seed", type=int, default=0)
        if name == "linear":
            p.add_argument(
                "--patterns",
                nargs="+",
                choices=["VVV", "TVV", "VTV"],
                default=["VVV", "TVV", "VTV"],
            )
    args = parser.parse_args(argv)
    work = configure(args.work)
    if args.mode == "prepare":
        from prepare_dumps import prepare

        prepare(args.wikipedia, args.wikidata, work, args.text_records, args.image_records)
        return 0
    if args.mode == "serve":
        import graph_query_service

        sys.argv = [
            "graph_query_service",
            "--socket",
            os.environ["MMSA_GRAPH_SOCKET"],
            "--pid-file",
            str(work / "graph.pid"),
            "--ready-file",
            str(work / "graph.ready.json"),
        ]
        return graph_query_service.main()
    return generate(args, work)


if __name__ == "__main__":
    raise SystemExit(main())

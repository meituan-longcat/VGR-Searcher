"""Construct and filter one typed path candidate."""

from llm_client import validation_client


import hashlib

import json

from pathlib import Path

import traceback


import incremental_median_paths as sampling

import typed_hops_pipeline as pipeline

from candidate_blind_stage import check_candidate

from typed_semantic_gate import audit_candidate, QualityRejection

from mixed_acceptance import finalize

import median_entity_sampling as median

from case_context import Case, save, qa, admitted, stable_entity


class LoggedClient:
    def __init__(self, client, out, prefix="model"):
        self.prefix = prefix
        self.client, self.out, self.calls = client, out, 0

    def __getattr__(self, name):
        return getattr(self.client, name)

    def _post_chat(self, messages, *args, **kwargs):
        self.calls += 1

        # Save prompts but replace image bytes with hashes; image files stay in assets.
        def compact(value):
            if isinstance(value, str) and value.startswith("data:image/"):
                return dict(
                    image_data_sha256=hashlib.sha256(value.encode()).hexdigest(),
                    length=len(value),
                )
            if isinstance(value, list):
                return [compact(x) for x in value]
            if isinstance(value, dict):
                return {k: compact(v) for k, v in value.items()}
            return value

        save(self.out / (f"{self.prefix}_{self.calls:02d}_input.json"), compact(messages))
        response = self.client._post_chat(messages, *args, **kwargs)
        save(
            self.out / (f"{self.prefix}_{self.calls:02d}_output.json"), dict(response=response)
        )
        return response


def run_case(row, pattern, root, path_limit):
    out = root / row.get("case_id", row["domain"] + "_" + pattern)
    out.mkdir()
    save(out / "seed.json", row)
    case = Case(row, out)
    events = []
    attempts = []
    counter = 0
    config = qa.SkeletonConfig(
        metadata_distractors=True, contact_sheet_limit=6, candidate_scan_limit=150
    )
    resolver = qa.PublicImageResolver()
    stats = {}
    neighbor_cache = {}
    meta_cache = {}
    model_calls = 0

    def metadata(names):
        missing = sorted(set(names) - set(meta_cache))
        for offset in range(0, len(missing), 5000):
            meta_cache.update(case.g.entity_meta_batch(missing[offset : offset + 5000]))
        return {n: meta_cache[n] for n in names}

    def neighbors(entity, kind):
        key = (entity, kind)
        if key not in neighbor_cache:
            if kind == "V":
                rows = case.g.request(
                    dict(
                        op="image_neighbors",
                        entity=entity,
                        config={"max_scan_rows": config.max_scan_rows},
                    )
                )
                with qa.VisualGraphStore(case.g.health()["image_sqlite"]) as store:
                    for r in rows:
                        if r["dst"] not in stats:
                            stats[r["dst"]] = store.entity_stats(r["dst"])
                rows = [
                    r
                    for r in rows
                    if qa.eligible_entity(r["dst"])
                    and int(stats[r["dst"]].get("image_count") or 0) >= 1
                ]
            else:
                links = case.g.request(
                    dict(op="text_neighbors", entity=entity, limit=1000000)
                )
                if max(len(links["incoming"]), len(links["outgoing"])) >= 1000000:
                    raise ValueError("text neighbors capped")
                ids = sorted(set(links["incoming"] + links["outgoing"]))
                meta = metadata(ids)
                rows = [
                    dict(dst=e, direction="forward", recall_only=True)
                    for e in ids
                    if admitted(e) and stable_entity(meta.get(e, {}))
                ]
            neighbor_cache[key] = rows
        return neighbor_cache[key]

    def event(value):
        events.append(value)
        save(out / "sampling_events.json", events)
        save(out / "stage.json", dict(stage="sampling", latest=value))

    def visual_check(edge, step_index, accepted_assets):
        nonlocal counter
        counter += 1
        asset_out = out / "asset_trials" / ("%03d" % counter)
        save(
            out / "stage.json",
            dict(
                stage="visual_precheck", edge=edge, step_index=step_index, trial=counter
            ),
        )
        existing = (
            list(accepted_assets.values())
            if isinstance(accepted_assets, dict)
            else list(accepted_assets)
        )
        try:
            with qa.VisualGraphStore(case.g.health()["image_sqlite"]) as store:
                result = qa.realize_path_edge(
                    edge,
                    store,
                    resolver,
                    asset_out,
                    step_index,
                    config,
                    entity_meta=metadata([edge["src"], edge["dst"]]),
                    forbidden_images=[r["target_image"] for r in existing],
                )
            save(asset_out / "assets.json", result)
            return result
        except ValueError as error:
            if str(error) in (
                "no resolvable support image",
                "fewer than one distractor: 0",
            ):
                raise sampling.IneligibleVisual(str(error)) from error
            raise

    try:
        paths = sampling.sample_paths(
            row["seed"],
            pattern,
            neighbors,
            metadata,
            case.g.entity_heat,
            median.choose_edge,
            qa.identity.key,
            visual_check,
            path_limit=path_limit,
            max_resamples=5,
            rng=median.rng_for(row["seed"] + "|" + pattern + "|incremental_v1"),
            on_event=event,
        )
        for index, item in enumerate(paths):
            folder = out / ("path_%02d" % index)
            folder.mkdir()
            proposal = item["proposal"]
            save(folder / "sampled_path.json", item)
            save(out / "stage.json", dict(stage="path_complete", path=index))
            path_case = Case(row, folder)
            path_case.client = LoggedClient(path_case.client, folder)
            teacher = path_case.client
            path_case.vision_client = LoggedClient(validation_client(max_tokens=9000, timeout=180), folder, "validation")
            try:
                # Only after all three steps exist do we fetch T evidence and invoke LLMs.
                for step in proposal["steps"]:
                    if step["kind"] == "T":
                        edge = step["edge"]
                        sources = {}
                        for entity in (edge["src"], edge["dst"]):
                            page = path_case.page(entity)
                            sources[page["requested_url"]] = page["raw_parsed_text"][
                                :50000
                            ]
                        edge["source_texts"] = sources
                save(folder / "proposal.json", proposal)
                records = pipeline.prepare_hops(
                    path_case,
                    proposal,
                    qa,
                    folder,
                    resolver,
                    prepared_assets=item["prepared_assets"],
                )
                save(folder / "typed_hops.json", records)
                private, public = pipeline.build_skeleton(
                    path_case, proposal, records, qa
                )
                save(folder / "reasoning_skeleton.json", private)
                save(folder / "public_skeleton.json", public)
                question = pipeline.compose(path_case, proposal, public, qa)
                save(folder / "draft_question.json", question)
                path_case.client = path_case.vision_client
                audit = audit_candidate(
                    path_case,
                    proposal,
                    records,
                    private,
                    public,
                    question,
                    qa,
                    folder,
                    save,
                )
                question = check_candidate(
                    path_case, question, public, qa, folder, save
                )
                question = finalize(question, audit)
                save(folder / "question.json", question)
                attempt = dict(
                    path=str(folder),
                    status=question["status"],
                    full_question_blind=question["full_question_blind"],
                    accepted=question["accepted"],
                )
            except QualityRejection as error:
                attempt = dict(
                    path=str(folder),
                    status="quality_rejected",
                    error=str(error),
                    accepted=False,
                )
            except Exception as error:
                attempt = dict(
                    path=str(folder),
                    status="generation_failed",
                    error=str(error),
                    traceback=traceback.format_exc(),
                    accepted=False,
                )
            attempt["model_calls"] = teacher.calls + path_case.vision_client.calls
            model_calls += attempt["model_calls"]
            attempts.append(attempt)
            save(folder / "result.json", attempt)
            save(out / "attempts.json", attempts)
            if attempt["status"] == "pipeline_passed":
                break
        passed = any(a["status"] == "pipeline_passed" for a in attempts)
        result = dict(
            domain=row["domain"],
            pattern=pattern,
            status="pipeline_passed" if passed else "no_draft",
            attempts=attempts,
            model_calls=model_calls,
            visual_trials=counter,
            accepted=passed,
        )
    except Exception as error:
        result = dict(
            domain=row["domain"],
            pattern=pattern,
            status="error",
            error=str(error),
            traceback=traceback.format_exc(),
            attempts=attempts,
            model_calls=model_calls,
            accepted=False,
        )
    finally:
        resolver.close()
    save(out / "result.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result

"""Graph, dump-page and model adapters for question construction."""

import json

import os

from pathlib import Path

import sys

REPO = Path(os.environ["MMSA_CONSTRUCT_ROOT"])

STEP = REPO / "build_sa_mmqa/step3_local_multimodal_graph_sample"

sys.path[:0] = [
    str(STEP),
    str(REPO / "build_sa_mmqa/step4_local_multimodal_qa_construct"),
]

import three_hop_visual_qa as qa

from graph_query_service import GraphQueryClient

from wiki_browse_images import RawWikiBrowseClient, RawBrowseCache


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


def admitted(entity):
    e = qa.identity.normalize(entity)
    return (
        qa.eligible_entity(e)
        and not e.lstrip("/").isdigit()
        and not any(
            e.casefold().startswith("/" + p)
            for p in ("lists_", "index_of_", "outline_of_", "timeline_of_")
        )
    )


def stable_entity(meta):
    return bool(meta.get("wikidata_id")) and not any(
        q in str(meta.get("p31", "")) for q in ("Q13406463", "Q4167410")
    )


class Case:
    def __init__(self, row, out):
        self.row, self.out = row, out
        self.g = GraphQueryClient(
            os.environ.get("MMSA_GRAPH_SOCKET", "work/graph.sock"), timeout=90
        )
        self.browser = RawWikiBrowseClient()
        self.cache = RawBrowseCache(out / "browse.jsonl")
        self.client = qa.LLMClient(
            model=os.environ["MMSA_TEACHER_MODEL"], max_tokens=9000, timeout=180
        )
        self.calls = 0
        self.images, self.meta, self.heat = {}, {}, {}

    def ask(self, stage, instruction, payload):
        self.calls += 1
        prompt = instruction + "\nInput:\n" + json.dumps(payload, ensure_ascii=False)
        save(self.out / "stage.json", {"stage": stage, "calls": self.calls})
        save(
            self.out / ("call_%02d_input.json" % self.calls),
            {"stage": stage, "prompt": prompt},
        )
        result = self.client._post_chat([{"role": "user", "content": prompt}])
        save(
            self.out / ("call_%02d_output.json" % self.calls),
            {"stage": stage, "response": result},
        )
        return qa.parse_json_response(result)

    def page(self, entity):
        r = self.cache.get_or_fetch(entity, self.browser)
        if r["status"] != "ok":
            raise RuntimeError("page unavailable: " + entity + ": " + r["error"])
        return r

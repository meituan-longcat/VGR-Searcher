#!/usr/bin/env python3
"""Persistent read-only graph_text/graph_image query service over a Unix socket."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sqlite3
import socket
import socketserver
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

from three_hop_visual_qa import (
    DEFAULT_IMAGE_SQLITE,
    DEFAULT_TEXT_GRAPH,
    SkeletonConfig,
    VisualGraphStore,
)


class _JsonHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        raw = self.rfile.readline()
        if not raw:
            return
        try:
            request = json.loads(raw.decode("utf-8"))
            result = self.server.dispatch(request)  # type: ignore[attr-defined]
            response = {"ok": True, "result": result}
        except Exception as exc:
            response = {"ok": False, "error": "{}: {}".format(type(exc).__name__, exc)}
        self.wfile.write(
            (json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8")
        )


class JsonUnixServer(socketserver.UnixStreamServer):
    def __init__(self, socket_path: str, dispatch: Callable[[Mapping[str, Any]], Any]):
        self.socket_path = socket_path
        self.dispatch = dispatch
        path = Path(socket_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
        super().__init__(socket_path, _JsonHandler)

    def server_close(self) -> None:
        super().server_close()
        path = Path(self.socket_path)
        if path.exists():
            path.unlink()


class GraphQueryClient:
    def __init__(self, socket_path: str, timeout: float = 900.0):
        self.socket_path = socket_path
        self.timeout = timeout

    def request(self, request: Mapping[str, Any]) -> Any:
        payload = (json.dumps(dict(request), ensure_ascii=False) + "\n").encode("utf-8")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(self.timeout)
            client.connect(self.socket_path)
            client.sendall(payload)
            chunks = []
            while True:
                chunk = client.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                if b"\n" in chunk:
                    break
        response = json.loads(b"".join(chunks).decode("utf-8"))
        if not response.get("ok"):
            raise RuntimeError(str(response.get("error") or "graph query failed"))
        return response.get("result")

    def health(self) -> Dict[str, Any]:
        return dict(self.request({"op": "health"}))

    def plan_paths(self, seed: str, config: SkeletonConfig) -> Any:
        # Sample paths through the resident graph service.
        from median_entity_sampling import plan_paths

        image_path = self.health()["image_sqlite"]
        with VisualGraphStore(image_path) as store:
            stats = {}

            def neighbors(entity):
                rows = self.request(
                    {
                        "op": "image_neighbors",
                        "entity": entity,
                        "config": {"max_scan_rows": config.max_scan_rows},
                    }
                )
                for row in rows:
                    if row["dst"] not in stats:
                        stats[row["dst"]] = store.entity_stats(row["dst"])
                return [
                    row
                    for row in rows
                    if int(stats[row["dst"]].get("image_count") or 0) >= 1
                ]

            def metadata(names):
                result = {}
                for start in range(0, len(names), 5000):
                    result.update(self.entity_meta_batch(names[start : start + 5000]))
                return result

            return plan_paths(
                seed, neighbors, metadata, self.entity_heat, config.path_limit
            )

    def entity_heat(self, entity: str) -> int:
        # Query exact counts for sampled candidates only; do not collapse hot
        # entities to one capped value, which would invalidate the median.
        if not hasattr(self, "_heat_cache"):
            self._heat_cache = {}
        if entity not in self._heat_cache:
            self._heat_cache[entity] = self.request({"op": "entity_heat", "entity": entity})
        return self._heat_cache[entity]

    def entity_meta_batch(self, entities: list) -> Dict[str, Dict[str, Any]]:
        return dict(
            self.request({"op": "entity_meta_batch", "entities": list(entities)})
        )


class GraphBackend:
    def __init__(self, text_graph_path: str, image_sqlite_path: str):
        started = time.time()
        print("loading graph_text {}".format(text_graph_path), flush=True)
        self.db = sqlite3.connect(Path(text_graph_path).resolve().as_uri() + "?mode=ro", uri=True)
        self.node_count = self.db.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
        print("opening graph_image {}".format(image_sqlite_path), flush=True)
        self.store = VisualGraphStore(image_sqlite_path)
        self.started_at = time.time()
        self.load_seconds = self.started_at - started
        self.text_graph_path = str(Path(text_graph_path).expanduser())
        self.image_sqlite_path = str(Path(image_sqlite_path).expanduser())

    def close(self) -> None:
        self.store.conn.close()
        self.db.close()

    @staticmethod
    def _config(values: Optional[Mapping[str, Any]]) -> SkeletonConfig:
        values = values or {}
        allowed = {
            "max_nodes",
            "max_neighbors_per_mode",
            "max_scan_rows",
            "path_limit",
            "beam_width",
            "contact_sheet_limit",
            "candidate_scan_limit",
            "min_contact_images",
            "request_timeout",
        }
        return SkeletonConfig(
            **{key: int(value) for key, value in values.items() if key in allowed}
        )

    def dispatch(self, request: Mapping[str, Any]) -> Any:
        op = str(request.get("op") or "")
        if op == "health":
            return {
                "status": "ready",
                "pid": os.getpid(),
                "uptime_seconds": round(time.time() - self.started_at, 3),
                "load_seconds": round(self.load_seconds, 3),
                "text_graph": self.text_graph_path,
                "image_sqlite": self.image_sqlite_path,
                "text_nodes": self.node_count,
                "capabilities": [
                    "text_neighbors",
                    "image_neighbors",
                    "entity_heat",
                    "entity_meta_batch",
                ],
            }
        if op == "entity_meta_batch":
            requested = [str(value) for value in request.get("entities") or []]
            if len(requested) > 5000:
                raise ValueError("entity_meta_batch supports at most 5000 entities")
            result = {e: {"wikidata_id": None, "p31": ""} for e in requested}
            for start in range(0, len(requested), 500):
                batch = requested[start:start + 500]
                placeholders = ",".join("?" for _ in batch)
                for e, qid, p31 in self.db.execute(
                    f"SELECT entity,qid,p31 FROM pages WHERE entity IN ({placeholders})", batch
                ):
                    result[e] = {"wikidata_id": qid, "p31": p31}
            return result
        entity = str(request.get("entity") or request.get("seed") or "")
        if not entity:
            raise ValueError("entity or seed is required")
        if op == "text_neighbors":
            limit = int(request.get("limit") or 100)
            def select(query):
                return [row[0] for row in self.db.execute(query, (entity, limit))]
            return {
                "entity": entity,
                "outgoing": select("SELECT target FROM links WHERE source=? ORDER BY target LIMIT ?"),
                "incoming": select("SELECT source FROM links WHERE target=? ORDER BY source LIMIT ?"),
            }
        if op == "entity_heat":
            row = self.db.execute("SELECT degree FROM degrees WHERE target=?", (entity,)).fetchone()
            return row[0] if row else 0
        if op == "image_neighbors":
            return self.store.image_neighbors(
                entity, self._config(request.get("config"))
            )
        raise ValueError("unknown op: {}".format(op))


def _live_server(socket_path: str) -> bool:
    try:
        return (
            GraphQueryClient(socket_path, timeout=2).health().get("status") == "ready"
        )
    except Exception:
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--pid-file", required=True)
    parser.add_argument("--ready-file", required=True)
    parser.add_argument("--text-graph", default=DEFAULT_TEXT_GRAPH)
    parser.add_argument("--image-sqlite", default=DEFAULT_IMAGE_SQLITE)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    socket_path = Path(args.socket).expanduser().resolve()
    pid_path = Path(args.pid_file).expanduser().resolve()
    ready_path = Path(args.ready_file).expanduser().resolve()
    if socket_path.exists() and _live_server(str(socket_path)):
        raise SystemExit(
            "graph query service already running at {}".format(socket_path)
        )
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    ready_path.parent.mkdir(parents=True, exist_ok=True)
    backend = GraphBackend(args.text_graph, args.image_sqlite)
    server = JsonUnixServer(str(socket_path), backend.dispatch)
    pid_path.write_text(str(os.getpid()) + "\n", encoding="utf-8")
    ready_path.write_text(
        json.dumps(backend.dispatch({"op": "health"}), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    def stop(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(
        json.dumps(backend.dispatch({"op": "health"}), ensure_ascii=False), flush=True
    )
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
        backend.close()
        for path in (pid_path, ready_path):
            if path.exists():
                path.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

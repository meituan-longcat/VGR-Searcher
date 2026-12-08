"""Cheap local QID identity checks shared by generation entry points."""

import json
import os
import re
import socket
import threading
from urllib.parse import unquote, urlsplit

VERSION = "qid_image_guards_v1"
_cache = {}
_lock = threading.RLock()


def normalize(entity):
    value = unquote(str(entity)).split("#", 1)[0]
    if value.startswith(("http://", "https://")):
        value = urlsplit(value).path
    if value.startswith("/wiki/"):
        value = value[5:]
    return "/" + value.lstrip("/").replace(" ", "_")


def metadata(entities, supplied=None, socket_path=None):
    names = sorted({normalize(e) for e in entities if e})
    path = socket_path or os.environ.get("MMSA_GRAPH_SOCKET", "work/graph.sock")
    with _lock:
        for e, row in (supplied or {}).items():
            if row.get("wikidata_id"):
                _cache[(path, normalize(e))] = row
        missing = [e for e in names if (path, e) not in _cache]
        for offset in range(0, len(missing), 5000):
            batch = missing[offset : offset + 5000]
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(60)
                client.connect(path)
                client.sendall(
                    (
                        json.dumps({"op": "entity_meta_batch", "entities": batch})
                        + "\n"
                    ).encode()
                )
                with client.makefile() as stream:
                    response = json.loads(stream.readline())
            if not response.get("ok"):
                raise RuntimeError(
                    "QID metadata query failed: " + str(response.get("error"))
                )
            for e in batch:
                if e not in response["result"]:
                    raise RuntimeError("QID metadata response missing entity: " + e)
                _cache[(path, e)] = response["result"][e]
        return {e: _cache[(path, normalize(e))] for e in entities if e}


def key(entity, meta):
    qid = (meta.get(entity) or meta.get(normalize(entity)) or {}).get("wikidata_id")
    return (
        ("qid", qid)
        if re.fullmatch(r"Q[1-9][0-9]*", str(qid or ""))
        else ("entity", normalize(entity))
    )


def validate_path(entities, forbidden=(), supplied=None):
    meta = metadata(list(entities) + list(forbidden), supplied)
    ids = [key(e, meta) for e in entities]
    if len(ids) != len(set(ids)):
        raise ValueError("path repeats an entity/QID alias")
    if set(ids) & {key(e, meta) for e in forbidden}:
        raise ValueError("path contains forbidden entity/QID (answer or other anchor)")
    return meta


def validate_branches(a, b, target):
    meta = metadata([a, b, target])
    if len({key(e, meta) for e in (a, b, target)}) != 3:
        raise ValueError("A/B/T must have distinct entity/QID identities")
    return meta

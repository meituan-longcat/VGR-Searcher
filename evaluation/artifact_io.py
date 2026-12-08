"""Atomic JSON writes with Unicode validation."""

import json
import os
import re

_SURROGATES = re.compile("[\\ud800-\\udfff]")


def json_safe_unicode(value):
    """Repair invalid Unicode at serialization boundaries; reject circular containers."""
    seen = set()

    def walk(item):
        if isinstance(item, str):
            if not _SURROGATES.search(item):
                return item
            return item.encode("utf-16-le", "surrogatepass").decode(
                "utf-16-le", "replace"
            )
        if isinstance(item, (dict, list, tuple)):
            if id(item) in seen:
                raise ValueError("Circular reference detected")
            seen.add(id(item))
            try:
                if isinstance(item, dict):
                    result = {}
                    for key, val in item.items():
                        safe_key = walk(key)
                        if safe_key in result:
                            raise ValueError(
                                "Unicode normalization would merge JSON object keys"
                            )
                        result[safe_key] = walk(val)
                    return result
                result = [walk(val) for val in item]
                return tuple(result) if isinstance(item, tuple) else result
            finally:
                seen.remove(id(item))
        return item

    return walk(value)


def atomic_json(path, value):
    """Publish a complete JSON file with an atomic replace."""
    value = json_safe_unicode(value)
    path = os.fspath(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
    os.replace(tmp, path)

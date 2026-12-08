"""Bounded parallel execution with results returned in input order."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

TOOL_WORKERS = 8
SEARCH_QUERY_WORKERS = 8
POLICY = "parallel-tools8-search8-ordered-images-v1"


def ordered_parallel_map(fn, items, max_workers=TOOL_WORKERS):
    """Join bounded parallel work and return results in input order."""
    items = list(items)
    if len(items) < 2:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(
        max_workers=min(max_workers, len(items)), thread_name_prefix="agent-tool"
    ) as pool:
        futures = [pool.submit(copy_context().run, fn, item) for item in items]
        return [future.result() for future in futures]

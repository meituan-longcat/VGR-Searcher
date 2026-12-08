"""Allowlisted error metadata without credentials, URLs, or absolute paths."""

import os
import re
import time

_LABEL = re.compile("[A-Za-z_][A-Za-z0-9_.-]{0,95}\\Z")
_TEXT_KEYS = {"service", "tool", "reason", "exception_type", "file", "function"}
_INT_KEYS = {"attempt", "attempts", "http_status", "service_code", "line"}


def _label(value):
    return value if isinstance(value, str) and _LABEL.fullmatch(value) else "unknown"


def sanitize_diagnostics(value, depth=0):
    if not isinstance(value, dict) or depth > 4:
        return {}
    result = {}
    for key, item in value.items():
        if key in _TEXT_KEYS:
            result[key] = _label(item)
        elif key in _INT_KEYS and type(item) is int and (abs(item) < 10**12):
            result[key] = item
        elif (
            key == "elapsed_seconds"
            and type(item) in (int, float)
            and (0 <= item < 10**9)
        ):
            result[key] = round(item, 3)
        elif key in {"history", "frames", "causes"} and isinstance(item, list):
            result[key] = [sanitize_diagnostics(v, depth + 1) for v in item[-32:]]
    return result


def exception_diagnostics(exc):
    result = sanitize_diagnostics(getattr(exc, "diagnostics", {}))
    result["exception_type"] = _label(type(exc).__name__)
    (frames, tb) = ([], exc.__traceback__)
    while tb is not None:
        frames.append(
            {
                "file": _label(os.path.basename(tb.tb_frame.f_code.co_filename)),
                "function": _label(tb.tb_frame.f_code.co_name),
                "line": tb.tb_lineno,
            }
        )
        tb = tb.tb_next
    result["frames"] = frames[-16:]
    (causes, seen, cause) = ([], {id(exc)}, exc)
    for _ in range(4):
        cause = cause.__cause__ or (
            None if cause.__suppress_context__ else cause.__context__
        )
        if cause is None or id(cause) in seen:
            break
        seen.add(id(cause))
        entry = sanitize_diagnostics(getattr(cause, "diagnostics", {}))
        entry["exception_type"] = _label(type(cause).__name__)
        causes.append(entry)
    if causes:
        result["causes"] = causes
    return result


class RetryDiagnostics:
    def __init__(self, service):
        self.service = _label(service)
        self.started = time.monotonic()
        self.attempts = 0
        self.history = []

    def start(self):
        self.attempts += 1
        self.history.append({"attempt": self.attempts})
        self.history = self.history[-32:]

    def response(self, response):
        status = getattr(response, "status_code", None)
        if type(status) is int:
            self.history[-1]["http_status"] = status

    def service_code(self, code):
        if type(code) is int:
            self.history[-1]["service_code"] = code

    def failed(self, exc):
        self.history[-1]["exception_type"] = _label(type(exc).__name__)
        self.history[-1].update(sanitize_diagnostics(getattr(exc, "diagnostics", {})))

    def snapshot(self):
        return sanitize_diagnostics(
            {
                "service": self.service,
                "attempts": self.attempts,
                "elapsed_seconds": time.monotonic() - self.started,
                "history": self.history,
            }
        )

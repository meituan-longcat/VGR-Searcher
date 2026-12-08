"""Identify confirmed model context overflows using bounded diagnostic evidence."""

import hashlib
import re
from net import FrameworkError

_CODES = {
    "context_length_exceeded",
    "context_window_exceeded",
    "context_limit_exceeded",
    "prompt_too_long",
}
_PATTERNS = (
    "maximum context length is\\s*\\d+\\s*tokens",
    "exceeded model token limit\\s*:\\s*\\d+",
    "(?:input|prompt) (?:is )?too long.{0,100}(?:tokens|context|maximum)",
    "(?:input|prompt).{0,100}exceeds? .{0,40}(?:context (?:window|length)|maximum.{0,30}tokens)",
)


class ContextOverflowError(FrameworkError):
    def __init__(self, evidence):
        super().__init__("model_context_overflow")
        self.evidence = evidence


def detect_context_overflow(exc, *, provider=None, request_max_tokens=None):
    if isinstance(exc, ContextOverflowError):
        return exc
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    response = getattr(exc, "response", None)
    if status is None:
        status = getattr(response, "status_code", None)
    if body is None and response is not None:
        try:
            body = response.json()
        except Exception:
            pass
    code = getattr(exc, "code", None)
    message = str(exc)
    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict):
            code = error.get("code") or code
            message = str(error.get("message") or message)
    known_code = isinstance(code, str) and code in _CODES
    rule = "error_code" if known_code else None
    if rule is None and status in (400, 413, 422):
        for i, pattern in enumerate(_PATTERNS):
            if re.search(pattern, message, re.I | re.S):
                rule = "server_message_%d" % i
                break
    valid_client_budget = request_max_tokens is None or (
        type(request_max_tokens) is int and request_max_tokens > 0
    )
    if (
        rule is None
        and provider == "vllm"
        and valid_client_budget
        and (status == 400)
        and re.search("\\bmax_tokens must be at least 1, got 0\\b", message, re.I)
    ):
        rule = "vllm_zero_remaining_output_budget"
    if rule is None:
        return None
    return ContextOverflowError(
        {
            "rule": rule,
            "status_code": status,
            "code": code if known_code else None,
            "message_sha256": hashlib.sha256(message.encode()).hexdigest(),
        }
    )

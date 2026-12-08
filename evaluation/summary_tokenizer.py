"""Optional local tokenization and conservative UTF-8 byte budgets."""

import functools
import logging
from pathlib import Path
import threading
from net import FrameworkError

DEFAULT_TOKENIZER = ""
TRUNCATION_MARKER = "...[CONTENT TRUNCATED]"
SUMMARY_INPUT_BYTE_LIMIT = 95 * 1024
logger = logging.getLogger("search_agent.summary_tokenizer")
_estimate_warning_emitted = False
_estimate_warning_lock = threading.Lock()


def truncate_with_estimate(text, max_tokens):
    """Use a conservative UTF-8 byte cap, including the truncation marker."""
    global _estimate_warning_emitted
    if max_tokens < 0:
        raise ValueError("max_tokens must be non-negative")
    with _estimate_warning_lock:
        if not _estimate_warning_emitted:
            logger.warning(
                "No summary tokenizer configured (CONTEXT_TOKENIZER_PATH); using conservative UTF-8 byte budget (including truncation marker)."
            )
            _estimate_warning_emitted = True
    return truncate_utf8(text, max_tokens)


def truncate_utf8(text, budget):
    if budget < 0:
        raise ValueError("budget must be non-negative")
    units = 0
    for index, char in enumerate(text):
        units += len(char.encode("utf-8", errors="replace"))
        if units > budget:
            marker = TRUNCATION_MARKER if budget >= len(TRUNCATION_MARKER) else ""
            prefix = text[:index].encode("utf-8", errors="replace")[
                : budget - len(marker)
            ]
            return prefix.decode("utf-8", errors="ignore") + marker
    return text


def bound_summary_messages(messages):
    remaining = SUMMARY_INPUT_BYTE_LIMIT
    bounded = []
    for message in messages:
        content = message.get("content", "")
        if not isinstance(content, str):
            raise ValueError("Summary input must contain text-only messages")
        content = truncate_utf8(content, remaining)
        remaining -= len(content.encode("utf-8", errors="replace"))
        bounded.append({**message, "content": content})
    return bounded


@functools.lru_cache(maxsize=4)
def local_tokenizer(source=DEFAULT_TOKENIZER):
    """Load a tokenizer from local files or the existing model cache; never download."""
    if not source:
        raise FrameworkError(
            "No tokenizer configured; use summary truncation estimation instead"
        )
    path = Path(source).expanduser()
    try:
        from tokenizers import Tokenizer
        from huggingface_hub import hf_hub_download

        if path.is_dir():
            path = path / "tokenizer.json"
        elif not path.is_file():
            path = Path(
                hf_hub_download(source, "tokenizer.json", local_files_only=True)
            )
        tokenizer = Tokenizer.from_file(str(path))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        return tokenizer
    except Exception as exc:
        raise FrameworkError(
            "Context tokenizer unavailable locally; set CONTEXT_TOKENIZER_PATH to a tokenizer.json, its directory, or a cached HF model ID"
        ) from exc


class SummaryTokenizer:
    def __init__(self, source=DEFAULT_TOKENIZER):
        self.source = source.strip() if source else ""

    def truncate(self, text, max_tokens):
        if not self.source:
            return truncate_with_estimate(text, max_tokens)
        text = truncate_utf8(text, max_tokens)
        ids = self.encode(text, add_special_tokens=False)
        if len(ids) > max_tokens:
            return truncate_utf8(
                self.decode(ids[:max_tokens], skip_special_tokens=True)
                + TRUNCATION_MARKER,
                max_tokens,
            )
        return text

    def encode(self, text, add_special_tokens=False):
        return (
            local_tokenizer(self.source)
            .encode(text, add_special_tokens=add_special_tokens)
            .ids
        )

    def decode(self, ids, skip_special_tokens=True):
        return local_tokenizer(self.source).decode(
            ids, skip_special_tokens=skip_special_tokens
        )

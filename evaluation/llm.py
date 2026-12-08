"""Streaming model calls, response recovery, and bounded evidence extraction."""

import logging
import random
import time
import httpx
from openai import OpenAI
from context_overflow import detect_context_overflow
from cleaning import normalize_tool_calls
from image_compat import prepare_image_messages
from net import FrameworkError
from error_diagnostics import RetryDiagnostics, exception_diagnostics
from final_summary import (
    FINAL_SUMMARY_REASONING,
    FINAL_SUMMARY_CONTENT,
    prefill_message,
)

logger = logging.getLogger("search_agent.llm")


def _openai_base_url(api_base):
    for suffix in ("/chat/completions", "/chat/completions/"):
        if api_base.endswith(suffix):
            return api_base[: -len(suffix)]
    return api_base


def _accumulate_stream(resp):
    (content, reasoning) = ("", "")
    usage = None
    response_id = None
    tool_calls = {}
    for chunk in resp:
        response_id = response_id or getattr(chunk, "id", None)
        if getattr(chunk, "usage", None):
            try:
                usage = chunk.usage.model_dump()
            except Exception:
                usage = None
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.model_dump()
        content += delta.get("content") or ""
        reasoning += delta.get("reasoning") or delta.get("reasoning_content") or ""
        for tc in delta.get("tool_calls") or []:
            i = tc.get("index", 0)
            slot = tool_calls.setdefault(
                i, {"id": "", "type": "function", "name": "", "arguments": ""}
            )
            if tc.get("id"):
                slot["id"] = tc["id"]
            func = tc.get("function") or {}
            if func.get("name"):
                slot["name"] = func["name"]
            if func.get("arguments"):
                slot["arguments"] += func["arguments"]
    ordered = [tool_calls[i] for i in sorted(tool_calls)]
    return {
        "content": content,
        "reasoning": reasoning,
        "usage": usage,
        "response_id": response_id,
        "tool_calls": [
            {
                "id": s["id"],
                "type": s["type"],
                "function": {"name": s["name"], "arguments": s["arguments"]},
            }
            for s in ordered
        ],
    }


def chat_with_tools(
    messages,
    tools,
    cfg,
    *,
    max_tokens=None,
    final_summary_prefill=False,
):
    if final_summary_prefill and cfg.provider != "vllm":
        raise ValueError("Final-summary prefill requires the vllm Qwen provider")
    from artifact_io import json_safe_unicode

    messages = json_safe_unicode(messages)
    (messages, image_events) = prepare_image_messages(messages)
    if final_summary_prefill:
        messages = [*messages, prefill_message()]
    client = OpenAI(
        base_url=_openai_base_url(cfg.api_base),
        api_key=cfg.api_key or "EMPTY",
        default_headers={"Accept": "text/event-stream"},
        http_client=httpx.Client(trust_env=False),
        max_retries=0,
    )
    try:
        kwargs = dict(
            model=cfg.model_name,
            messages=messages,
            tools=tools,
            stream=True,
            stream_options={"include_usage": True},
        )
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        kwargs.update(
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            presence_penalty=cfg.presence_penalty,
            extra_body={
                "top_k": cfg.top_k,
                "min_p": cfg.min_p,
                "repetition_penalty": cfg.repetition_penalty,
                "chat_template_kwargs": {"enable_thinking": cfg.enable_thinking},
            },
        )
        if final_summary_prefill:
            kwargs["extra_body"].update(
                add_generation_prompt=False, continue_final_message=True
            )
            kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"] = False
        attempt = 0
        while attempt < 5:
            attempt += 1
            try:
                resp = client.chat.completions.create(timeout=3600, **kwargs)
                try:
                    message = _accumulate_stream(resp)
                finally:
                    resp.close()
                content = message.get("content") or ""
                reasoning = (
                    message.get("reasoning") or message.get("reasoning_content") or ""
                )
                tool_calls = normalize_tool_calls(message)
                if not tool_calls and (not content.strip()) and (not reasoning.strip()):
                    continue
                if "<function_calls>" in content:
                    continue
                if final_summary_prefill:
                    continuation = reasoning + content
                    if not continuation.strip() and (not tool_calls):
                        continue
                    content = FINAL_SUMMARY_CONTENT + continuation
                    reasoning = FINAL_SUMMARY_REASONING
                return {
                    "content": content,
                    "reasoning_content": reasoning,
                    "tool_calls": tool_calls,
                    "usage": message.get("usage"),
                    "response_id": message.get("response_id"),
                    **({"image_preprocessing": image_events} if image_events else {}),
                }
            except Exception as exc:
                overflow = detect_context_overflow(
                    exc,
                    provider=cfg.provider,
                    request_max_tokens=kwargs.get(
                        "max_completion_tokens", kwargs.get("max_tokens")
                    ),
                )
                if overflow is not None:
                    raise overflow from exc
                logger.error("Model request failed: %s", exception_diagnostics(exc))
                time.sleep(random.uniform(10, 30))
        raise FrameworkError("Model request failed after 5 attempts")
    finally:
        client.close()


def auxiliary_chat(messages, cfg, *, max_tokens, temperature, timeout):
    """One OpenAI-compatible, non-streaming request to the auxiliary vLLM server."""
    headers = {"Content-Type": "application/json"}
    if cfg.aux_api_key:
        headers["Authorization"] = f"Bearer {cfg.aux_api_key}"
    data = {
        "model": cfg.aux_model_name,
        "messages": messages,
        "stream": False,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    url = _openai_base_url(cfg.aux_api_base).rstrip("/") + "/chat/completions"
    resp = httpx.post(url, headers=headers, json=data, timeout=timeout, trust_env=False)
    if resp.status_code != 200:
        raise FrameworkError(
            f"Auxiliary model HTTP {resp.status_code}",
            diagnostics={"http_status": resp.status_code},
        )
    content = resp.json()["choices"][0]["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise FrameworkError("Auxiliary model returned empty content")
    return content


def summarize(extractor_messages, cfg, *, max_tokens=8192, validate=None):
    from summary_tokenizer import bound_summary_messages

    messages = bound_summary_messages(extractor_messages)
    if messages and all(message.get("role") == "system" for message in messages):
        messages = [{**message, "role": "user"} for message in messages]
    diagnostics = RetryDiagnostics("summary")
    for attempt in range(4):
        diagnostics.start()
        try:
            content = auxiliary_chat(
                messages, cfg, max_tokens=max_tokens, temperature=0.6,
                timeout=cfg.summary_timeout_sec,
            )
            if validate is not None:
                validate(content)
            return content
        except Exception as exc:
            diagnostics.failed(exc)
            logger.warning("Summary request %d/4 failed: %s", attempt + 1, exception_diagnostics(exc))
    raise FrameworkError("Summary request budget exhausted", diagnostics=diagnostics.snapshot())

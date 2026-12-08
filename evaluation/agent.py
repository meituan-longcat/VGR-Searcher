"""Multimodal agent loop with ordered tool results and checkpoint recovery."""

import copy
import json
import logging
import os
import re
from cleaning import repair_tool_arguments, strip_roadmap
from llm import chat_with_tools
from final_summary_budget import MARGIN, plan_closing, remember_input, remember_output
from net import FrameworkError, fetch_public
from prompts import SYSTEM_PROMPT_IMAGE, SYSTEM_PROMPT_TEXT
from tools import ImageToolResult, ToolBox, image_bytes_to_jpeg_b64, load_tool_schemas

logger = logging.getLogger("search_agent.agent")
_REASONING_TOOL_CALL_RE = re.compile(
    "<\\s*(?:tool_call|function_calls?)\\b", re.IGNORECASE
)
_REASONING_TOOL_CALL_RETRY_LIMIT = 3
MAX_TURNS_MESSAGE = "You have reached the maximum number of turns. You MUST answer NOW.\nDo NOT call any tools. Give ONLY your final short answer inside <answer>...</answer> tags.\nFormat: <answer>YOUR_SHORT_ANSWER_ONLY</answer>"
FINAL_SUMMARY_MARGIN = MARGIN
FINAL_SUMMARY_MESSAGE = "You are approaching the context limit. No further tool calls are allowed. Use the evidence already collected to answer the original question in this turn. "


def _tool_call_id(tool_call, idx):
    return tool_call.get("id") or f"call_{idx}"


def _to_openai_tool_call(tool_call, idx):
    args = tool_call.get("arguments", {})
    if isinstance(args, str):
        args = repair_tool_arguments(args)
    args = json.dumps(args, ensure_ascii=False)
    return {
        "id": _tool_call_id(tool_call, idx),
        "type": "function",
        "function": {"name": tool_call.get("name", ""), "arguments": args},
    }


def _reasoning_contains_tool_call(message):
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    return bool(_REASONING_TOOL_CALL_RE.search(reasoning))


IMAGE_ID = re.compile("<image: (0|[1-9][0-9]*)>")


def validate_image_map(entries):
    if not isinstance(entries, dict):
        raise FrameworkError("Invalid checkpoint image_map")
    for ref, value in entries.items():
        if (
            not IMAGE_ID.fullmatch(ref)
            or not isinstance(value, dict)
            or (
                not any(
                    (
                        isinstance(value.get(k), str) and value[k]
                        for k in ("base64", "url", "thumbnail_url")
                    )
                )
            )
        ):
            raise FrameworkError(f"Invalid checkpoint image_map entry: {ref}")
    return entries


class Agent:
    def __init__(self, cfg, save_log_path=None, summary_tokenizer=None):
        self.cfg = cfg
        self.save_log_path = save_log_path
        self.tools = load_tool_schemas(cfg.tool_name_list)
        self.toolbox = ToolBox(cfg, summary_tokenizer=summary_tokenizer)
        self.image_map = self.toolbox.image_map
        self.turn_records = []
        self._trace_start_iter = 0
        self._final_summary_pending = False
        self._context_anchors = []
        self._final_summary_events = []
        self.cache_filename = None
        self.responses_state = {
            "previous_response_id": None,
            "consumed_message_count": 0,
        }

    def search(self, query, image_list=None):
        query = strip_roadmap(query, keep=self.cfg.keep_roadmap)
        only_text = not image_list and bool(query)
        self.toolbox.restore_image_map({})
        self._final_summary_pending = False
        self._context_anchors = []
        self._final_summary_events = []
        messages = None
        self.responses_state = {
            "previous_response_id": None,
            "consumed_message_count": 0,
        }
        self.turn_records = []
        self._trace_start_iter = 0
        iters = 0
        if self.cfg.continue_from_checkpoint and self.save_log_path:
            self.cache_filename = self.save_log_path.replace(".log", ".cache")
            if os.path.isfile(self.cache_filename):
                try:
                    with open(self.cache_filename, encoding="utf-8") as f:
                        cache = json.load(f)
                    messages = cache["messages"]
                    if not isinstance(messages, list) or not messages:
                        raise FrameworkError("Invalid checkpoint messages")
                    registry = validate_image_map(cache.get("image_map"))
                    self.toolbox.restore_image_map(registry)
                    iters = cache.get("iters", 0)
                    if "trace_start_iter" in cache or "turn_records" in cache:
                        start = cache.get("trace_start_iter")
                        history = cache.get("turn_records")
                        if (
                            type(start) is not int
                            or type(iters) is not int
                            or (not 0 <= start <= iters)
                            or (not isinstance(history, list))
                            or (len(history) != iters - start)
                            or any(
                                (
                                    not isinstance(turn, dict) or turn.get("iter") != i
                                    for (i, turn) in enumerate(history, start)
                                )
                            )
                        ):
                            raise FrameworkError("Invalid checkpoint turn history")
                        self._trace_start_iter = start
                        self.turn_records = history
                    else:
                        self._trace_start_iter = iters
                    self._final_summary_pending = (
                        cache.get("final_summary_pending", False) is True
                    )
                    self._context_anchors = cache.get("context_budget_anchors", [])
                    self._final_summary_events = cache.get("final_summary_events", [])
                    if (
                        self.cfg.final_summary_context_length
                        and self._final_summary_pending
                        and (not self._final_summary_events)
                    ):
                        raise FrameworkError(
                            "Legacy final-summary checkpoint has no budget proof; do not silently resume it"
                        )
                    if self.cfg.provider in ("responses_stored", "responses_inline"):
                        state = cache.get("responses_state")
                        has_tool_history = any(
                            (
                                m.get("role") == "assistant" and m.get("tool_calls")
                                for m in messages
                                if isinstance(m, dict)
                            )
                        )
                        if not isinstance(state, dict):
                            if has_tool_history:
                                raise FrameworkError(
                                    "Responses checkpoint has tool history but no responses_state"
                                )
                        else:
                            previous = state.get("previous_response_id")
                            consumed = state.get("consumed_message_count", 0)
                            if has_tool_history and (not previous):
                                raise FrameworkError(
                                    "Responses checkpoint tool history is missing previous_response_id"
                                )
                            if not isinstance(
                                consumed, int
                            ) or not 0 <= consumed <= len(messages):
                                raise FrameworkError(
                                    "Responses checkpoint consumed_message_count is invalid"
                                )
                            self.responses_state = {
                                "previous_response_id": previous,
                                "consumed_message_count": consumed,
                            }
                except FrameworkError:
                    raise
                except Exception as exc:
                    raise FrameworkError(
                        "Cannot restore checkpoint; original cache preserved"
                    ) from exc
        if messages is None:
            image_contents = self._download_images(image_list)
            messages = self._build_messages(query, image_contents, only_text)
        return self.run(messages, iters)

    def _download_images(self, image_list):
        image_contents = []
        if not image_list:
            return image_contents
        for image_data in image_list:
            final_url = None
            if isinstance(image_data, str):
                final_url = image_data
            elif isinstance(image_data, dict):
                final_url = image_data.get("url") or (
                    list(image_data.values())[0] if image_data else None
                )
            if not final_url:
                continue
            raw = self._read_image_bytes(final_url)
            final_b64 = image_bytes_to_jpeg_b64(raw)
            if not final_b64:
                raise FrameworkError(
                    f"Invalid input image (possibly an HTML response or unsupported image format): {final_url}"
                )
            self.toolbox._register_image({"url": final_url, "base64": final_b64})
            image_contents.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{final_b64}"},
                }
            )
        return image_contents

    def _read_image_bytes(self, src):
        if (
            isinstance(src, str)
            and (not src.startswith(("http://", "https://")))
            and os.path.isfile(src)
        ):
            try:
                with open(src, "rb") as f:
                    return f.read()
            except Exception as e:
                raise FrameworkError(
                    f"Unable to read local input image: {src}: {type(e).__name__}: {e}"
                )
        try:
            resp = fetch_public(src)
        except Exception as e:
            raise FrameworkError(f"Input image download failed: {src}: {type(e).__name__}: {e}")
        if resp.status_code != 200:
            raise FrameworkError(f"Input image HTTP status={resp.status_code}: {src}")
        return resp.content

    def _build_messages(self, query, image_contents, only_text):
        if not only_text:
            user_content = []
            img_i = 0
            for ic in image_contents:
                if ic.get("type") == "image_url":
                    user_content.append(
                        {
                            "type": "text",
                            "text": f"User uploaded image (image_id: <image: {img_i}>):",
                        }
                    )
                    user_content.append(ic)
                    img_i += 1
                else:
                    user_content.append(ic)
            hint = (
                "\nWhen a tool needs to reference an uploaded image (e.g. VisualSearch's reference_id), use its exact image_id shown above (e.g. <image: 0>).\n"
                if img_i
                else ""
            )
            user_content.append({"type": "text", "text": f"{hint}{query}"})
            return [
                {"role": "system", "content": SYSTEM_PROMPT_IMAGE},
                {"role": "user", "content": user_content},
            ]
        return [
            {"role": "system", "content": SYSTEM_PROMPT_TEXT},
            {"role": "user", "content": query},
        ]

    def _call_model(self, messages):
        kwargs = {}
        if self.final_summary_prefill:
            kwargs["final_summary_prefill"] = True
        if self.cfg.provider in ("responses_stored", "responses_inline"):
            kwargs["responses_state"] = self.responses_state
        previous_state = copy.deepcopy(self.responses_state)
        reply = chat_with_tools(messages, self.tools, self.cfg, **kwargs)
        if self.cfg.final_summary_context_length and (not self._final_summary_pending):
            remember_input(
                messages, reply.get("usage"), previous_state, self._context_anchors
            )
        return reply

    @property
    def final_summary_prefill(self):
        return self.cfg.final_summary_mode == "prefill" and self._final_summary_pending

    def _prepare_final_summary(self, messages):
        if not self.cfg.final_summary_context_length or self._final_summary_pending:
            return
        plan = plan_closing(
            messages,
            self.tools,
            self._context_anchors,
            limit=self.cfg.final_summary_context_length,
            mode=self.cfg.final_summary_mode,
            prompt=FINAL_SUMMARY_MESSAGE,
            responses=self.cfg.provider in ("responses_stored", "responses_inline"),
        )
        if plan is None:
            return
        (outgoing, state, event) = plan
        messages[:] = outgoing
        if state is not None:
            self.responses_state = state
        self._final_summary_pending = True
        self._final_summary_events.append(event)
        logger.info(
            "Final summary: removed_rounds=%d closing_budget=%d input_budget=%d source=%s",
            event["removed_round_count"],
            event["closing_budget_tokens"],
            event["input_budget"],
            event["count_source"],
        )

    def run(self, messages, iters=0):
        turn_limit_message = {"role": "user", "content": MAX_TURNS_MESSAGE}
        if (
            iters >= self.cfg.max_assistant_turns
            and (not self._final_summary_pending)
            and (not messages or messages[-1] != turn_limit_message)
        ):
            messages.append(turn_limit_message)
        self._prepare_final_summary(messages)
        if self.cfg.continue_from_checkpoint and self.cache_filename:
            cache = {
                "messages": messages,
                "iters": iters,
                "image_map": self.image_map,
                "turn_records": self.turn_records,
                "trace_start_iter": self._trace_start_iter,
                "final_summary_pending": self._final_summary_pending,
                "context_budget_anchors": self._context_anchors,
                "final_summary_events": self._final_summary_events,
            }
            if self.cfg.provider in ("responses_stored", "responses_inline"):
                cache["responses_state"] = dict(self.responses_state)
            from artifact_io import atomic_json

            atomic_json(self.cache_filename, cache)
        message = self._call_model(messages)
        empty_retry = 0
        reasoning_tool_call_retry = 0
        while not message.get("tool_calls"):
            leaked_tool_call = _reasoning_contains_tool_call(message)
            empty_output = not (message.get("content") or "").strip()
            if leaked_tool_call:
                if reasoning_tool_call_retry >= _REASONING_TOOL_CALL_RETRY_LIMIT:
                    logger.error(
                        "No structured tool calls after %d retries for tool-call markers in reasoning",
                        _REASONING_TOOL_CALL_RETRY_LIMIT,
                    )
                    break
                reasoning_tool_call_retry += 1
                logger.warning(
                    "Tool-call marker in reasoning, retrying (%d/%d)",
                    reasoning_tool_call_retry,
                    _REASONING_TOOL_CALL_RETRY_LIMIT,
                )
            elif empty_output:
                if empty_retry >= self.cfg.empty_output_retry:
                    break
                empty_retry += 1
            else:
                break
            retry = self._call_model(messages)
            if retry:
                message = retry
        tool_calls = message.get("tool_calls", [])
        assistant_msg = {"role": "assistant", "content": message.get("content", "")}
        reasoning = message.get("reasoning_content", "")
        if reasoning:
            assistant_msg["reasoning"] = reasoning
            assistant_msg["reasoning_content"] = reasoning
        if tool_calls:
            assistant_msg["tool_calls"] = [
                _to_openai_tool_call(tc, i) for (i, tc) in enumerate(tool_calls)
            ]
        messages.append(assistant_msg)
        if self.cfg.final_summary_context_length and (not self._final_summary_pending):
            remember_output(
                messages,
                self.tools,
                message.get("usage"),
                self.responses_state,
                self._context_anchors,
            )
        self.turn_records.append(
            {
                "iter": iters,
                "reasoning_content": message.get("reasoning_content", ""),
                "content": message.get("content", ""),
                "tool_calls": copy.deepcopy(tool_calls),
                "usage": message.get("usage"),
                "final_summary_prefill": self.final_summary_prefill,
            }
        )
        if self._final_summary_pending:
            self.turn_records[-1]["context_reminders"] = copy.deepcopy(
                self._final_summary_events
            )
            if tool_calls:
                raise FrameworkError(
                    "Final-summary closing response requested further tools"
                )
        if message.get("image_preprocessing"):
            self.turn_records[-1]["image_preprocessing"] = message[
                "image_preprocessing"
            ]
        if not tool_calls:
            return messages
        if iters >= self.cfg.max_assistant_turns:
            raise FrameworkError("Turn limit reached without a final answer")
        tool_results = self.toolbox.invoke_many(tool_calls)
        for i, (tool_call, exec_res) in enumerate(zip(tool_calls, tool_results)):
            if isinstance(exec_res, ImageToolResult):
                content = list(exec_res)
            elif isinstance(exec_res, str):
                content = exec_res
            else:
                content = json.dumps(exec_res, ensure_ascii=False)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": _tool_call_id(tool_call, i),
                    "content": content,
                }
            )
        return self.run(messages, iters + 1)

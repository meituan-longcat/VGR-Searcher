"""Load model, tool, and runtime settings from environment variables."""

import math
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    provider: str
    api_base: str
    api_key: str
    model_name: str
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    repetition_penalty: float
    enable_thinking: bool
    max_token_length: int
    max_assistant_turns: int
    empty_output_retry: int
    tool_name_list: list
    keep_roadmap: bool
    continue_from_checkpoint: bool
    example_timeout_sec: int
    aux_api_base: str
    aux_api_key: str
    aux_model_name: str
    max_attempts: int
    retry_delay_sec: float
    serpapi_api_key: str
    oss_region: str
    oss_endpoint: str
    oss_bucket: str
    oss_access_key_id: str
    oss_access_key_secret: str
    browse_max_tries: int = 3
    final_summary_context_length: int = 262144
    final_summary_mode: str = "prefill"
    summary_timeout_sec: float = 90
    context_tokenizer_path: str = ""
    visual_search_max_results: int = 10

    def __post_init__(self):
        if min(self.max_assistant_turns, self.max_attempts, self.browse_max_tries) < 1:
            raise ValueError("Turn, attempt and fetch limits must be positive")
        if self.retry_delay_sec < 0 or not math.isfinite(self.retry_delay_sec):
            raise ValueError("RETRY_DELAY_SEC must be finite and nonnegative")
        if self.summary_timeout_sec <= 0 or not math.isfinite(self.summary_timeout_sec):
            raise ValueError("SUMMARY_TIMEOUT_SEC must be finite and positive")
        if (
            type(self.visual_search_max_results) is not int
            or not 1 <= self.visual_search_max_results <= 25
        ):
            raise ValueError("VISUAL_SEARCH_MAX_RESULTS must be between 1 and 25")
        if self.final_summary_context_length < 0:
            raise ValueError("FINAL_SUMMARY_CONTEXT_LENGTH must be non-negative")
        if self.final_summary_mode not in ("prompt", "prefill"):
            raise ValueError("FINAL_SUMMARY_MODE must be prompt or prefill")
        if self.final_summary_mode == "prefill" and self.provider != "vllm":
            raise ValueError(
                "Final-summary prefill currently requires the vllm Qwen provider"
            )


_DEFAULT_TOOLS = (
    "Search,ScholarSearch,ImageSearch,VisualSearch,ImageRead,ImageZoomIn,LinkReader"
)


def load_config() -> Config:
    provider = os.getenv("MODEL_PROFILE", "vllm").strip().lower()
    if provider != "vllm":
        raise ValueError("This evaluation profile requires MODEL_PROFILE=vllm")
    return Config(
        provider=provider,
        api_base=os.getenv("OPENAI_API_BASE", "http://127.0.0.1:8000/v1"),
        api_key=os.getenv("OPENAI_API_KEY", ""),
        model_name=os.getenv("EVAL_MODEL_NAME", "VGR-Searcher-9B"),
        temperature=float(os.getenv("SAMPLING_TEMPERATURE", "1.0")),
        top_p=float(os.getenv("SAMPLING_TOP_P", "0.95")),
        top_k=int(os.getenv("SAMPLING_TOP_K", "20")),
        min_p=float(os.getenv("SAMPLING_MIN_P", "0.0")),
        presence_penalty=float(os.getenv("SAMPLING_PRESENCE_PENALTY", "1.5")),
        repetition_penalty=float(os.getenv("SAMPLING_REPETITION_PENALTY", "1.0")),
        enable_thinking=os.getenv("ENABLE_THINKING", "1") != "0",
        max_token_length=int(os.getenv("MAX_TOKEN_LENGTH", "262144")),
        max_assistant_turns=int(os.getenv("MAX_ASSISTANT_TURNS", "200")),
        empty_output_retry=int(os.getenv("EMPTY_OUTPUT_RETRY", "3")),
        tool_name_list=[
            name.strip()
            for name in os.getenv("TOOL_NAME_LIST", _DEFAULT_TOOLS).split(",")
            if name.strip()
        ],
        keep_roadmap=os.getenv("KEEP_ROADMAP") == "1",
        continue_from_checkpoint=os.getenv("CONTINUE_EVAL_FROM_CHECKPOINT", "1") == "1",
        example_timeout_sec=int(os.getenv("EXAMPLE_TIMEOUT_SEC", "7200")),
        aux_api_base=os.getenv("AUX_API_BASE", "http://127.0.0.1:8001/v1"),
        aux_api_key=os.getenv("AUX_API_KEY", ""),
        aux_model_name=os.getenv("AUX_MODEL_NAME", "Qwen/Qwen3.6-35B-A3B"),
        max_attempts=int(os.getenv("MAX_ATTEMPTS", "10")),
        retry_delay_sec=float(os.getenv("RETRY_DELAY_SEC", "60")),
        serpapi_api_key=os.getenv("SERPAPI_API_KEY", ""),
        oss_region=os.getenv("OSS_REGION", ""),
        oss_endpoint=os.getenv("OSS_ENDPOINT", ""),
        oss_bucket=os.getenv("OSS_BUCKET", ""),
        oss_access_key_id=os.getenv("OSS_ACCESS_KEY_ID", ""),
        oss_access_key_secret=os.getenv("OSS_ACCESS_KEY_SECRET", ""),
        browse_max_tries=int(os.getenv("BROWSE_MAX_TRIES", "3")),
        final_summary_context_length=int(os.getenv("FINAL_SUMMARY_CONTEXT_LENGTH", "262144")),
        final_summary_mode=os.getenv("FINAL_SUMMARY_MODE", "prefill"),
        summary_timeout_sec=float(os.getenv("SUMMARY_TIMEOUT_SEC", "90")),
        context_tokenizer_path=os.getenv("CONTEXT_TOKENIZER_PATH", "").strip(),
        visual_search_max_results=int(os.getenv("VISUAL_SEARCH_MAX_RESULTS", "10")),
    )

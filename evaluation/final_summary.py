"""Qwen assistant prefix for a final answer near the context limit."""

FINAL_SUMMARY_REASONING = "The context budget is nearly exhausted. I will answer the original question now using the evidence already collected."
FINAL_SUMMARY_CONTENT = "<final_summary>"
FINAL_SUMMARY_SUFFIX = (
    FINAL_SUMMARY_REASONING + "\n</think>\n\n" + FINAL_SUMMARY_CONTENT
)
FINAL_SUMMARY_PREFIX = "<think>\n" + FINAL_SUMMARY_SUFFIX


def prefill_message():
    return {
        "role": "assistant",
        "reasoning_content": FINAL_SUMMARY_REASONING,
        "content": FINAL_SUMMARY_CONTENT,
    }

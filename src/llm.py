"""One place for every LLM call, so the project rules are always applied.

Rules enforced here:
- temperature 0 and seed 42 (same answer every run)
- num_ctx 8192 (Ollama's default context is smaller and silently cuts off long prompts)
- thinking off (qwen3:8b supports think=False; qwen3:4b-instruct never thinks)
- every call logs prompt tokens, output tokens and seconds
"""
from __future__ import annotations

import ollama

NUM_CTX = 8192
SEED = 42
DEV_MODEL = "qwen3:4b-instruct"     # fast, for building and testing prompts
FINAL_MODEL = "qwen3:8b"            # for the real results
# Models that support a thinking switch get think=False. Others get no think argument at all.
THINK_SWITCH = {"qwen3:8b"}


def call(prompt: str, model: str = DEV_MODEL, max_tokens: int = 256, fmt: dict | None = None) -> dict:
    """Send one prompt; return the reply text plus the logged numbers.

    max_tokens caps the reply length (a runaway reply is cut off and will usually be invalid -> wrong).
    fmt is an optional JSON schema for structured output (used in Step 4).
    """
    kwargs = {"think": False} if model in THINK_SWITCH else {}
    r = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0, "seed": SEED, "num_ctx": NUM_CTX, "num_predict": max_tokens},
        format=fmt,
        keep_alive="30m",
        **kwargs,
    )
    prompt_tokens = r.prompt_eval_count or 0
    return {
        "text": r.message.content,
        "prompt_tokens": prompt_tokens,
        "output_tokens": r.eval_count or 0,
        "seconds": round((r.total_duration or 0) / 1e9, 3),
        "load_seconds": round((r.load_duration or 0) / 1e9, 3),
        # If prompt + reply budget doesn't fit, Ollama silently drops the start of the prompt.
        "context_overflow": prompt_tokens + max_tokens > NUM_CTX,
    }


def warm_up(model: str) -> None:
    """Load the model into GPU memory first, so load time isn't counted against the first complaint."""
    call("Reply with OK.", model=model, max_tokens=5)

"""Thin wrapper around the Anthropic API, shared by ask.py, extract.py and eval.py."""
import os
from functools import lru_cache
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")
# The judge should be stronger than the model it grades (see README).
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "claude-opus-5-5")


@lru_cache(maxsize=1)
def get_client():
    return anthropic.Anthropic()


def complete(system, user, max_tokens=2000, effort="low", model=None):
    """Send one request and return the text reply.

    effort="low" keeps these short, well-defined tasks fast and cheap.
    """
    response = get_client().messages.create(
        model=model or MODEL,
        max_tokens=max_tokens,
        system=system,
        output_config={"effort": effort},
        messages=[{"role": "user", "content": user}],
    )
    if response.stop_reason == "refusal":
        return ""
    return "".join(b.text for b in response.content if b.type == "text").strip()

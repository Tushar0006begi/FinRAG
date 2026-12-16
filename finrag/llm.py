"""Optional LLM layer. The system works without it (templated answers). When an Anthropic API key
is present, Claude rewrites the *already computed* facts and retrieved passages into a natural
answer; it is instructed not to introduce any number or rule that is not in the supplied context."""
from __future__ import annotations

import os

SYSTEM = (
    "You are a careful personal-finance assistant. Answer the user's question using ONLY the FACTS "
    "(numbers computed from their bank statement) and the POLICY CONTEXT (passages from reference documents) "
    "provided. Never invent or recompute numbers. Cite policy passages by their [label]. If the context does "
    "not contain the answer, say so. Keep the answer under 150 words. You are not a licensed tax or financial "
    "advisor; mention verifying with official sources when giving tax or insurance rules."
)


def build_prompt(question: str, facts: str, contexts: list[tuple[str, str]]) -> str:
    ctx = "\n".join(f"[{label}] {text}" for label, text in contexts) or "(none)"
    return f"QUESTION:\n{question}\n\nFACTS:\n{facts or '(none)'}\n\nPOLICY CONTEXT:\n{ctx}"


class ClaudeLLM:
    def __init__(self, model: str | None = None, api_key: str | None = None):
        import anthropic  # optional dependency
        self.client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])
        self.model = model or os.environ.get("FINRAG_MODEL", "claude-sonnet-5-5")

    def generate(self, question: str, facts: str, contexts: list[tuple[str, str]]) -> str:
        msg = self.client.messages.create(model=self.model, max_tokens=500, system=SYSTEM,
                                          messages=[{"role": "user", "content": build_prompt(question, facts, contexts)}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()


def default_llm():
    """Return a ClaudeLLM if a key and the SDK are available, else None."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        return ClaudeLLM()
    except Exception:
        return None

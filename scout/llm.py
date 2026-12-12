"""LLM factory + structured-output helper with retry and optional fallback model."""
import os
from langchain.chat_models import init_chat_model

PRIMARY = os.getenv("LLM_MODEL", "anthropic:claude-sonnet-4-5")
FALLBACK = os.getenv("FALLBACK_LLM_MODEL", "")   # e.g. "openai:gpt-4o-mini"


def get_llm(model: str | None = None, temperature: float = 0):
    return init_chat_model(model or PRIMARY, temperature=temperature)


def structured(schema, messages, tries: int = 2):
    """Call LLM -> Pydantic. Retry on malformed output, then try fallback model."""
    models = [PRIMARY] * tries + ([FALLBACK] if FALLBACK else [])
    last = None
    for m in models:
        try:
            out = get_llm(m).with_structured_output(schema).invoke(messages)
            if out is not None:
                return out
        except Exception as e:  # malformed JSON, validation error, transient API error
            last = e
    raise RuntimeError(f"structured output failed for {schema.__name__}: {last}")

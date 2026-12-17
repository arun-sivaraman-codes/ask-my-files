"""THE AI MODEL: one small interface, several providers.

Ollama speaks the same API as OpenAI, so one client covers both.
"""
import base64
from collections.abc import Iterator
from functools import lru_cache

from . import config

MAX_TOKENS = 2000


class LLMError(Exception):
    """The message is shown to the user."""


def enabled() -> bool:
    return config.LLM_PROVIDER != "none"


@lru_cache(maxsize=1)
def _client():
    import os
    if config.LLM_PROVIDER == "anthropic":
        import anthropic
        return anthropic.Anthropic()
    import openai
    if config.LLM_PROVIDER == "ollama":
        return openai.OpenAI(base_url=config.OLLAMA_URL, api_key="ollama", timeout=600, max_retries=0)
    return openai.OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None)


def stream(system: str, messages: list[dict]) -> Iterator[str]:
    """Send a conversation to the model and yield the answer piece by piece."""
    if not enabled():
        raise LLMError("No AI model is set up (LLM_PROVIDER=none).")
    if config.LLM_PROVIDER not in ("ollama", "anthropic", "openai"):
        raise LLMError(f"Unknown LLM_PROVIDER '{config.LLM_PROVIDER}' in .env.")
    if not config.LLM_MODEL:
        raise LLMError("Set LLM_MODEL in .env.")
    try:
        if config.LLM_PROVIDER == "anthropic":
            with _client().messages.stream(model=config.LLM_MODEL, max_tokens=MAX_TOKENS,
                                           system=system, messages=messages) as response:
                yield from response.text_stream
        else:
            response = _client().chat.completions.create(
                model=config.LLM_MODEL, stream=True,
                messages=[{"role": "system", "content": system}, *messages])
            for event in response:
                if event.choices and event.choices[0].delta.content:
                    yield event.choices[0].delta.content
    except Exception as e:
        raise LLMError(_explain(e)) from e


def complete(system: str, prompt: str) -> str:
    return "".join(stream(system, [{"role": "user", "content": prompt}])).strip()


def describe_image(jpeg: bytes) -> str:
    data = base64.b64encode(jpeg).decode()
    if config.LLM_PROVIDER == "anthropic":
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}
    else:
        image = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}
    question = {"type": "text", "text": (
        "Describe this image so that someone can find it with a text search. Say what kind of image it is, "
        "what it shows, and any important names, numbers or labels. For a chart, give the main values and the trend.")}
    text = "".join(stream("You describe images accurately. Never guess at what you can't see.",
                          [{"role": "user", "content": [image, question]}])).strip()
    if not text:
        raise LLMError("The AI model returned no description.")
    return text


def _explain(e: Exception) -> str:
    name = type(e).__name__
    if config.LLM_PROVIDER == "ollama" and name == "APIConnectionError":
        return "Ollama isn't running. Start Ollama, then try again."
    if config.LLM_PROVIDER == "ollama" and name == "NotFoundError":
        return f"The model isn't installed. Run: ollama pull {config.LLM_MODEL}"
    if name == "AuthenticationError" or "api_key" in str(e):
        return "The API key is missing or wrong. Check your .env file."
    return f"The AI model gave an error: {e}"

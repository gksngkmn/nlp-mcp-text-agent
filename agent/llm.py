"""LLM providers and automatic fallback (owner: Person 1).

The agent can use several LLMs through their OpenAI-compatible endpoints. Providers are listed in .env
in fallback order (LLM_PROVIDERS=groq,gemini,ollama). If the active provider hits its rate limit, fails or
cannot be reached, the router switches to the next one and the agent continues from the same state.
The provider can also be chosen at start (python main.py --llm gemini) or in the terminal (llm gemini).
"""

import os
import time
from dataclasses import dataclass

from openai import APIConnectionError, APIStatusError, OpenAI

# Built-in presets; every value can be overridden in .env with <NAME>_BASE_URL / <NAME>_MODEL / <NAME>_API_KEY.
PRESETS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "model": "openai/gpt-oss-120b", "needs_key": True},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "model": "gemini-3.8-flash", "needs_key": True},
    "ollama": {"base_url": "http://localhost:11434/v1", "model": "qwen3:4b", "needs_key": False},
}


class LLMError(Exception):
    """No configured provider could answer."""


@dataclass
class Provider:
    name: str
    model: str
    client: OpenAI

    @property
    def label(self) -> str:
        return f"{self.name}:{self.model}"


def load_providers() -> list[Provider]:
    """Read LLM_PROVIDERS from the environment and build a client for each provider that is configured."""
    names = [n.strip().lower() for n in os.getenv("LLM_PROVIDERS", "groq,gemini,ollama").split(",") if n.strip()]
    providers = []
    for name in names:
        preset = PRESETS.get(name, {"base_url": None, "model": None, "needs_key": True})
        prefix = name.upper()
        base_url = os.getenv(f"{prefix}_BASE_URL") or preset["base_url"]
        model = os.getenv(f"{prefix}_MODEL") or preset["model"]
        key = os.getenv(f"{prefix}_API_KEY")
        if not base_url or not model or (preset["needs_key"] and not key):
            continue  # not configured (e.g. no API key yet): skip it
        client = OpenAI(base_url=base_url, api_key=key or "none", max_retries=0, timeout=120)
        providers.append(Provider(name, model, client))
    return providers


class LLMRouter:
    """Sends chat requests to the active provider and falls back to the next one when it fails."""

    def __init__(self, providers: list[Provider], log=print):
        if not providers:
            raise LLMError(
                "No LLM is configured. Copy .env.example to .env and set at least one key "
                "(GROQ_API_KEY or GEMINI_API_KEY), or run Ollama locally."
            )
        self.providers = providers
        self.active = 0
        self.log = log

    @property
    def current(self) -> Provider:
        return self.providers[self.active]

    def names(self) -> list[str]:
        return [p.name for p in self.providers]

    def use(self, name: str) -> bool:
        """Make the named provider the active one. Returns False if it is not configured."""
        for i, p in enumerate(self.providers):
            if p.name == name.lower():
                self.active = i
                return True
        return False

    def chat(self, messages: list[dict], tools: list[dict] | None = None):
        """Return (response, provider). Tries the active provider first, then the others in order."""
        errors = []
        order = list(range(self.active, len(self.providers))) + list(range(self.active))
        for n, i in enumerate(order):
            provider = self.providers[i]
            if n > 0:
                self.log(f"switching LLM to {provider.label}")
            try:
                response = self._call(provider, messages, tools)
            except _ProviderFailed as exc:
                self.log(f"{provider.label} failed: {exc}")
                errors.append(f"{provider.name}: {exc}")
                continue
            self.active = i  # stay on the provider that worked
            return response, provider
        raise LLMError("All LLMs failed. " + " | ".join(errors))

    def _call(self, provider: Provider, messages: list[dict], tools: list[dict] | None):
        kwargs = {"model": provider.model, "messages": prepare(messages, provider), "temperature": 0}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        for attempt in range(1, 3):
            try:
                return provider.client.chat.completions.create(**kwargs)
            except APIStatusError as exc:
                if exc.status_code == 429 and attempt < 2:  # rate limit: wait once, then fall back
                    wait = min(retry_after(exc) or 3, 10)
                    self.log(f"{provider.label} rate limited, waiting {wait:.0f}s")
                    time.sleep(wait)
                    continue
                if exc.status_code == 400 and tools and attempt < 2:
                    # Some providers reject a malformed tool call produced by the model ("tool_use_failed").
                    self.log(f"{provider.label} produced an invalid tool call, retrying")
                    continue
                raise _ProviderFailed(f"HTTP {exc.status_code}: {short(exc.message)}") from exc
            except APIConnectionError as exc:
                raise _ProviderFailed("cannot connect (check the URL, internet, or that Ollama is running)") from exc
        raise _ProviderFailed("too many retries")


class _ProviderFailed(Exception):
    pass


def prepare(messages: list[dict], provider: Provider) -> list[dict]:
    """Adapt the shared history to one provider.

    Gemini attaches a "thought signature" to its tool calls (extra_content) and needs it sent back.
    Other providers do not know this field, so it is removed for them. This keeps the same history
    usable when the router falls back from one provider to another in the middle of a task.
    """
    if provider.name == "gemini":
        return messages
    out = []
    for m in messages:
        if m.get("tool_calls"):
            m = {**m, "tool_calls": [{k: v for k, v in c.items() if k != "extra_content"} for c in m["tool_calls"]]}
        out.append(m)
    return out


def retry_after(exc: APIStatusError) -> float | None:
    try:
        return float(exc.response.headers.get("retry-after"))
    except (TypeError, ValueError, AttributeError):
        return None


def short(text, limit: int = 200) -> str:
    text = str(text).replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."

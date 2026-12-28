"""Adapters for the analyst LLM: Anthropic, or any server that speaks the OpenAI chat API."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from . import ReconError


@dataclass
class Turn:
    text: str
    calls: list[tuple[str, str, dict | None]] = field(default_factory=list)  # (id, tool, arguments)
    tokens: int = 0


class AnthropicAnalyst:
    def __init__(self, model: str, base_url: str | None = None, effort: str | None = None, fallback: bool = False):
        try:
            import anthropic
        except ImportError:
            raise ReconError("run: pip install 'weightrecon[anthropic]'") from None
        self.sdk = anthropic
        self.client = anthropic.Anthropic(**({"base_url": base_url} if base_url else {}))
        self.model, self.messages = model, []
        self.extra: dict = {"output_config": {"effort": effort}} if effort else {}
        if fallback:
            self.extra.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_results(self, results: list[tuple[str, str, bool]], note: str = "") -> None:
        content = [{"type": "tool_result", "tool_use_id": i, "content": t, "is_error": e} for i, t, e in results]
        if note:
            content.append({"type": "text", "text": note})
        self.messages.append({"role": "user", "content": content})

    def ask(self, system: str, tools: list[dict], allow_tools: bool = True) -> Turn:
        tokens, text = 0, []
        while True:
            try:
                with self.client.beta.messages.stream(
                        model=self.model, max_tokens=32000, system=system, tools=tools, messages=self.messages,
                        cache_control={"type": "ephemeral"},
                        tool_choice={"type": "auto" if allow_tools else "none"}, **self.extra) as stream:
                    reply = stream.get_final_message()
            except self.sdk.APIStatusError as e:
                raise ReconError(f"analyst API error {e.status_code}: {e.message}") from None
            except self.sdk.APIConnectionError as e:
                raise ReconError(f"could not reach the analyst API: {e}") from None
            except (self.sdk.AnthropicError, TypeError) as e:  # the SDK raises TypeError when it has no credentials
                raise ReconError(f"analyst client error: {e}") from None
            # Sent back unchanged: the API checks earlier thinking blocks against this history.
            self.messages.append({"role": "assistant", "content": reply.content})
            tokens += reply.usage.input_tokens + reply.usage.output_tokens
            tokens += (reply.usage.cache_read_input_tokens or 0) + (reply.usage.cache_creation_input_tokens or 0)
            text += [b.text for b in reply.content if b.type == "text"]
            if reply.stop_reason != "pause_turn":
                break
        if reply.stop_reason not in ("tool_use", "end_turn", "stop_sequence"):
            raise ReconError(f"the analyst stopped early: {reply.stop_reason}")
        calls = [(b.id, b.name, b.input) for b in reply.content if b.type == "tool_use"]
        return Turn("\n".join(text), calls if reply.stop_reason == "tool_use" else [], tokens)


class OpenAICompatibleAnalyst:
    """Works with OpenAI and with local servers such as Ollama, vLLM, LM Studio and llama.cpp."""

    def __init__(self, model: str, base_url: str | None = None, effort: str | None = None):
        self.url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.key = os.environ.get("OPENAI_API_KEY")
        self.model, self.effort, self.messages = model, effort, []

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_results(self, results: list[tuple[str, str, bool]], note: str = "") -> None:
        self.messages += [{"role": "tool", "tool_call_id": i, "content": t} for i, t, _ in results]
        if note:
            self.add_user(note)

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json", "User-Agent": "weightrecon"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        for attempt in range(4):
            try:
                req = urllib.request.Request(f"{self.url}/chat/completions", json.dumps(body).encode(), headers)
                with urllib.request.urlopen(req, timeout=1200) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if attempt == 3 or e.code not in (408, 429, 500, 502, 503, 504):
                    raise ReconError(f"analyst API error {e.code}: {e.read(500).decode('utf-8', 'replace')}") from None
            except (urllib.error.URLError, OSError) as e:
                if attempt == 3:
                    raise ReconError(f"could not reach {self.url}: {getattr(e, 'reason', e)}") from None
            except ValueError:
                raise ReconError(f"{self.url} did not return JSON; is --base-url right (it usually ends in /v1)?") from None
            time.sleep(2**attempt)
        raise AssertionError("unreachable")

    def ask(self, system: str, tools: list[dict], allow_tools: bool = True) -> Turn:
        body = {"model": self.model, "messages": [{"role": "system", "content": system}, *self.messages],
                "tools": [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                            "parameters": t["input_schema"]}} for t in tools],
                "tool_choice": "auto" if allow_tools else "none"}
        if self.effort:
            body["reasoning_effort"] = self.effort
        data = self._post(body)
        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError):
            raise ReconError(f"unexpected reply from the analyst: {str(data)[:300]}") from None
        if choice.get("finish_reason") in ("length", "content_filter"):
            raise ReconError(f"the analyst stopped early: {choice['finish_reason']}")
        raw = (message.get("tool_calls") or []) if allow_tools else []
        # Keep the message whole, since some servers need their extra fields sent back.
        self.messages.append(message)
        calls = []
        for c in raw:
            args = c["function"].get("arguments") or "{}"
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except ValueError:
                args = None  # reported to the analyst as an error, so it can retry
            calls.append((c.get("id") or c["function"]["name"], c["function"]["name"], args))
        return Turn(message.get("content") or "", calls, (data.get("usage") or {}).get("total_tokens") or 0)

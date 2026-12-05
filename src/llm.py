"""External llama-server SSE client with Qwen3 enable_thinking=False and cooperative cancel."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import AsyncIterator

import httpx

DEFAULT_LLAMA_URL = os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8080")


@dataclass(frozen=True, slots=True)
class TokenEvent:
    token: str
    is_first: bool
    ttft_ms: float | None = None


class LlamaServerClient:
    """Streams chat completions from an external llama.cpp server."""

    def __init__(
        self,
        base_url: str = DEFAULT_LLAMA_URL,
        model: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model or os.getenv("LLAMA_MODEL", "Qwen3-4B-Q4_K_M")
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout_s)

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        cancel_check=None,
    ) -> AsyncIterator[TokenEvent]:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "presence_penalty": 1.5,
            "max_tokens": 128,
            "reasoning_budget": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.perf_counter()
        first_seen = False

        async with self._client.stream("POST", "/v1/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            try:
                async for line in resp.aiter_lines():
                    if cancel_check is not None and cancel_check():
                        await resp.aclose()
                        return
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        ttft = None
                        is_first = False
                        if not first_seen:
                            first_seen = True
                            is_first = True
                            ttft = (time.perf_counter() - t0) * 1000.0
                        yield TokenEvent(token=content, is_first=is_first, ttft_ms=ttft)
            finally:
                await resp.aclose()

    async def close(self) -> None:
        await self._client.aclose()

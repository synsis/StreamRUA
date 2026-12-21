"""Genuine incremental SSE streaming client for OpenAI-compatible InferHub endpoints.

Supports DeepSeek-V4.1-Flash-1214, GLM-5.3-Flash, Kimi-K3.1, and any OpenAI-compat VLM.
Always bypasses proxy env vars for direct server access when `bypass_proxy=True`,
tracks exact monotonic StreamTiming, and cleanly closes the underlying HTTP socket
immediately when the consumer cancels the stream mid-flight (`aclose()`).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import threading
import time
import urllib.request
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

from ..types import Frame
from .base import Message, StreamTiming


def _load_api_key(api_key: str | None, key_file: str | None) -> str:
    if api_key:
        return api_key.strip()
    env_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("INFERHUB_API_KEY") or ""
    if env_key.strip():
        return env_key.strip()
    if key_file and Path(key_file).is_file():
        return Path(key_file).read_text(encoding="utf-8").strip()
    return ""


def _normalize_chat_url(base_url: str) -> str:
    u = base_url.rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    if u.endswith("/v1"):
        return f"{u}/chat/completions"
    return f"{u}/v1/chat/completions"


def _build_messages(messages: list[Message], images: Sequence[Frame]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    has_msg_images = any(bool(m.images) for m in messages)
    last_user_idx = max((i for i, m in enumerate(messages) if m.role == "user"), default=-1)
    for i, m in enumerate(messages):
        if m.images:
            parts: list[dict[str, Any]] = [{"type": "text", "text": m.content}]
            for png in m.images:
                b64 = base64.b64encode(png).decode("ascii")
                parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
            out.append({"role": m.role, "content": parts})
        elif (not has_msg_images) and i == last_user_idx and images:
            parts = [{"type": "text", "text": m.content}]
            for frame in images:
                av_b64 = base64.b64encode(frame.agentview_png).decode("ascii")
                parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{av_b64}"}})
                if frame.wrist_png:
                    wr_b64 = base64.b64encode(frame.wrist_png).decode("ascii")
                    parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{wr_b64}"}})
                for extra_png in frame.extra_pngs:
                    ex_b64 = base64.b64encode(extra_png).decode("ascii")
                    parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{ex_b64}"}})
            out.append({"role": m.role, "content": parts})
        else:
            out.append({"role": m.role, "content": m.content})
    return out


class InferHubStreamProvider:
    """Async incremental SSE provider over stdlib urllib + direct ProxyHandler({})."""

    def __init__(
        self,
        *,
        model: str = "deepseek-v41-flash-1214",
        base_url: str | None = None,
        api_key: str | None = None,
        key_file: str | None = None,
        thinking_mode: str = "off",  # "off" | "low" | "high" | "default"
        temperature: float = 0.0,
        timeout_s: float = 60.0,
        bypass_proxy: bool = True,
    ) -> None:
        resolved_url = base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        self.model = model
        self.url = _normalize_chat_url(resolved_url)
        self.api_key = _load_api_key(api_key, key_file or os.environ.get("OPENAI_API_KEY_FILE"))
        self.thinking_mode = thinking_mode
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.bypass_proxy = bypass_proxy
        self.name = f"inferhub:{model}:{thinking_mode}"
        self.timing = StreamTiming()

    def build_payload(
        self,
        messages: list[Message],
        images: Sequence[Frame],
        max_tokens: int,
        thinking_mode: str | None = None,
    ) -> dict[str, Any]:
        mode = (thinking_mode or self.thinking_mode or "off").lower()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _build_messages(messages, images),
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "stream": True,
        }
        if mode == "off":
            payload["chat_template_kwargs"] = {"thinking": False}
        elif mode in ("low", "high"):
            payload["reasoning_effort"] = mode
        return payload

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        max_tokens: int = 512,
        thinking_mode: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield incremental content delta chunks as SSE events arrive."""
        timing = StreamTiming(request_start=time.monotonic())
        self.timing = timing
        payload = self.build_payload(messages, images, max_tokens, thinking_mode=thinking_mode)
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        cancel_ev = threading.Event()
        resp_holder: list[Any] = []

        def worker() -> None:
            opener = (
                urllib.request.build_opener(urllib.request.ProxyHandler({}))
                if self.bypass_proxy
                else urllib.request.build_opener()
            )
            req = urllib.request.Request(
                self.url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            resp = None
            try:
                resp = opener.open(req, timeout=self.timeout_s)
                resp_holder.append(resp)
                timing.headers_at = time.monotonic()
                for raw in resp:
                    if cancel_ev.is_set():
                        timing.cancelled = True
                        break
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    rc = delta.get("reasoning_content") or ""
                    c = delta.get("content") or ""
                    now = time.monotonic()
                    if rc or c:
                        timing.chunks += 1
                        if timing.first_token_at is None:
                            timing.first_token_at = now
                    if rc:
                        timing.reasoning_chars += len(rc)
                    if c:
                        if timing.first_content_at is None:
                            timing.first_content_at = now
                        timing.content_chars += len(c)
                        loop.call_soon_threadsafe(q.put_nowait, ("chunk", c))
                timing.done_at = time.monotonic()
                loop.call_soon_threadsafe(q.put_nowait, ("done", None))
            except Exception as exc:
                if not cancel_ev.is_set():
                    loop.call_soon_threadsafe(q.put_nowait, ("err", exc))
                else:
                    timing.cancelled = True
                    loop.call_soon_threadsafe(q.put_nowait, ("done", None))
            finally:
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        try:
            while True:
                kind, val = await q.get()
                if kind == "chunk":
                    yield val
                elif kind == "done":
                    return
                elif kind == "err":
                    raise val
        finally:
            cancel_ev.set()
            if resp_holder:
                try:
                    resp_holder[0].close()
                except Exception:
                    pass

    async def chat_once(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        max_tokens: int = 128,
        thinking_mode: str | None = "off",
    ) -> str:
        """Non-streaming helper for fast typed decider calls."""
        parts: list[str] = []
        async for ch in self.stream(messages, images=images, max_tokens=max_tokens, thinking_mode=thinking_mode):
            parts.append(ch)
        return "".join(parts).strip()

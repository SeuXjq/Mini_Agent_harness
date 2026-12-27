"""Step 1 & 2 核心：直接用 httpx 走 OpenAI 兼容协议 + 手写 SSE 解析 + 流式 tool_calls 拼接。"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from config import LLMConfig


@dataclass
class StreamResult:
    text: str
    reasoning: str
    usage: dict[str, Any] | None
    finish_reason: str | None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


async def parse_sse(chunks: AsyncIterator[str]) -> AsyncIterator[str]:
    """把网络分片流重新按 SSE 事件边界（空行 \\n\\n）拼装，逐个 yield data 字段。"""
    buffer = ""
    async for piece in chunks:
        buffer += piece.replace("\r\n", "\n")

        while "\n\n" in buffer:
            raw_event, buffer = buffer.split("\n\n", 1)
            data_lines: list[str] = []
            for line in raw_event.split("\n"):
                if line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
            if data_lines:
                yield "\n".join(data_lines)


def _merge_tool_call_deltas(
    acc: dict[int, dict[str, Any]],
    deltas: list[dict[str, Any]],
) -> None:
    """流式模式下 tool_calls 也是按 index 切片到达的，需要把 arguments 片段逐片拼完整。"""
    for item in deltas:
        idx = int(item.get("index", 0))
        entry = acc.setdefault(
            idx,
            {
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            },
        )
        if item.get("id"):
            entry["id"] = item["id"]
        if item.get("type"):
            entry["type"] = item["type"]

        fn = item.get("function") or {}
        if fn.get("name"):
            entry["function"]["name"] += fn["name"]
        if fn.get("arguments"):
            entry["function"]["arguments"] += fn["arguments"]


async def stream_chat(
    cfg: LLMConfig,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    include_usage: bool = True,
    on_text: Any = None,
    on_reasoning: Any = None,
) -> StreamResult:
    """发起一次流式 /chat/completions 请求，支持正文、思考过程与 tool_calls。"""
    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": messages,
        "stream": True,
    }
    if tools:
        payload["tools"] = tools
    if include_usage:
        payload["stream_options"] = {"include_usage": True}

    headers = {
        "content-type": "application/json",
        "authorization": f"Bearer {cfg.api_key}",
    }

    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_call_acc: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None

    timeout = httpx.Timeout(connect=15.0, read=120.0, write=15.0, pool=15.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream(
            "POST",
            f"{cfg.base_url}/chat/completions",
            headers=headers,
            json=payload,
        ) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                raise RuntimeError(f"LLM HTTP {resp.status_code}: {body[:500]}")

            async for data in parse_sse(resp.aiter_text()):
                if data == "[DONE]":
                    break

                chunk = json.loads(data)

                if chunk.get("usage"):
                    usage = chunk["usage"]

                choices = chunk.get("choices") or []
                if not choices:
                    continue

                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]

                delta = choice.get("delta") or {}

                reasoning = delta.get("reasoning_content")
                if reasoning:
                    reasoning_parts.append(reasoning)
                    if on_reasoning:
                        on_reasoning(reasoning)

                content = delta.get("content")
                if content:
                    text_parts.append(content)
                    if on_text:
                        on_text(content)

                if delta.get("tool_calls"):
                    _merge_tool_call_deltas(tool_call_acc, delta["tool_calls"])

    tool_calls = [tool_call_acc[idx] for idx in sorted(tool_call_acc)]
    return StreamResult(
        text="".join(text_parts),
        reasoning="".join(reasoning_parts),
        usage=usage,
        finish_reason=finish_reason,
        tool_calls=tool_calls,
    )

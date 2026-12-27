"""Step 2 工具定义与安全执行层：工具出错一律返回 error 字符串，绝不抛异常打断循环。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[[dict[str, Any]], Awaitable[str]]


async def _get_current_time(_args: dict[str, Any]) -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


async def _sleep_ms(args: dict[str, Any]) -> str:
    ms = int(args["ms"])
    if ms < 0 or ms > 10000:
        return f"error: ms 必须在 0~10000 之间，当前收到 {ms}"
    await asyncio.sleep(ms / 1000)
    return f"slept {ms}ms"


async def _calc_ctr(args: dict[str, Any]) -> str:
    clicks = float(args["clicks"])
    impressions = float(args["impressions"])
    if impressions <= 0:
        return f"error: impressions 必须大于 0，当前收到 {impressions}（请检查是否把参数填反或漏填）"
    if clicks < 0 or clicks > impressions:
        return f"error: clicks ({clicks}) 必须在 0 到 impressions ({impressions}) 之间"
    ctr = clicks / impressions
    return f"CTR = {ctr:.4%} ({clicks:.0f}/{impressions:.0f})"


BUILTIN_TOOLS: list[Tool] = [
    Tool(
        name="get_current_time",
        description="获取当前本地时间，返回 ISO 8601 字符串",
        parameters={"type": "object", "properties": {}, "required": []},
        run=_get_current_time,
    ),
    Tool(
        name="sleep_ms",
        description="等待指定毫秒数后返回，用于观察多个工具是否并行执行（允许范围 0~10000）",
        parameters={
            "type": "object",
            "properties": {
                "ms": {"type": "integer", "description": "要等待的毫秒数（0~10000）"},
            },
            "required": ["ms"],
        },
        run=_sleep_ms,
    ),
    Tool(
        name="calc_ctr",
        description="计算推荐实验的点击率 CTR = clicks / impressions",
        parameters={
            "type": "object",
            "properties": {
                "clicks": {"type": "number", "description": "点击次数"},
                "impressions": {"type": "number", "description": "曝光次数（必须 > 0）"},
            },
            "required": ["clicks", "impressions"],
        },
        run=_calc_ctr,
    ),
]


def to_wire_tools(tools: list[Tool]) -> list[dict[str, Any]]:
    """转成 OpenAI Chat Completions 协议要求的 tools 字段格式。"""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in tools
    ]


async def execute_tool(tools_by_name: dict[str, Tool], call: dict[str, Any]) -> str:
    """安全执行单个 tool_call：任何错误都转成字符串返回给模型，让模型下一轮自我修正。"""
    fn = call.get("function") or {}
    name = str(fn.get("name", ""))
    raw_args = str(fn.get("arguments", ""))

    tool = tools_by_name.get(name)
    if tool is None:
        available = ", ".join(tools_by_name) or "(none)"
        return f'error: unknown tool "{name}"; available: {available}'

    text = raw_args.strip() or "{}"
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return f"error: tool {name}: arguments is not valid JSON: {raw_args}"

    if not isinstance(parsed, dict):
        return f"error: tool {name}: arguments must be a JSON object"

    for req_key in tool.parameters.get("required", []):
        if req_key not in parsed:
            return f"error: tool {name}: missing required parameter '{req_key}'"

    try:
        return await tool.run(parsed)
    except Exception as exc:
        return f"error: tool {name} failed: {exc}"

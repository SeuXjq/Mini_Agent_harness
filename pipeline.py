"""Step 4 工具治理管线（Pipeline）：查找 -> 解析 JSON -> 校验必填项 -> 串行人工审批 -> 超时执行。"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from tools import Tool, to_wire_tools


@dataclass
class ToolCallContext:
    name: str
    raw_args: str
    tool: Tool | None = None
    args: dict[str, Any] | None = None
    output: str | None = None


ToolStep = Callable[[ToolCallContext], Awaitable[None]]


async def run_pipeline(steps: list[ToolStep], ctx: ToolCallContext) -> str:
    """按顺序执行管线中的每个步骤；任意一步写入 ctx.output 即短路返回。"""
    for step in steps:
        await step(ctx)
        if ctx.output is not None:
            return ctx.output
    return ctx.output or ""


def lookup_step(by_name: dict[str, Tool]) -> ToolStep:
    async def step(ctx: ToolCallContext) -> None:
        tool = by_name.get(ctx.name)
        if tool is None:
            available = ", ".join(by_name) or "(none)"
            ctx.output = f'error: unknown tool "{ctx.name}"; available: {available}'
            return
        ctx.tool = tool

    return step


def parse_step() -> ToolStep:
    async def step(ctx: ToolCallContext) -> None:
        text = ctx.raw_args.strip() or "{}"
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            ctx.output = f"error: tool {ctx.name}: arguments is not valid JSON: {ctx.raw_args}"
            return
        if not isinstance(parsed, dict):
            ctx.output = f"error: tool {ctx.name}: arguments must be a JSON object"
            return
        ctx.args = parsed

    return step


def validate_step() -> ToolStep:
    async def step(ctx: ToolCallContext) -> None:
        assert ctx.tool is not None and ctx.args is not None
        for req_key in ctx.tool.parameters.get("required", []):
            if req_key not in ctx.args:
                ctx.output = f"error: tool {ctx.name}: missing required parameter '{req_key}'"
                return

    return step


def approval_step(*, auto_approve: bool, lock: asyncio.Lock) -> ToolStep:
    """审批阀门：用 asyncio.Lock 保证并行工具调用时，终端审批弹窗一个接一个问，不会打架。"""

    async def step(ctx: ToolCallContext) -> None:
        if auto_approve:
            return
        async with lock:
            prompt = f"\n[approve] 模型请求调用工具 {ctx.name}({ctx.raw_args or '{}'})，允许吗？[y/N]: "
            sys.stderr.write(prompt)
            sys.stderr.flush()
            answer = (await asyncio.to_thread(input)).strip().lower()
            if answer not in {"y", "yes"}:
                ctx.output = f"error: user denied execution of tool '{ctx.name}'"

    return step


def timeout_exec_step(timeout_ms: int) -> ToolStep:
    """超时保护：工具跑超指定毫秒数直接返回超时错误字符串，不阻塞整个 Agent。"""

    async def step(ctx: ToolCallContext) -> None:
        assert ctx.tool is not None and ctx.args is not None
        try:
            ctx.output = await asyncio.wait_for(
                ctx.tool.run(ctx.args),
                timeout=timeout_ms / 1000,
            )
        except asyncio.TimeoutError:
            ctx.output = f"error: tool '{ctx.name}' timed out after {timeout_ms}ms"
        except Exception as exc:
            ctx.output = f"error: tool '{ctx.name}' failed: {exc}"

    return step


class ToolRegistry:
    """工具注册表：防重名注册 + 通过 Pipeline 代理执行。"""

    def __init__(
        self,
        tools: list[Tool] | None = None,
        *,
        auto_approve: bool = False,
        timeout_ms: int = 5000,
    ) -> None:
        self._by_name: dict[str, Tool] = {}
        self.auto_approve = auto_approve
        self.timeout_ms = timeout_ms
        self._approval_lock = asyncio.Lock()

        for t in tools or []:
            self.register(t)

        self._steps: list[ToolStep] = [
            lookup_step(self._by_name),
            parse_step(),
            validate_step(),
            approval_step(auto_approve=auto_approve, lock=self._approval_lock),
            timeout_exec_step(timeout_ms),
        ]

    def register(self, tool: Tool) -> None:
        if tool.name in self._by_name:
            raise ValueError(f"duplicate tool: {tool.name}")
        self._by_name[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._by_name.keys())

    def tools(self) -> list[Tool]:
        return list(self._by_name.values())

    def wire_tools(self) -> list[dict[str, Any]]:
        return to_wire_tools(self.tools())

    async def execute(self, call: dict[str, Any]) -> str:
        fn = call.get("function") or {}
        ctx = ToolCallContext(
            name=str(fn.get("name", "")),
            raw_args=str(fn.get("arguments", "")),
        )
        return await run_pipeline(self._steps, ctx)

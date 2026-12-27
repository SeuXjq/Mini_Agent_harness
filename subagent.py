"""Step 5 核心：Subagent 本质就是一个普通 Tool，其 run() 内部启动一个上下文隔离的独立 Agent Loop。"""

from __future__ import annotations

import asyncio
import sys
from typing import Any

from config import LLMConfig
from llm import stream_chat
from pipeline import ToolRegistry
from session import append_event, create_session, derive_messages, read_events
from tools import Tool

SUBAGENT_TOOL_NAME = "subagent"


async def _run_isolated_child_loop(
    cfg: LLMConfig,
    child_system_prompt: str,
    child_registry: ToolRegistry,
    prompt: str,
    *,
    description: str,
    depth: int,
    max_depth: int,
    max_rounds: int,
) -> str:
    """在全新 session 与独立上下文里跑一个静默子 Agent Loop，只返回最终文本结果。"""
    child_session = create_session()
    append_event(child_session, {"type": "user_message", "content": prompt})

    sys.stderr.write(
        f"\n[subagent depth={depth}/{max_depth}] 启动: {description} | "
        f"独立 session={child_session.session_id}\n"
    )
    sys.stderr.flush()

    wire_tools = child_registry.wire_tools()
    for round_idx in range(1, max_rounds + 1):
        messages = derive_messages(read_events(child_session), child_system_prompt)
        # 子 agent 不把中间思考和过程刷到主终端（相当于文章里的 SWALLOW_SINK）
        result = await stream_chat(cfg, messages, tools=wire_tools)

        append_event(
            child_session,
            {
                "type": "assistant_message",
                "content": result.text or "",
                "toolCalls": result.tool_calls,
            },
        )

        if not result.tool_calls:
            preview = result.text.replace("\n", " ")[:80]
            sys.stderr.write(
                f"[subagent depth={depth}/{max_depth}] 完成: {description} "
                f"(rounds={round_idx}, session={child_session.session_id}) -> {preview}\n"
            )
            sys.stderr.flush()
            return result.text

        outputs = await asyncio.gather(
            *(child_registry.execute(call) for call in result.tool_calls)
        )
        for call, output in zip(result.tool_calls, outputs):
            fn = call["function"]
            sys.stderr.write(
                f"  [subagent tool] {fn['name']}({fn['arguments']}) -> {output}\n"
            )
            append_event(
                child_session,
                {
                    "type": "tool_result",
                    "toolCallId": call["id"],
                    "name": fn["name"],
                    "output": output,
                },
            )
        sys.stderr.flush()

    append_event(child_session, {"type": "max_rounds_reached", "maxRounds": max_rounds})
    return f"error: subagent reached max_rounds={max_rounds} without final answer"


def create_subagent_tool(
    cfg: LLMConfig,
    base_tools: list[Tool],
    child_system_prompt: str,
    *,
    depth: int = 0,
    max_depth: int = 1,
    child_max_rounds: int = 5,
    tool_timeout_ms: int = 5000,
) -> Tool:
    """创建一个 subagent 工具；通过 depth/max_depth 和剔除自身来结构性防止无限递归。"""

    async def _run(args: dict[str, Any]) -> str:
        next_depth = depth + 1
        if next_depth > max_depth:
            return f"error: subagent max depth ({max_depth}) reached"

        description = str(args.get("description", "子任务"))
        prompt = str(args["prompt"])

        # 子 Agent 继承基础工具，但剔除 subagent 自己（当到达最大深度时），且工具调用免人工审批
        child_tools = [t for t in base_tools if t.name != SUBAGENT_TOOL_NAME]
        child_registry = ToolRegistry(
            child_tools,
            auto_approve=True,
            timeout_ms=tool_timeout_ms,
        )

        return await _run_isolated_child_loop(
            cfg,
            child_system_prompt,
            child_registry,
            prompt,
            description=description,
            depth=next_depth,
            max_depth=max_depth,
            max_rounds=child_max_rounds,
        )

    return Tool(
        name=SUBAGENT_TOOL_NAME,
        description=(
            "把一个自包含的子任务委派给子 agent（拥有独立上下文和独立 session），"
            "适合卸载独立调研、多步工具计算或分析，避免中间步骤污染主对话上下文。"
            "子 agent 看不到主对话历史，因此 prompt 必须包含它所需的全部信息，且只返回最终结果。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "被委派任务的简短描述（3-8 个字，仅用于终端留痕）",
                },
                "prompt": {
                    "type": "string",
                    "description": "交给子 agent 的完整、自包含任务说明（它看不到主对话历史）",
                },
            },
            "required": ["description", "prompt"],
        },
        run=_run,
    )

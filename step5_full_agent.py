"""Step 5 完整版 Agent Harness：整合流式对话 + 并行 Loop + JSONL 持久化 + 审批/超时 + 压缩 + MCP + Subagent。

用法：
  1) 观察 MCP 原始 JSON-RPC 握手与调用（推荐加 --trace-mcp）：
     python3 step5_full_agent.py --yes --trace-mcp "调用 mcp__demo__echo，text 填 hello_mcp，然后只回复工具返回值"
  2) 测试 MCP 自报错误（boom）：
     python3 step5_full_agent.py --yes --trace-mcp "调用 mcp__demo__boom 工具，并告诉我发生了什么"
  3) 测试 Subagent 委派与上下文隔离：
     python3 step5_full_agent.py --yes "请调用 subagent 工具，把任务「查一下当前时间，并计算 clicks=450, impressions=10000 的 CTR，最后只返回一句话汇总」委派出去，然后把子 agent 的结论告诉我"
  4) 全功能交互 REPL：
     python3 step5_full_agent.py --yes --repl
"""

from __future__ import annotations

import asyncio
import signal
import sys
import time
from pathlib import Path

from compaction import estimate_messages_tokens, maybe_compact
from config import LLMConfig, load_config
from llm import StreamResult, stream_chat
from mcp_client import load_mcp_servers
from pipeline import ToolRegistry
from session import (
    Session,
    append_event,
    create_session,
    derive_messages,
    read_events,
    restore_session,
)
from subagent import create_subagent_tool
from tools import BUILTIN_TOOLS

BASE_SYSTEM_PROMPT = "You are a helpful assistant. Use available tools when needed."


async def run_agent_loop(
    cfg: LLMConfig,
    session: Session,
    registry: ToolRegistry,
    system_prompt: str,
    *,
    max_rounds: int = 5,
) -> str:
    wire_tools = registry.wire_tools()

    for round_idx in range(1, max_rounds + 1):
        messages = derive_messages(read_events(session), system_prompt)
        est = estimate_messages_tokens(messages)
        sys.stderr.write(
            f"\n[round {round_idx}/{max_rounds}] (derived {len(messages)} msgs, ~{est} tokens)\n"
        )
        sys.stderr.flush()

        printed_reasoning = False
        printed_content = False

        def on_reasoning(piece: str) -> None:
            nonlocal printed_reasoning
            if not printed_reasoning:
                sys.stderr.write("[思考] ")
                printed_reasoning = True
            sys.stderr.write(piece)
            sys.stderr.flush()

        def on_text(piece: str) -> None:
            nonlocal printed_content
            if printed_reasoning and not printed_content:
                sys.stderr.write("\n")
                sys.stderr.flush()
            printed_content = True
            sys.stdout.write(piece)
            sys.stdout.flush()

        result: StreamResult = await stream_chat(
            cfg,
            messages,
            tools=wire_tools,
            on_text=on_text,
            on_reasoning=on_reasoning,
        )
        if printed_content:
            sys.stdout.write("\n")
            sys.stdout.flush()
        elif printed_reasoning:
            sys.stderr.write("\n")
            sys.stderr.flush()

        append_event(
            session,
            {
                "type": "assistant_message",
                "content": result.text or "",
                "toolCalls": result.tool_calls,
            },
        )

        if not result.tool_calls:
            sys.stderr.write(
                f"[done] rounds={round_idx} | usage={result.usage} | finish_reason={result.finish_reason}\n"
            )
            return result.text

        t0 = time.perf_counter()
        outputs = await asyncio.gather(
            *(registry.execute(call) for call in result.tool_calls)
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000

        for call, output in zip(result.tool_calls, outputs):
            fn = call["function"]
            sys.stderr.write(
                f"[tool] id={call['id']} {fn['name']}({fn['arguments']}) -> {output}\n"
            )
            append_event(
                session,
                {
                    "type": "tool_result",
                    "toolCallId": call["id"],
                    "name": fn["name"],
                    "output": output,
                },
            )
        sys.stderr.write(
            f"[batch] 执行 {len(result.tool_calls)} 个工具，总耗时 {elapsed_ms:.0f}ms\n"
        )
        sys.stderr.flush()

    append_event(session, {"type": "max_rounds_reached", "maxRounds": max_rounds})
    sys.stderr.write(f"[warn] 达到最大轮数 max_rounds={max_rounds}，强制终止\n")
    return ""


async def run_cancellable_turn(
    cfg: LLMConfig,
    session: Session,
    registry: ToolRegistry,
    system_prompt: str,
    user_text: str,
    *,
    max_rounds: int,
    compact_threshold: int,
    compact_keep: int,
) -> None:
    existing_msgs = derive_messages(read_events(session), system_prompt)
    await maybe_compact(
        cfg,
        session,
        existing_msgs,
        threshold_tokens=compact_threshold,
        keep_tokens=compact_keep,
    )

    append_event(session, {"type": "user_message", "content": user_text})
    task = asyncio.create_task(
        run_agent_loop(cfg, session, registry, system_prompt, max_rounds=max_rounds)
    )
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGINT, task.cancel)
    try:
        await task
    except asyncio.CancelledError:
        append_event(session, {"type": "turn_cancelled", "reason": "user_sigint"})
        sys.stderr.write("\n[cancelled] 本轮已取消（已写入 turn_cancelled 事件）\n")
    finally:
        loop.remove_signal_handler(signal.SIGINT)


async def run_repl(
    cfg: LLMConfig,
    session: Session,
    registry: ToolRegistry,
    system_prompt: str,
    *,
    max_rounds: int,
    compact_threshold: int,
    compact_keep: int,
) -> None:
    quit_armed = False
    print(f"进入 Step 5 全功能 REPL | session={session.session_id}")
    print("命令：/system 查看拼装后的 system_prompt，/messages 查看历史，/exit 退出")

    while True:
        try:
            user_text = input("\n你> ").strip()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            if quit_armed:
                print("\n已退出。")
                break
            quit_armed = True
            print("\n再按一次 Ctrl-C 退出，或输入 /exit")
            continue

        quit_armed = False
        if not user_text:
            continue
        if user_text in {"/exit", "/quit"}:
            break
        if user_text == "/system":
            print(f"[system_prompt]\n{system_prompt}")
            continue
        if user_text == "/messages":
            msgs = derive_messages(read_events(session), system_prompt)
            print(f"[messages] 共 {len(msgs)} 条，估算 ~{estimate_messages_tokens(msgs)} tokens：")
            for i, m in enumerate(msgs):
                preview = str(m.get("content", "")).replace("\n", " ")[:90]
                print(f"  {i}. {m['role']}: {preview}")
            continue

        try:
            await run_cancellable_turn(
                cfg,
                session,
                registry,
                system_prompt,
                user_text,
                max_rounds=max_rounds,
                compact_threshold=compact_threshold,
                compact_keep=compact_keep,
            )
        except Exception as exc:
            append_event(session, {"type": "turn_cancelled", "reason": f"error: {exc}"})
            sys.stderr.write(f"\n[error] {exc}\n")


async def main() -> None:
    cfg = load_config()
    args = sys.argv[1:]

    resume_id: str | None = None
    auto_approve = False
    trace_mcp = False
    timeout_ms = 20000  # 给 subagent 留足多轮执行时间
    compact_threshold = 12000
    compact_keep = 2000
    max_rounds = 5
    repl_mode = False
    prompt_parts: list[str] = []

    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--resume":
            resume_id = args[i + 1]
            i += 2
        elif arg == "--yes":
            auto_approve = True
            i += 1
        elif arg == "--trace-mcp":
            trace_mcp = True
            i += 1
        elif arg == "--tool-timeout-ms":
            timeout_ms = int(args[i + 1])
            i += 2
        elif arg == "--compact-threshold":
            compact_threshold = int(args[i + 1])
            i += 2
        elif arg == "--compact-keep":
            compact_keep = int(args[i + 1])
            i += 2
        elif arg == "--max-rounds":
            max_rounds = int(args[i + 1])
            i += 2
        elif arg == "--repl":
            repl_mode = True
            i += 1
        else:
            prompt_parts.append(arg)
            i += 1

    mcp_config_path = Path(__file__).resolve().parent / "mcp.json"
    mcp_clients, mcp_tools, mcp_instructions = await load_mcp_servers(
        mcp_config_path,
        trace=trace_mcp,
    )

    try:
        # 关键细节：MCP server 返回的 instructions 会拼接到 system_prompt 里
        system_prompt = BASE_SYSTEM_PROMPT
        if mcp_instructions:
            system_prompt += "\n\n" + "\n".join(mcp_instructions)

        base_tools = [*BUILTIN_TOOLS, *mcp_tools]
        subagent_tool = create_subagent_tool(
            cfg,
            base_tools=base_tools,
            child_system_prompt=system_prompt,
            depth=0,
            max_depth=1,
            tool_timeout_ms=5000,
        )
        all_tools = [*base_tools, subagent_tool]

        registry = ToolRegistry(
            all_tools,
            auto_approve=auto_approve,
            timeout_ms=timeout_ms,
        )

        sys.stderr.write("[subagent] 委派已开启: 最多 1 层, 子 agent 工具调用免审批\n")
        sys.stderr.write(f"[tools] {len(registry.names())} 个工具: {', '.join(registry.names())}\n")

        if resume_id is None:
            session = create_session()
            sys.stderr.write(f"[session] 新建会话 id={session.session_id} -> {session.path}\n")
        else:
            session, ev_count, repaired = restore_session(resume_id)
            sys.stderr.write(
                f"[resume] id={session.session_id} ({ev_count} 个事件) | "
                f"{'已自动修复残缺轮次' if repaired else '日志完整'}\n"
            )

        if repl_mode or not prompt_parts:
            await run_repl(
                cfg,
                session,
                registry,
                system_prompt,
                max_rounds=max_rounds,
                compact_threshold=compact_threshold,
                compact_keep=compact_keep,
            )
            return

        await run_cancellable_turn(
            cfg,
            session,
            registry,
            system_prompt,
            " ".join(prompt_parts),
            max_rounds=max_rounds,
            compact_threshold=compact_threshold,
            compact_keep=compact_keep,
        )
    finally:
        for client in mcp_clients:
            await client.close()


if __name__ == "__main__":
    asyncio.run(main())

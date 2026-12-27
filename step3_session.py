"""Step 3 入口：完全抛弃内存 messages，以 session.v1.jsonl 为唯一数据源，支持跨进程恢复与崩溃自愈。

用法：
  1) 新建并记住上下文：  python3 step3_session.py "我叫小明，记住我的名字"
  2) 跨进程恢复继续聊：  python3 step3_session.py --resume <SESSION_ID> "我叫什么？"
  3) 模拟工具执行前崩溃：python3 step3_session.py --simulate-crash "现在几点？"
  4) 关闭修复亲眼看400： python3 step3_session.py --resume <SESSION_ID> --no-repair "你好"
  5) 开启修复自动自愈：  python3 step3_session.py --resume <SESSION_ID> "现在几点？"
  6) 查看所有历史会话：  python3 step3_session.py --list
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import time
from typing import Any

from config import LLMConfig, load_config
from llm import StreamResult, stream_chat
from session import (
    Session,
    append_event,
    create_session,
    derive_messages,
    list_sessions,
    read_events,
    restore_session,
)
from tools import BUILTIN_TOOLS, Tool, execute_tool, to_wire_tools

SYSTEM_PROMPT = "You are a helpful assistant. Use available tools when needed."


async def run_session_loop(
    cfg: LLMConfig,
    session: Session,
    tools: list[Tool],
    *,
    max_rounds: int = 5,
    simulate_crash: bool = False,
) -> str:
    """核心变化：不再操作内存 messages，每次请求前从 session.v1.jsonl 实时 derive_messages。"""
    tools_by_name = {t.name: t for t in tools}
    wire_tools = to_wire_tools(tools)

    for round_idx in range(1, max_rounds + 1):
        # 单一数据源：每次发请求前从 jsonl 重建 messages
        messages = derive_messages(read_events(session), SYSTEM_PROMPT)

        sys.stderr.write(f"\n[round {round_idx}/{max_rounds}] (derived {len(messages)} msgs)\n")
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

        # 写入 assistant_message 事件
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

        # 实验开关：故意在写入 tool_calls 后、执行工具前用 os._exit(1) 硬崩溃（类似 kill -9），
        # 跳过 asyncio 清理钩子，制造真实的“悬空 tool_calls”
        if simulate_crash:
            sys.stderr.write(
                f"\n[CRASH SIMULATED] 已写入 assistant tool_calls，现用 os._exit(1) 模拟硬崩溃（跳过一切清理）！\n"
                f"[CRASH SIMULATED] 你可以用下面两条命令对比「不修复报 400」和「自动修复」：\n"
                f'  1) python3 step3_session.py --resume {session.session_id} --no-repair "你好"\n'
                f'  2) python3 step3_session.py --resume {session.session_id} "现在几点？"\n'
            )
            sys.stderr.flush()
            os._exit(1)

        t0 = time.perf_counter()
        outputs = await asyncio.gather(
            *(execute_tool(tools_by_name, call) for call in result.tool_calls)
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
            f"[batch] 并行执行 {len(result.tool_calls)} 个工具，总耗时 {elapsed_ms:.0f}ms\n"
        )
        sys.stderr.flush()

    append_event(session, {"type": "max_rounds_reached", "maxRounds": max_rounds})
    sys.stderr.write(f"[warn] 达到最大轮数 max_rounds={max_rounds}，强制终止\n")
    return ""


async def run_cancellable_turn(
    cfg: LLMConfig,
    session: Session,
    user_text: str,
    *,
    max_rounds: int,
    simulate_crash: bool = False,
) -> None:
    append_event(session, {"type": "user_message", "content": user_text})
    task = asyncio.create_task(
        run_session_loop(
            cfg,
            session,
            BUILTIN_TOOLS,
            max_rounds=max_rounds,
            simulate_crash=simulate_crash,
        )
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


async def run_repl(cfg: LLMConfig, session: Session, *, max_rounds: int) -> None:
    quit_armed = False
    print(f"进入 Step 3 REPL | session={session.session_id}")
    print("命令：/events 查看 jsonl 原始事件，/messages 查看回放出的 messages，/exit 退出")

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
        if user_text == "/events":
            events = read_events(session)
            print(f"[events] {session.path}（共 {len(events)} 行）:")
            for i, ev in enumerate(events):
                print(f"  {i}. {ev}")
            continue
        if user_text == "/messages":
            msgs = derive_messages(read_events(session), SYSTEM_PROMPT)
            print(f"[messages] 回放结果（共 {len(msgs)} 条）:")
            for i, m in enumerate(msgs):
                print(f"  {i}. {m}")
            continue

        try:
            await run_cancellable_turn(cfg, session, user_text, max_rounds=max_rounds)
        except Exception as exc:
            append_event(session, {"type": "turn_cancelled", "reason": f"error: {exc}"})
            sys.stderr.write(f"\n[error] {exc}\n")


async def main() -> None:
    args = sys.argv[1:]

    if "--list" in args:
        sessions = list_sessions()
        if not sessions:
            print("暂无历史会话。")
            return
        for s in sessions:
            ev_count = len(read_events(s))
            print(f"  {s.session_id}  ({ev_count} events)  {s.path}")
        return

    cfg = load_config()
    resume_id: str | None = None
    auto_repair = True
    simulate_crash = False
    max_rounds = 5
    repl_mode = False

    i = 0
    prompt_parts: list[str] = []
    while i < len(args):
        arg = args[i]
        if arg == "--resume":
            resume_id = args[i + 1]
            i += 2
        elif arg == "--no-repair":
            auto_repair = False
            i += 1
        elif arg == "--simulate-crash":
            simulate_crash = True
            i += 1
        elif arg == "--max-rounds":
            max_rounds = int(args[i + 1])
            i += 2
        elif arg == "--repl":
            repl_mode = True
            i += 1
        else:
            prompt_parts.append(arg)
            i += 1

    if resume_id is None:
        session = create_session()
        sys.stderr.write(f"[session] 新建会话 id={session.session_id} -> {session.path}\n")
    else:
        session, ev_count, repaired = restore_session(resume_id, auto_repair=auto_repair)
        status = "检测到残缺轮次，已自动补 turn_cancelled 修复！" if repaired else (
            "已关闭自动修复 (--no-repair)" if not auto_repair else "日志完整"
        )
        sys.stderr.write(f"[resume] id={session.session_id} ({ev_count} 个事件) | {status}\n")

    if repl_mode or not prompt_parts:
        await run_repl(cfg, session, max_rounds=max_rounds)
        return

    await run_cancellable_turn(
        cfg,
        session,
        " ".join(prompt_parts),
        max_rounds=max_rounds,
        simulate_crash=simulate_crash,
    )


if __name__ == "__main__":
    asyncio.run(main())

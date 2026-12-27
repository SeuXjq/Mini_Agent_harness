"""Step 4 入口：工具审批/超时管线 + 上下文压缩（接在 Step 3 的 JSONL 持久化之上）。

用法：
  1) 测试审批与超时：
     python3 step4_harness.py --tool-timeout-ms 2000 --repl
     - 输入 "现在几点？" -> 输 n 拒绝，看模型如何优雅回应
     - 输入 "帮我调用 sleep_ms 等待 4000 毫秒" -> 输 y 同意，看 2000ms 超时触发
  2) 测试上下文压缩（调低阈值，聊 2~3 轮即触发）：
     python3 step4_harness.py --yes --compact-threshold 250 --compact-keep 80 --repl
     - 第 1 轮：我是做推荐算法的，叫小明，最近在优化精排多目标（CTR+CVR）模型
     - 第 2 轮：现在几点？顺便帮我算下 clicks=320, impressions=10000 的 CTR
     - 第 3 轮：用 100 字给我解释下什么是特征穿越
     - 第 4 轮：输入 /messages 亲眼看压缩后的交接摘要，再问「我叫什么、做什么方向？」
"""

from __future__ import annotations

import asyncio
import signal
import sys
import time

from compaction import estimate_messages_tokens, maybe_compact
from config import LLMConfig, load_config
from llm import StreamResult, stream_chat
from pipeline import ToolRegistry
from session import (
    Session,
    append_event,
    create_session,
    derive_messages,
    read_events,
    restore_session,
)
from tools import BUILTIN_TOOLS

SYSTEM_PROMPT = "You are a helpful assistant. Use available tools when needed."


async def run_harness_loop(
    cfg: LLMConfig,
    session: Session,
    registry: ToolRegistry,
    *,
    max_rounds: int = 5,
) -> str:
    wire_tools = registry.wire_tools()

    for round_idx in range(1, max_rounds + 1):
        messages = derive_messages(read_events(session), SYSTEM_PROMPT)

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

        # 通过 ToolRegistry 管线并行执行（审批步内部有 Lock 自动串行提问）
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
    user_text: str,
    *,
    max_rounds: int,
    compact_threshold: int,
    compact_keep: int,
) -> None:
    # 先对已完成的旧历史做压缩检查，再写入本轮新问题（确保新问题不会被压进摘要，且回滚边界干净）
    existing_msgs = derive_messages(read_events(session), SYSTEM_PROMPT)
    await maybe_compact(
        cfg,
        session,
        existing_msgs,
        threshold_tokens=compact_threshold,
        keep_tokens=compact_keep,
    )

    append_event(session, {"type": "user_message", "content": user_text})
    task = asyncio.create_task(
        run_harness_loop(
            cfg,
            session,
            registry,
            max_rounds=max_rounds,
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


async def run_repl(
    cfg: LLMConfig,
    session: Session,
    registry: ToolRegistry,
    *,
    max_rounds: int,
    compact_threshold: int,
    compact_keep: int,
) -> None:
    quit_armed = False
    print(
        f"进入 Step 4 REPL | session={session.session_id} | "
        f"approve={'自动放行(--yes)' if registry.auto_approve else '需人工确认'} | "
        f"timeout={registry.timeout_ms}ms | compact={compact_threshold}/{compact_keep}"
    )
    print("命令：/messages 查看当前发给模型的 messages（含压缩摘要），/events 查看原始日志，/exit 退出")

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
        if user_text == "/messages":
            msgs = derive_messages(read_events(session), SYSTEM_PROMPT)
            est = estimate_messages_tokens(msgs)
            print(f"[messages] 共 {len(msgs)} 条，估算 ~{est} tokens：")
            for i, m in enumerate(msgs):
                role = m["role"]
                if role == "assistant" and m.get("tool_calls"):
                    calls = ", ".join(c["function"]["name"] for c in m["tool_calls"])
                    print(f"  {i}. assistant -> tool_calls: [{calls}]")
                else:
                    preview = str(m.get("content", "")).replace("\n", " ")[:90]
                    print(f"  {i}. {role}: {preview}")
            continue
        if user_text == "/events":
            events = read_events(session)
            print(f"[events] 共 {len(events)} 行：")
            for i, ev in enumerate(events):
                print(f"  {i}. {ev.get('type')} | {str(ev)[:90]}")
            continue

        try:
            await run_cancellable_turn(
                cfg,
                session,
                registry,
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
    timeout_ms = 5000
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

    registry = ToolRegistry(
        BUILTIN_TOOLS,
        auto_approve=auto_approve,
        timeout_ms=timeout_ms,
    )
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
            max_rounds=max_rounds,
            compact_threshold=compact_threshold,
            compact_keep=compact_keep,
        )
        return

    await run_cancellable_turn(
        cfg,
        session,
        registry,
        " ".join(prompt_parts),
        max_rounds=max_rounds,
        compact_threshold=compact_threshold,
        compact_keep=compact_keep,
    )


if __name__ == "__main__":
    asyncio.run(main())

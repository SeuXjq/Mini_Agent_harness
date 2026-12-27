"""Step 2 入口：Tool Calling + 并行 Agent Loop。

用法：
  1) 单个工具：      python3 step2_loop.py "现在几点？"
  2) 并行工具耗时：  python3 step2_loop.py "同时调用两次 sleep_ms 各等 1500 毫秒，再调用 get_current_time，最后告诉我结果"
  3) 模型出错自愈：  python3 step2_loop.py "先调用 sleep_ms 等待 20000 毫秒；如果工具报错超范围，就改用允许的最大值重试"
  4) 多轮 REPL：     python3 step2_loop.py --repl
"""

from __future__ import annotations

import asyncio
import signal
import sys
import time
from typing import Any

from config import LLMConfig, load_config
from llm import StreamResult, stream_chat
from tools import BUILTIN_TOOLS, Tool, execute_tool, to_wire_tools

SYSTEM_PROMPT = "You are a helpful assistant. Use available tools when needed."


async def run_agent_loop(
    cfg: LLMConfig,
    messages: list[dict[str, Any]],
    tools: list[Tool],
    *,
    max_rounds: int = 5,
) -> str:
    """核心 Agent Loop：反复请求 LLM，遇到 tool_calls 就并行执行并写回 messages，直到产出最终文字或触达上限。"""
    tools_by_name = {t.name: t for t in tools}
    wire_tools = to_wire_tools(tools)

    for round_idx in range(1, max_rounds + 1):
        sys.stderr.write(f"\n[round {round_idx}/{max_rounds}]\n")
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

        # 情况 A：模型不再调工具，给出最终答案 -> 结束本次 loop
        if not result.tool_calls:
            messages.append({"role": "assistant", "content": result.text})
            sys.stderr.write(
                f"[done] rounds={round_idx} | usage={result.usage} | finish_reason={result.finish_reason}\n"
            )
            return result.text

        # 情况 B：模型请求调用工具 -> 先把带 tool_calls 的 assistant 消息写入历史
        messages.append(
            {
                "role": "assistant",
                "content": result.text or "",
                "tool_calls": result.tool_calls,
            }
        )

        # 并行执行本轮所有工具调用（核心点：用 tool_call_id 把结果与调用一一配对）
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
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": output,
                }
            )
        sys.stderr.write(
            f"[batch] 并行执行 {len(result.tool_calls)} 个工具，总耗时 {elapsed_ms:.0f}ms\n"
        )
        sys.stderr.flush()

    sys.stderr.write(f"[warn] 达到最大轮数 max_rounds={max_rounds}，强制终止\n")
    return ""


async def run_cancellable_loop(
    cfg: LLMConfig,
    messages: list[dict[str, Any]],
    tools: list[Tool],
    *,
    max_rounds: int,
) -> str:
    """用 Ctrl-C 取消当前整轮 agent loop，并把本轮新增的消息全部回滚（避免留下不成对的 tool_calls）。"""
    checkpoint = len(messages)
    task = asyncio.create_task(
        run_agent_loop(cfg, messages, tools, max_rounds=max_rounds)
    )
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGINT, task.cancel)
    try:
        return await task
    except asyncio.CancelledError:
        del messages[checkpoint:]
        raise
    finally:
        loop.remove_signal_handler(signal.SIGINT)


def print_history(messages: list[dict[str, Any]]) -> None:
    print(f"[debug] 当前 messages 共 {len(messages)} 条：")
    for i, msg in enumerate(messages):
        role = msg["role"]
        if role == "assistant" and msg.get("tool_calls"):
            calls = ", ".join(
                f"{c['function']['name']}({c['function']['arguments']}) [id={c['id']}]"
                for c in msg["tool_calls"]
            )
            print(f"  {i}. assistant -> tool_calls: {calls}")
        elif role == "tool":
            print(f"  {i}. tool [tool_call_id={msg['tool_call_id']}]: {msg['content']}")
        else:
            preview = str(msg.get("content", ""))[:70].replace("\n", " ")
            print(f"  {i}. {role}: {preview}")


async def run_repl(cfg: LLMConfig, *, max_rounds: int) -> None:
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    quit_armed = False
    print("进入 Step 2 REPL（输入 /history 查看完整 tool_calls/tool 配对结构，/exit 退出）")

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
        if user_text == "/history":
            print_history(messages)
            continue

        messages.append({"role": "user", "content": user_text})
        try:
            await run_cancellable_loop(cfg, messages, BUILTIN_TOOLS, max_rounds=max_rounds)
        except asyncio.CancelledError:
            messages.pop()  # 弹出本轮 user 消息，确保历史零污染
            sys.stderr.write("\n[cancelled] 本轮已取消并回滚\n")
        except Exception as exc:
            messages.pop()
            sys.stderr.write(f"\n[error] {exc}\n")


async def main() -> None:
    cfg = load_config()
    args = sys.argv[1:]

    max_rounds = 5
    if "--max-rounds" in args:
        idx = args.index("--max-rounds")
        max_rounds = int(args[idx + 1])
        del args[idx : idx + 2]

    if "--repl" in args or not args:
        await run_repl(cfg, max_rounds=max_rounds)
        return

    prompt = " ".join(args)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        await run_cancellable_loop(cfg, messages, BUILTIN_TOOLS, max_rounds=max_rounds)
    except asyncio.CancelledError:
        sys.stderr.write("\n[cancelled] 请求已取消\n")


if __name__ == "__main__":
    asyncio.run(main())

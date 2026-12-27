"""Step 1 入口：最小流式多轮对话 + Ctrl-C 单轮取消（不污染历史）。

用法：
  1) 单轮测试：      python3 step1_chat.py "只回复两个字：收到"
  2) 对比 usage 坑： python3 step1_chat.py --no-usage "只回复两个字：收到"
  3) 多轮 REPL：     python3 step1_chat.py --repl
"""

from __future__ import annotations

import asyncio
import signal
import sys
from typing import Any

from config import LLMConfig, load_config
from llm import StreamResult, stream_chat

SYSTEM_PROMPT = "You are a helpful assistant."


async def run_one_turn(
    cfg: LLMConfig,
    messages: list[dict[str, Any]],
    *,
    include_usage: bool = True,
) -> StreamResult:
    """运行单轮流式对话，并把 Ctrl-C 绑定为只取消当前这一轮请求。"""
    printed_reasoning = False
    printed_content = False

    def on_reasoning(piece: str) -> None:
        nonlocal printed_reasoning
        if not printed_reasoning:
            sys.stderr.write("\n[思考] ")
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

    task = asyncio.create_task(
        stream_chat(
            cfg,
            messages,
            include_usage=include_usage,
            on_text=on_text,
            on_reasoning=on_reasoning,
        )
    )

    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGINT, task.cancel)
    try:
        result = await task
    finally:
        loop.remove_signal_handler(signal.SIGINT)

    sys.stdout.write("\n")
    sys.stdout.flush()
    return result


async def run_repl(cfg: LLMConfig, *, include_usage: bool) -> None:
    # 注意：history 定义在循环外面；模型本身无记忆，每次都把 history 全量发过去
    history: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    quit_armed = False

    print("进入多轮 REPL（输入 /exit 退出，回复中按 Ctrl-C 取消当前轮，空闲时按两次 Ctrl-C 退出）")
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
            print(f"[debug] 当前 history 共 {len(history)} 条消息：")
            for i, msg in enumerate(history):
                preview = str(msg.get("content", ""))[:60].replace("\n", " ")
                print(f"  {i}. {msg['role']}: {preview}")
            continue

        history.append({"role": "user", "content": user_text})
        sys.stdout.write("AI> ")
        sys.stdout.flush()

        try:
            result = await run_one_turn(cfg, history, include_usage=include_usage)
        except asyncio.CancelledError:
            # 关键点：被取消的轮次绝不记入历史，把刚才追加的 user 消息也弹出
            history.pop()
            sys.stderr.write("\n[cancelled] 本轮已取消（未写入历史）\n")
            continue
        except Exception as exc:
            history.pop()
            sys.stderr.write(f"\n[error] {exc}\n")
            continue

        # 关键点：只回填最终答案 text，不回填 reasoning 思考过程
        history.append({"role": "assistant", "content": result.text})
        sys.stderr.write(f"[usage] {result.usage} | finish_reason={result.finish_reason}\n")


async def main() -> None:
    cfg = load_config()
    args = sys.argv[1:]

    include_usage = True
    if "--no-usage" in args:
        include_usage = False
        args.remove("--no-usage")

    if "--repl" in args or not args:
        await run_repl(cfg, include_usage=include_usage)
        return

    prompt = " ".join(args)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        result = await run_one_turn(cfg, messages, include_usage=include_usage)
        sys.stderr.write(f"[usage] {result.usage} | finish_reason={result.finish_reason}\n")
    except asyncio.CancelledError:
        sys.stderr.write("\n[cancelled] 请求已取消\n")


if __name__ == "__main__":
    asyncio.run(main())

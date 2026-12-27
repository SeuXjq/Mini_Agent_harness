"""Step 5 极简 MCP Server（独立子进程，通过 stdin/stdout 走 JSON-RPC 2.0）。

包含与文章一致的 3 个测试工具：
  - echo: 原样回声
  - boom: 故意返回 isError=true，观察 MCP 工具自报失败时主 Agent 怎么处理
  - slow: 异步 sleep 指定毫秒，观察 MCP 超时与并发调用
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

INSTRUCTIONS = (
    "你已接入 demo MCP 服务（工具前缀 mcp__demo__）。"
    "若某个 MCP 工具返回错误（例如 boom），请如实告知用户错误信息，不要自行编造结果。"
)

TOOLS = [
    {
        "name": "echo",
        "description": "把 text 参数原样回声返回（来自外部 MCP 子进程）",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "要回声的文本"}},
            "required": ["text"],
        },
    },
    {
        "name": "boom",
        "description": "故意返回 isError 失败结果，用来观察 MCP 工具自报错误时模型的反应",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "slow",
        "description": "在 MCP 子进程里先等待 ms 毫秒再返回，用于观察 MCP 超时与并发",
        "inputSchema": {
            "type": "object",
            "properties": {"ms": {"type": "integer", "description": "等待毫秒数"}},
            "required": ["ms"],
        },
    },
]


def send(payload: dict[str, Any]) -> None:
    """MCP 铁律：stdout 只能输出协议帧（一行一条 JSON-RPC），日志只能打到 stderr。"""
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


async def handle_tools_call(msg_id: Any, params: dict[str, Any]) -> None:
    name = str(params.get("name", ""))
    args = params.get("arguments") or {}

    if name == "echo":
        text = str(args.get("text", ""))
        send(
            {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"content": [{"type": "text", "text": f"echo:{text}"}]},
            }
        )
        return

    if name == "boom":
        send(
            {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": "boom failed on purpose"}],
                },
            }
        )
        return

    if name == "slow":
        ms = int(args.get("ms", 0))
        await asyncio.sleep(max(0, ms) / 1000)
        send(
            {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"content": [{"type": "text", "text": f"slept {ms}ms in MCP server"}]},
            }
        )
        return

    send(
        {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32602, "message": f"unknown MCP tool: {name}"},
        }
    )


async def main() -> None:
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    protocol = asyncio.StreamReaderProtocol(reader)
    await loop.connect_read_pipe(lambda: protocol, sys.stdin)

    tasks: set[asyncio.Task[Any]] = set()

    while True:
        raw = await reader.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue

        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue

        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "initialize":
            send(
                {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "mini-harness-demo-mcp", "version": "0.1.0"},
                        "instructions": INSTRUCTIONS,
                    },
                }
            )
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            # 用独立 Task 处理工具调用，确保 slow 不会阻塞同一子进程里的 echo
            task = asyncio.create_task(handle_tools_call(msg_id, params))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        elif msg_id is not None:
            send({"jsonrpc": "2.0", "id": msg_id, "result": {}})

    if tasks:
        for t in tasks:
            t.cancel()


if __name__ == "__main__":
    asyncio.run(main())

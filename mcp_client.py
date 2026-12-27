"""Step 5 极简 MCP Client（零外部依赖）：启动子进程 + stdio JSON-RPC 2.0 握手/列表/调用。"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from tools import Tool


class StdioMcpClient:
    """管理单个 MCP Server 子进程：负责发 JSON-RPC 请求、按 id 匹配回包、提取 instructions。"""

    def __init__(
        self,
        server_name: str,
        command: str,
        args: list[str],
        *,
        cwd: Path,
        tool_timeout_ms: int = 5000,
        trace: bool = False,
    ) -> None:
        self.server_name = server_name
        self.command = sys.executable if command in {"python", "python3"} else command
        self.args = args
        self.cwd = cwd
        self.tool_timeout_ms = tool_timeout_ms
        self.trace = trace

        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._next_id = 1
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self.instructions: str = ""

    async def connect(self) -> None:
        self._proc = await asyncio.create_subprocess_exec(
            self.command,
            *self.args,
            cwd=str(self.cwd),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._reader_task = asyncio.create_task(self._read_loop())

        # MCP 握手第 1 步：initialize，顺便拿到服务端返回的 instructions（要拼进 system_prompt）
        res = await self._request(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "clientInfo": {"name": "mini-agent-harness", "version": "0.1.0"},
                "capabilities": {},
            },
            timeout_ms=5000,
        )
        self.instructions = str(res.get("instructions") or "").strip()

    async def list_tools(self) -> list[dict[str, Any]]:
        res = await self._request("tools/list", {}, timeout_ms=5000)
        return list(res.get("tools") or [])

    async def call_tool(self, remote_name: str, arguments: dict[str, Any]) -> str:
        try:
            res = await self._request(
                "tools/call",
                {"name": remote_name, "arguments": arguments},
                timeout_ms=self.tool_timeout_ms,
            )
        except asyncio.TimeoutError:
            return f"error: MCP tool '{self.server_name}/{remote_name}' timed out after {self.tool_timeout_ms}ms"
        except Exception as exc:
            return f"error: MCP tool '{self.server_name}/{remote_name}' failed: {exc}"

        blocks = res.get("content") or []
        texts = [str(b.get("text", "")) for b in blocks if isinstance(b, dict) and "text" in b]
        joined = "\n".join(texts) if texts else json.dumps(res, ensure_ascii=False)
        if res.get("isError"):
            return f"error: {joined}"
        return joined

    async def _request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout_ms: int,
    ) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None
        req_id = self._next_id
        self._next_id += 1

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut

        frame = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        line = json.dumps(frame, ensure_ascii=False)
        if self.trace:
            sys.stderr.write(f"[mcp:{self.server_name} -->] {line}\n")
            sys.stderr.flush()

        self._proc.stdin.write((line + "\n").encode("utf-8"))
        await self._proc.stdin.drain()

        try:
            msg = await asyncio.wait_for(fut, timeout=timeout_ms / 1000)
        finally:
            self._pending.pop(req_id, None)

        if "error" in msg:
            raise RuntimeError(str(msg["error"].get("message", msg["error"])))
        return dict(msg.get("result") or {})

    async def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            raw = await self._proc.stdout.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if self.trace:
                sys.stderr.write(f"[mcp:{self.server_name} <--] {line}\n")
                sys.stderr.flush()
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            req_id = msg.get("id")
            fut = self._pending.get(req_id)
            if fut is not None and not fut.done():
                fut.set_result(msg)

    async def close(self) -> None:
        if self._proc is None:
            return
        if self._proc.stdin and not self._proc.stdin.is_closing():
            self._proc.stdin.close()
        if self._reader_task:
            self._reader_task.cancel()
        if self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                self._proc.kill()


async def load_mcp_servers(
    config_path: Path,
    *,
    trace: bool = False,
) -> tuple[list[StdioMcpClient], list[Tool], list[str]]:
    """读取 mcp.json，连接全部 MCP Server，并把远端工具包装成本地 Tool 列表。"""
    if not config_path.exists():
        return [], [], []

    data = json.loads(config_path.read_text(encoding="utf-8"))
    servers_cfg: dict[str, Any] = data.get("mcpServers") or {}

    clients: list[StdioMcpClient] = []
    wrapped_tools: list[Tool] = []
    instructions_list: list[str] = []

    for server_name, scfg in servers_cfg.items():
        client = StdioMcpClient(
            server_name=server_name,
            command=str(scfg["command"]),
            args=[str(a) for a in scfg.get("args", [])],
            cwd=config_path.parent,
            tool_timeout_ms=int(scfg.get("toolCallTimeoutMs", 5000)),
            trace=trace,
        )
        await client.connect()
        clients.append(client)

        if client.instructions:
            instructions_list.append(f"[MCP {server_name}] {client.instructions}")

        remote_tools = await client.list_tools()
        for rt in remote_tools:
            remote_name = str(rt["name"])
            local_name = f"mcp__{server_name}__{remote_name}"

            # 闭包绑定当前 client 和 remote_name，把远程调用伪装成普通本地 Tool
            def _make_runner(c: StdioMcpClient, rname: str):
                async def _run(args: dict[str, Any]) -> str:
                    return await c.call_tool(rname, args)

                return _run

            wrapped_tools.append(
                Tool(
                    name=local_name,
                    description=str(rt.get("description") or f"MCP tool {remote_name}"),
                    parameters=dict(rt.get("inputSchema") or {"type": "object", "properties": {}}),
                    run=_make_runner(client, remote_name),
                )
            )

        sys.stderr.write(
            f"[mcp] {server_name} connected | tools={len(remote_tools)} | "
            f"instructions={'已注入 system_prompt' if client.instructions else '无'}\n"
        )

    return clients, wrapped_tools, instructions_list

"""Step 3 核心：单一事件日志（JSONL Event Sourcing）持久化、回放与残缺轮次修复。"""

from __future__ import annotations

import json
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SESSIONS_DIR = Path(__file__).resolve().parent / ".sessions"


@dataclass(frozen=True)
class Session:
    session_id: str
    path: Path


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def create_session(base_dir: Path = SESSIONS_DIR) -> Session:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    session_id = f"{stamp}-{secrets.token_hex(3)}"
    path = base_dir / session_id / "session.v1.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return Session(session_id=session_id, path=path)


def list_sessions(base_dir: Path = SESSIONS_DIR) -> list[Session]:
    if not base_dir.exists():
        return []
    out: list[Session] = []
    for sub in sorted(base_dir.iterdir(), reverse=True):
        jsonl = sub / "session.v1.jsonl"
        if sub.is_dir() and jsonl.exists():
            out.append(Session(session_id=sub.name, path=jsonl))
    return out


def append_event(session: Session, event: dict[str, Any]) -> None:
    """只追加、不覆盖：每次状态变更立刻落盘一行 JSON。"""
    record = {"ts": _now_iso(), **event}
    with session.path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def read_events(session: Session) -> list[dict[str, Any]]:
    if not session.path.exists():
        return []
    events: list[dict[str, Any]] = []
    for raw_line in session.path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        events.append(json.loads(line))
    return events


def find_incomplete_round(events: list[dict[str, Any]]) -> int | None:
    """用 Set 按 tool_call_id 精确销账，找出尚未修复的残缺轮次起点。"""
    round_start = 0
    pending: set[str] = set()
    first_broken: int | None = None

    for idx, event in enumerate(events):
        etype = event.get("type")
        if etype == "user_message":
            if pending and first_broken is None:
                first_broken = round_start
            round_start = idx
        elif etype == "assistant_message":
            if pending and first_broken is None:
                first_broken = round_start
            pending = {
                str(call["id"])
                for call in event.get("toolCalls", [])
                if call.get("id")
            }
        elif etype == "tool_result":
            call_id = str(event.get("toolCallId", ""))
            if call_id not in pending:
                if first_broken is None:
                    first_broken = round_start
            else:
                pending.remove(call_id)
        elif etype == "turn_cancelled":
            # 该事件已经把前面未闭合的坏轮次清理掉，重置账本
            pending.clear()
            first_broken = None
        elif etype == "max_rounds_reached":
            pass

    if first_broken is not None:
        return first_broken
    return round_start if pending else None


def restore_session(
    session_id: str,
    *,
    base_dir: Path = SESSIONS_DIR,
    auto_repair: bool = True,
) -> tuple[Session, int, bool]:
    """加载已有会话；如发现上次崩溃留下的残缺轮次，默认追加 turn_cancelled 自动修复。"""
    path = base_dir / session_id / "session.v1.jsonl"
    if not path.exists():
        raise SystemExit(f"[session] 找不到会话: {session_id} ({path})")

    session = Session(session_id=session_id, path=path)
    events = read_events(session)
    incomplete_idx = find_incomplete_round(events)
    repaired = False

    if incomplete_idx is not None and auto_repair:
        append_event(
            session,
            {
                "type": "turn_cancelled",
                "rollbackToEvent": incomplete_idx,
                "reason": f"recovered_incomplete_round_at_event_{incomplete_idx}",
            },
        )
        repaired = True

    return session, len(events), repaired


def derive_messages(
    events: list[dict[str, Any]],
    system_prompt: str,
) -> list[dict[str, Any]]:
    """事件回放（Replay）：把 jsonl 事件流推导成 OpenAI 协议要求的 messages 数组。"""
    out: list[dict[str, Any]] = []
    msg_offset_at_event: list[int] = []
    turn_start = 0

    for event in events:
        msg_offset_at_event.append(len(out))
        etype = event.get("type")
        if etype == "user_message":
            turn_start = len(out)
            out.append({"role": "user", "content": event["content"]})
        elif etype == "assistant_message":
            tool_calls = event.get("toolCalls") or []
            if tool_calls:
                out.append(
                    {
                        "role": "assistant",
                        "content": event.get("content", ""),
                        "tool_calls": tool_calls,
                    }
                )
            else:
                out.append({"role": "assistant", "content": event.get("content", "")})
        elif etype == "tool_result":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": event["toolCallId"],
                    "content": event["output"],
                }
            )
        elif etype == "turn_cancelled":
            # 若带有 rollbackToEvent（崩溃恢复），精确回退到坏轮次起点；否则回退当前轮
            target_event = event.get("rollbackToEvent")
            if isinstance(target_event, int) and 0 <= target_event < len(msg_offset_at_event):
                del out[msg_offset_at_event[target_event] :]
            else:
                del out[turn_start:]
        elif etype == "compacted":
            # 用一条交接摘要消息替换前面 shadowedMessages 条原始消息（system prompt 始终在外层保留）
            shadowed = int(event.get("shadowedMessages", 0))
            out[:shadowed] = [{"role": "user", "content": event["content"]}]
            turn_start = max(0, turn_start - shadowed + 1)
        elif etype == "max_rounds_reached":
            pass

    return [{"role": "system", "content": system_prompt}, *out]

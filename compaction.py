"""Step 4 核心：上下文压缩（Token 估算 + 尾部保留切分 + tool_calls 配对边界保护 + LLM 交接摘要）。"""

from __future__ import annotations

import json
import math
import re
import sys
from typing import Any

from config import LLMConfig
from llm import stream_chat
from session import Session, append_event

# 中文/全角标点 1 字 ≈ 1 token；英文/数字 4 字符 ≈ 1 token（与文章估算规则一致）
_CJK_RE = re.compile(r"[\u3000-\u303F\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF]")

COMPACTION_INSTRUCTION = (
    "请把上面的全部对话历史总结成一份简明、准确的「交接摘要」，供后续对话继续使用。\n"
    "要求：\n"
    "1. 保留用户身份/偏好、关键结论、已完成和未完成的事项、重要数字或工具结果；\n"
    "2. 省略客套话和重复内容；\n"
    "3. 【重要】本次总结严禁调用任何工具，直接输出纯文本摘要。"
)


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    return cjk + math.ceil((len(text) - cjk) / 4)


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    tokens = 4  # role 等协议开销
    content = msg.get("content")
    if isinstance(content, str):
        tokens += estimate_tokens(content)
    if msg.get("tool_calls"):
        tokens += estimate_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
    return tokens


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


def select_compaction_cut(
    history_msgs: list[dict[str, Any]],
    keep_budget: int,
) -> int:
    """决定切分下标 cut：压缩 history_msgs[:cut]，原样保留 history_msgs[cut:]。

    核心不变量（配对保护）：
    绝不能把 assistant(tool_calls) 留在前段被压掉，而把对应的 tool_result 留在后段！
    """
    if len(history_msgs) <= 2:
        return 0

    kept_tokens = 0
    cut = len(history_msgs)
    for idx in range(len(history_msgs) - 1, -1, -1):
        msg_tokens = estimate_message_tokens(history_msgs[idx])
        if kept_tokens + msg_tokens > keep_budget and cut < len(history_msgs):
            break
        kept_tokens += msg_tokens
        cut = idx

    # 关键保护：如果切分点正好劈开了 tool_calls 和它的 tool 消息，继续往前挪直到边界合法
    while cut > 0 and (
        history_msgs[cut].get("role") == "tool"
        or bool(history_msgs[cut - 1].get("tool_calls"))
    ):
        cut -= 1

    return cut


async def maybe_compact(
    cfg: LLMConfig,
    session: Session,
    messages: list[dict[str, Any]],
    *,
    threshold_tokens: int,
    keep_tokens: int,
) -> bool:
    """检查当前 messages（含 system prompt）是否超阈值；超限则压缩前段并写入 compacted 事件。"""
    total_est = estimate_messages_tokens(messages)
    if total_est <= threshold_tokens:
        return False

    # messages[0] 永远是 system prompt，只对非 system 的历史消息做切分
    history_msgs = messages[1:]
    cut = select_compaction_cut(history_msgs, keep_budget=keep_tokens)
    if cut <= 0:
        sys.stderr.write(
            f"[compact] 估算 {total_est} tokens > 阈值 {threshold_tokens}，但无可安全切分的前段，跳过本次压缩\n"
        )
        return False

    to_summarize = history_msgs[:cut]
    sys.stderr.write(
        f"\n[compact] 触发压缩：估算 {total_est} tokens > 阈值 {threshold_tokens} | "
        f"压缩前 {cut} 条，原样保留尾部 {len(history_msgs) - cut} 条...\n"
    )
    sys.stderr.flush()

    # 关键细节：总结调用不传 tools（且 prompt 里明令禁止调工具），避免模型顺手调工具导致摘要为空
    summary_req = [
        {"role": "system", "content": "You are a precise conversation summarizer."},
        *to_summarize,
        {"role": "user", "content": COMPACTION_INSTRUCTION},
    ]
    result = await stream_chat(cfg, summary_req, tools=None)
    summary = result.text.strip()
    if not summary:
        sys.stderr.write("[compact] 警告：模型返回空摘要，跳过写入\n")
        return False

    checkpoint_text = (
        "[历史压缩交接摘要 - 以下为早期对话的自动总结，请结合后续最新消息继续回答]\n"
        + summary
    )
    append_event(
        session,
        {
            "type": "compacted",
            "shadowedMessages": cut,
            "estimatedTokensBefore": total_est,
            "content": checkpoint_text,
        },
    )
    sys.stderr.write(
        f"[compact] 压缩完成！已写入 compacted 事件 (shadowedMessages={cut}, 摘要约 {estimate_tokens(checkpoint_text)} tokens)\n"
    )
    sys.stderr.flush()
    return True

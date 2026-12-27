"""最小配置加载器：从当前目录的 .env 和环境变量读取 LLM 连接信息（零外部依赖）。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str
    model: str


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        # 环境变量优先，不覆盖终端里显式传入的值
        os.environ.setdefault(key, value)


def load_config() -> LLMConfig:
    _load_dotenv(Path(__file__).resolve().parent / ".env")

    base_url = os.environ.get("LLM_BASE_URL", "").strip().rstrip("/")
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    model = os.environ.get("LLM_MODEL", "").strip()

    missing = [
        name
        for name, val in [
            ("LLM_BASE_URL", base_url),
            ("LLM_API_KEY", api_key),
            ("LLM_MODEL", model),
        ]
        if not val or val == "sk-your-api-key-here"
    ]
    if missing:
        raise SystemExit(
            f"[config] 缺少配置: {', '.join(missing)}\n"
            "请先复制 .env.example 为 .env 并填入你的真实 API 信息：\n"
            "  cp .env.example .env"
        )

    return LLMConfig(base_url=base_url, api_key=api_key, model=model)

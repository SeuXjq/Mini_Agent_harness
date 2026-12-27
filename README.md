# Mini Agent Harness（从 0 到 1 手搓最小 Agent 内核）

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Zero Framework](https://img.shields.io/badge/Framework-None%20(Pure%20httpx%20%2B%20Stdlib)-059669)
![Protocol](https://img.shields.io/badge/Protocol-OpenAI%20%2B%20MCP%20JSON--RPC%202.0-7C3AED)

> 不依赖任何 Agent 框架（无 LangChain / 无 OpenAI SDK / 无外部 MCP SDK），仅用 **Python 标准库 + `httpx`**，从一次最简单的裸 HTTP 请求出发，分 **5 个可独立运行的渐进式里程碑**，亲手还原 **Claude Code / OpenAI Codex CLI / OpenCode** 等现代 Coding Agent 背后的核心运行时骨架（Agent Harness）。

灵感参考：公众号「腾讯技术工程」《从0到1手搓一个 Agent Harness》。

---

## 一、整体分层架构

![Mini Agent Harness 5步分层架构](docs/images/architecture.svg)

### 目录结构

| 文件 | 所属阶段 | 核心职责 |
| :--- | :---: | :--- |
| `config.py` / `.env.example` | 基础配置 | 零依赖加载 `.env` 中的 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL` |
| `llm.py` | Step 1–2 | 裸 HTTP `POST /chat/completions`、手写 `parse_sse()` 跨分片拼装、`include_usage`、流式 `tool_calls` 增量合并 |
| `step1_chat.py` | **Step 1** | 最小流式多轮对话 + `SIGINT` 单轮取消回滚 + 防误触退出 |
| `tools.py` | Step 2 | 内置示例工具（`get_current_time`、`sleep_ms`、`calc_ctr`）与安全执行（报错一律转字符串返给模型） |
| `step2_loop.py` | **Step 2** | Tool Calling + `asyncio.gather` 并行 Agent Loop + `max_rounds` 兜底 |
| `session.py` | Step 3–4 | 单一 `session.v1.jsonl` 事件溯源（Append-Only）、事件回放 `derive_messages()`、`pending` Set 崩溃销账自愈 |
| `step3_session.py` | **Step 3** | 跨进程会话恢复（`--resume`）+ 内置 `os._exit(1)` 硬崩溃模拟器（`--simulate-crash` / `--no-repair`） |
| `pipeline.py` | Step 4 | 5 步可插拔工具治理管线：`lookup → parse → validate → approval(Lock) → timeout` |
| `compaction.py` | Step 4 | Token 估算 + 尾部保留切分 + `tool_calls` 配对边界保护 + 禁调工具交接摘要 |
| `step4_harness.py` | **Step 4** | 接入工具审批/超时管线与自动上下文压缩的完整对话入口 |
| `mcp.json` / `mcp_server_demo.py` / `mcp_client.py` | Step 5 | 零依赖手写 stdio JSON-RPC 2.0 MCP Server & Client（`initialize` / `tools/list` / `tools/call` + `instructions` 注入） |
| `subagent.py` | Step 5 | 将独立上下文、独立 Session 的 Agent Loop 封装为普通 `subagent` 工具（防递归深度限制） |
| `step5_full_agent.py` | **Step 5** | 完整合体版 Agent Harness（支持 `--trace-mcp` 实时观察原始 JSON-RPC 帧） |

---

## 二、核心原理图解

### 1. Agent Loop 执行闭环（LLM 出“点菜单”，Harness 负责执行）

LLM 本身无状态且**从不亲自执行工具**：服务端推理引擎检测到模型吐出的工具调用特殊 token 后，解析为结构化 `delta.tool_calls` 和 `finish_reason="tool_calls"` 返回给客户端，由本地 Harness 并行执行并按 `tool_call_id` 写回历史。

```mermaid
flowchart TD
    A["用户输入 (user_message)"] --> B["从 session.v1.jsonl 回放 derive_messages()"]
    B --> C["调用 LLM: POST /chat/completions<br/>携带历史 messages + tools 菜单"]
    C --> D{"返回包含 tool_calls ?"}
    D -- "否 (finish_reason=stop)" --> E["写入 assistant 最终答案<br/>结束 Loop ✅"]
    D -- "是 (finish_reason=tool_calls)" --> F["写入 assistant(tool_calls) 事件"]
    F --> G["本地并行执行 asyncio.gather<br/>经由 5 步 Pipeline: lookup→parse→validate→approval→timeout"]
    G --> H["按 tool_call_id 逐个写入 tool_result<br/>(出错/拒批/超时均转 error 字符串，不抛异常)"]
    H --> I{"round < max_rounds ?"}
    I -- "是" --> B
    I -- "否" --> J["写入 max_rounds_reached 强制终止 ⚠️"]
```

---

### 2. 两大核心不变量：JSONL 崩溃自愈 & 上下文压缩

![崩溃自愈与上下文压缩原理](docs/images/recovery_and_compaction.svg)

- **为什么崩溃不修复会直接报 `HTTP 400`？**
  OpenAI 兼容协议严格要求：`assistant(tool_calls)` 后面必须紧跟对应每个 `tool_call_id` 的 `role: "tool"` 消息。如果进程在工具结果落盘前遭遇 `kill -9` / OOM，下次恢复时 `find_incomplete_round()` 通过 `pending: set[str]` 销账定位坏轮次起点，往 jsonl 末尾追加 `turn_cancelled (rollbackToEvent)`，**保留事故现场不删旧行，回放时精准裁剪坏轮次**。
- **为什么上下文压缩必须做“配对保护”和“禁调工具”？**
  - 保头（`system prompt`）+ 压中（老历史）+ 保尾（`keep_tokens` 预算内的最近对话）；
  - 若切分点 `cut` 正好劈开了 `assistant(tool_calls)` 和它的 `tool_result`，`select_compaction_cut()` 会自动把 `cut` 前移，避免产生非法半截消息；
  - 生成摘要时显式传入 `tools=None` 且 prompt 严禁调用工具，防止模型顺手调工具导致摘要为空。

---

### 3. MCP 跨进程协议 & Subagent 上下文隔离

![MCP与Subagent架构](docs/images/mcp_and_subagent.svg)

- **MCP 的本质**：工具运行在独立子进程中，主进程通过 `stdin`/`stdout` 发送 JSON-RPC 2.0 帧完成 `initialize` → `tools/list` → `tools/call`，把服务端 `instructions` 拼进 `system_prompt`，将远端工具包装为 `mcp__<server>__<tool>` 注册进本地注册表——对 LLM 而言与本地函数毫无区别。
- **Subagent 的本质**：一个普通 `Tool`，其 `run()` 内部创建全新 `child_session` 并启动静默的独立 Agent Loop；子任务内部的多轮工具调用与脏上下文完全隔离在子 session 中，主对话只接收最终一句话 `tool_result`（并通过剔除 `subagent` 自身 + `max_depth=1` 防止无限递归）。

---

## 三、快速开始

### 1. 环境准备（Python 3.10+）

```bash
pip install -r requirements.txt
cp .env.example .env
```

编辑 `.env`，填入任意兼容 OpenAI Chat Completions 协议的接口信息（`.env` 与 `.sessions/` 已加入 `.gitignore`，不会被提交）：

```ini
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=sk-your-api-key-here
LLM_MODEL=deepseek-chat
```

> 支持 DeepSeek、通义千问（DashScope）、腾讯混元、OpenAI、本地 vLLM 等所有 OpenAI 兼容接口。

---

## 四、5 步渐进式实战与“踩坑验收”

### Step 1：裸 HTTP 流式多轮对话 + Ctrl-C 单轮取消

```bash
# 单轮流式请求与 usage 观察
python3 step1_chat.py "只回复两个字：收到"

# 多轮 REPL（输入 /history 查看完整 messages；生成中途按 Ctrl-C 验证单轮取消且不污染历史）
python3 step1_chat.py --repl
```

### Step 2：Tool Calling + 并行 Agent Loop + 出错自愈

```bash
# 1) 验证单轮并行执行（两次 sleep_ms 1500ms 总耗时 ~1500ms 而非 3000ms）
python3 step2_loop.py "同时调用两次 sleep_ms 各等待 1500 毫秒，再同时调用 get_current_time，最后告诉我结果"

# 2) 验证工具返回 error 字符串后，模型下一轮自我修正参数
python3 step2_loop.py "帮我用 calc_ctr 算点击率：先用 clicks=500, impressions=0 调一次；如果报错再改用 impressions=10000 重算"
```

### Step 3：JSONL 持久化 + 硬崩溃复现 `HTTP 400` 与自动自愈

```bash
# 1) 模拟写入 tool_calls 后、tool_result 落盘前 os._exit(1) 硬崩溃
python3 step3_session.py --simulate-crash "现在几点？"

# 2) 关闭自动修复：亲眼复现 LLM HTTP 400 (insufficient tool messages following tool_calls)
python3 step3_session.py --resume <SESSION_ID> --no-repair "你好"

# 3) 开启自动修复：自动追加 turn_cancelled(rollbackToEvent) 并无缝恢复对话
python3 step3_session.py --resume <SESSION_ID> "现在几点？"
cat .sessions/<SESSION_ID>/session.v1.jsonl
```

### Step 4：审批/超时管线 + 上下文自动压缩

```bash
# 1) 测试人工审批（输入 n 拒批）与 2000ms 超时熔断（输入 y 放行 sleep_ms 4000ms）
python3 step4_harness.py --tool-timeout-ms 2000 --repl

# 2) 调低阈值，聊 2~3 轮即触发自动上下文压缩，并用 /messages 查看交接摘要
python3 step4_harness.py --yes --compact-threshold 200 --compact-keep 60 --repl
```

### Step 5：零依赖 MCP（JSON-RPC 追踪）+ Subagent 上下文隔离

```bash
# 1) 开启 --trace-mcp 实时围观 initialize / tools/list / tools/call 原始协议帧
python3 step5_full_agent.py --yes --trace-mcp "调用 mcp__demo__echo，text 参数填 hello_mcp，然后只回复工具返回的内容"

# 2) 测试 MCP 自报错误 (isError=true)
python3 step5_full_agent.py --yes --trace-mcp "调用 mcp__demo__boom 工具，并告诉我发生了什么"

# 3) 委派 Subagent 执行多工具子任务，对比主/子两份 session.v1.jsonl 直观感受上下文隔离
python3 step5_full_agent.py --yes "请调用 subagent 工具，把任务「查一下当前时间，并计算 clicks=450, impressions=10000 的 CTR，最后用一句话汇报两个结果」委派出去，然后把子 agent 的结论告诉我"
```

**Step 5 MCP 实测协议帧输出示例：**

```text
[mcp:demo -->] {"jsonrpc": "2.0", "id": 1, "method": "initialize", ...}
[mcp:demo <--] {"jsonrpc": "2.0", "id": 1, "result": {..., "instructions": "你已接入 demo MCP 服务..."}}
[mcp:demo -->] {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
[mcp:demo <--] {"jsonrpc": "2.0", "id": 2, "result": {"tools": [{"name": "echo", ...}, {"name": "boom", ...}, {"name": "slow", ...}]}}
[mcp] demo connected | tools=3 | instructions=已注入 system_prompt
[subagent] 委派已开启: 最多 1 层, 子 agent 工具调用免审批
[tools] 7 个工具: get_current_time, sleep_ms, calc_ctr, mcp__demo__echo, mcp__demo__boom, mcp__demo__slow, subagent

[round 1/5] (derived 2 msgs, ~110 tokens)
[mcp:demo -->] {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "echo", "arguments": {"text": "hello_mcp"}}}
[mcp:demo <--] {"jsonrpc": "2.0", "id": 3, "result": {"content": [{"type": "text", "text": "echo:hello_mcp"}]}}
[tool] id=call_00_... mcp__demo__echo({"text": "hello_mcp"}) -> echo:hello_mcp

[round 2/5] (derived 4 msgs, ~159 tokens)
echo:hello_mcp
[done] rounds=2 | usage={'prompt_tokens': 939, ..., 'prompt_cache_hit_tokens': 768} | finish_reason=stop
```

---

## 五、核心工程认知与踩坑备忘

1. **`tool_calls` 与 `tool` 严格成对**：单轮取消、崩溃恢复、上下文压缩三处少保护一处都会触发 API `400`。
2. **工具报错绝不抛异常**：无论是参数校验失败、人工拒批、执行超时还是 MCP `isError`，一律转成 `error: ...` 字符串返给模型，让模型在下一轮自我修复或优雅降级。
3. **Prefix KV Cache 的降本真相**：保持 `system_prompt`、工具列表与历史前缀只追加不改写，能命中服务端前缀缓存、跳过昂贵的 **Prefill（输入预填充）** 计算；挂载过多 MCP 会显著推高 `prompt_tokens`（实验中从 495 涨到 939）。
4. **并行审批必须加锁**：`asyncio.gather` 并行执行多个工具时，审批步需用 `asyncio.Lock` 串行提问，避免终端交互互相覆盖。
5. **生产 Workflow 落地原则**：不需要重造 Harness 轮子——用 **现成 Harness + MCP / 干净的 Python CLI 脚本（手脚）+ Skill SOP（大脑）** 组合即可；固定确定性步骤写普通脚本调度，只在需要动态推理排查的节点交给 Agent。

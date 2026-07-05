# 轻量 Markdown RAG

这是一个面向 Linux 机器的轻量级 RAG 命令行项目，适合“本地放文档、远程只调用大模型 API”的场景。

它刻意不依赖以下东西：

- Docker
- 数据库
- UI 前端
- 向量库 / embedding 服务

它的工作方式很简单：

1. 递归读取目录里的 `*.md` 和 `*.txt`
2. 按标题和段落切分文档
3. 用本地 BM25 做检索
4. 只把最相关的少量上下文送给大模型 API
5. 记录 token、延迟和检索结果
6. 用 LLM judge 做轻量评测

这套项目可以在“不连外网、只有 LLM API 可用”的 Linux 机器上运行。
你只需要准备：

- 一个 Python / conda 环境
- 能安装 Python 包的内部源，或者离线 wheel 包
- 能访问的大模型 API
- 文档文件本身放在本地磁盘

## 项目结构

- [mini_md_rag.py](/mnt/d/rag/mini_md_rag.py) 是唯一 CLI 入口
- [rag_integrations/tokenlean.py](/mnt/d/rag/rag_integrations/tokenlean.py) 是 TokenLean 适配层
- [rag_integrations/headroom.py](/mnt/d/rag/rag_integrations/headroom.py) 是 Headroom 代理适配层
- [example_docs/employee_leave_policy.md](/mnt/d/rag/example_docs/employee_leave_policy.md) 是最小示例文档
- [example_eval_dataset.jsonl](/mnt/d/rag/example_eval_dataset.jsonl) 是最小评测集
- [sanguo_eval_dataset.jsonl](/mnt/d/rag/sanguo_eval_dataset.jsonl) 和 [sanguo_hard_eval_dataset.jsonl](/mnt/d/rag/sanguo_hard_eval_dataset.jsonl) 是更难的评测集

## 适用场景

这套东西适合：

- 只有一台 Linux 服务器
- 服务器不出公网
- 但可以访问公司内部 PyPI / Conda 源
- 能调用一个 OpenAI-compatible 或 Anthropic-compatible 大模型 API
- 不需要产品化，不需要 UI，不需要数据库

如果你的机器完全离线、连 API 都不能访问，那这套 RAG 只能做索引和检索，不能完成问答和评测。

## 安装

推荐使用 conda：

```bash
conda create -n mini-rag python=3.10 -y
conda activate mini-rag
```

如果公司有内部 PyPI 源，直接走内部源安装：

```bash
python3 -m pip install -r requirements-minimal-rag.txt
```

如果需要显式指定内部源，可以用你们自己的镜像地址：

```bash
python3 -m pip install --index-url https://your-internal-pypi/simple -r requirements-minimal-rag.txt
```

如果是离线 wheel 包：

```bash
python3 -m pip install --no-index --find-links /path/to/wheels -r requirements-minimal-rag.txt
```

`requirements-minimal-rag.txt` 只有两个基础依赖：

- `requests`
- `tiktoken`

`tiktoken` 不是硬依赖，但建议装上。装不上时，项目会退回到本地估算 token。

## 先跑通一遍

### 1. 建索引

```bash
python3 mini_md_rag.py --docs ./example_docs index
```

### 2. 只看检索，不调用模型

```bash
python3 mini_md_rag.py --docs ./example_docs retrieve "入职3年有多少天年假？"
```

### 3. 直接问答

如果你用的是 OpenAI-compatible API：

```bash
export OPENAI_BASE_URL="http://your-api-host/v1"
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="your-model-name"

python3 mini_md_rag.py --docs ./example_docs ask "年假怎么申请？" \
  --show-retrieval --show-sources --show-usage \
  --assembler tokenlean \
  --prompt-mode auto
```

如果你用的是 DeepSeek 的 Anthropic-compatible Messages API：

```bash
export OPENAI_BASE_URL="https://api.deepseek.com/anthropic"
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="deepseek-v4-flash"

export EVAL_BASE_URL="$OPENAI_BASE_URL"
export EVAL_API_KEY="$OPENAI_API_KEY"
export EVAL_MODEL="$OPENAI_MODEL"
```

这个模式下，脚本会走 Anthropic-compatible Messages 接口，不是 `/chat/completions`。

## 四个核心命令

### `index`

构建本地索引缓存。

```bash
python3 mini_md_rag.py --docs ./example_docs index
```

适合首次运行，或者文档改动后重建。

### `retrieve`

只做本地检索，不调用模型 API。

```bash
python3 mini_md_rag.py --docs ./example_docs retrieve "年假怎么申请？"
```

适合调检索质量，或者在 API 不可用时先看命中情况。

### `ask`

检索加生成，返回最终答案。

```bash
python3 mini_md_rag.py --docs ./example_docs ask "年假怎么申请？" \
  --show-retrieval \
  --show-sources \
  --show-usage \
  --json
```

默认会把每次问答追加写入 `data/ask_runs.jsonl`。

### `eval`

批量评测，走“检索 + 生成 + judge 打分 + 落盘”流程。

```bash
python3 mini_md_rag.py --docs ./example_docs eval \
  --dataset ./example_eval_dataset.jsonl
```

默认会写到 `data/evals/<timestamp>.json`、`.jsonl`、`.ragas.jsonl`。

## 重要环境变量

### 生成模型

```bash
export OPENAI_BASE_URL="https://api.deepseek.com/anthropic"
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="deepseek-v4-flash"
```

或者使用 OpenAI-compatible 接口：

```bash
export OPENAI_BASE_URL="http://host:port/v1"
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="your-model"
```

### 评测 judge

如果你想让评测模型和生成模型分开：

```bash
export EVAL_BASE_URL="$OPENAI_BASE_URL"
export EVAL_API_KEY="$OPENAI_API_KEY"
export EVAL_MODEL="$OPENAI_MODEL"
```

如果不单独设置 `EVAL_*`，评测会回退到生成模型配置。

### TokenLean

如果你有本地 TokenLean 仓库，默认路径是：

```bash
/tmp/tokenlean-suite/04-prompt-assembler
```

也可以显式指定：

```bash
export TOKENLEAN_PROMPT_ASSEMBLER_ROOT=/path/to/tokenlean-suite/04-prompt-assembler
```

## 功能怎么开

### 只做本地检索

用 `retrieve`。

### 本地检索 + 远程问答

用 `ask`。

### 本地检索 + 远程问答 + 记录 token

加 `--show-usage`。

### 打印检索结果

加 `--show-retrieval`。

### 打印来源文件

加 `--show-sources`。

### 只输出 JSON

加 `--json`。

### 不写问答日志

加 `--no-log`。

### 批量评测

用 `eval`。

### Headroom 代理

如果你有本地 Headroom sidecar / proxy，就传：

```bash
--headroom-base-url "http://127.0.0.1:8787/v1"
--headroom-api-key "proxy-key"
```

这个项目不会替你启动 Headroom，只会把请求发给它。

### TokenLean 组装器

如果你有本地 TokenLean checkout，就传：

```bash
--assembler tokenlean
--tokenlean-root /path/to/tokenlean-suite/04-prompt-assembler
```

如果 TokenLean 外部适配失败，代码会自动回退到本地兼容实现，仍然可跑。

## 最重要的调参旋钮

### `--prompt-mode`

可选值：

- `auto`
- `full`
- `compact`
- `headroom`

建议：

- 平时用 `auto`
- 想稳定先用 `full`
- 想省 token 试 `compact`
- 想让代理层参与压缩试 `headroom`

### `--assembler`

可选值：

- `local`
- `tokenlean`

建议：

- 只想要最稳的本地行为，用 `local`
- 想要最接近 TokenLean 语义，用 `tokenlean`

### `--token-policy`

可选值：

- `safe`
- `balanced`
- `aggressive`

这是最影响 token / 分数平衡的旋钮。

- `safe`：默认推荐，尽量保留全部证据，最不容易掉分
- `balanced`：压一点上下文，通常是性价比最好的档位
- `aggressive`：压得最狠，省 token 最多，但最容易伤召回和上下文纯度

我建议默认先用：

```bash
--token-policy balanced
```

如果题目很难，或者你更在乎答案质量，用：

```bash
--token-policy safe
```

### `--answer-style`

可选值：

- `concise`
- `normal`
- `detailed`

建议：

- 默认用 `concise`
- 如果想让答案更完整，用 `normal`
- `detailed` 适合人工阅读，但一般更费 token

### `--top-k`

控制检索返回多少个 chunk。

建议：

- `3`：更省 token
- `4` 或 `5`：通常更稳

如果你很在乎分数，不要一上来压到 `2`。

### `--context-token-budget`

只在 `compact` / `headroom` 这类模式里更明显。

建议范围：

- 省 token 但别太激进：`1800~2400`
- 想稳一点：不用传，交给 `auto`

## 推荐默认配置

如果你要的是“尽量少损失分数，同时能省一些 token”，我建议先从这个组合开始：

```bash
python3 mini_md_rag.py --docs ./example_docs ask "年假怎么申请？" \
  --assembler tokenlean \
  --prompt-mode auto \
  --token-policy balanced \
  --answer-style concise \
  --top-k 4
```

如果是复杂问题、或你看到召回掉了，就改成：

```bash
--token-policy safe --top-k 5
```

如果是特别想压 token 的机器，再试：

```bash
--token-policy aggressive --top-k 3
```

## Headroom 和 TokenLean 怎么理解

这两个项目在这套 RAG 里是分层的。

### TokenLean

TokenLean 负责“怎么把 prompt 组得更稳、更容易缓存、更少浪费 token”。

它更像 prompt assembler，而不是检索器。

### Headroom

Headroom 负责“代理 / 传输 / 压缩”这一层。

它更像 sidecar / proxy，而不是 prompt assembler。

### 组合方式

推荐理解成：

`TokenLean -> Headroom proxy -> LLM`

也就是：

- TokenLean 先把输入组织好
- Headroom 再在传输层做压缩或缓存相关处理
- 最终发给大模型 API

如果你没有 Headroom，本项目也能单独跑。
如果你没有 TokenLean，本项目也能单独跑。

## 问答输出里有什么

`ask --json` 的结果里通常会包含：

- `question`
- `answer`
- `retrieved_chunks`
- `token_usage`
- `latency_ms`
- `prompt_plan`
- `generation_transport`

`generation_transport.transport_layer` 会告诉你是：

- `direct`
- `headroom_proxy`

`token_usage` 如果 API 有返回就直接用 API 数值；如果没有，就本地估算。

## 评测数据格式

评测集是 `jsonl`，一行一个样本。

每个样本至少要有：

- `question`

可选字段：

- `reference_answer`
- `expected_sources`
- `tags`

示例：

```json
{"question":"桃园结义的三人分别是谁？","reference_answer":"桃园结义的三人是刘备、关羽、张飞。","expected_sources":["三国演义.txt"],"tags":["人物","桃园结义"]}
```

## 评测怎么跑

### 最小评测

```bash
export EVAL_BASE_URL="$OPENAI_BASE_URL"
export EVAL_API_KEY="$OPENAI_API_KEY"
export EVAL_MODEL="$OPENAI_MODEL"

python3 mini_md_rag.py --docs ./example_docs eval \
  --dataset ./example_eval_dataset.jsonl \
  --assembler tokenlean
```

### 推荐评测配置

如果你想比较稳一点，先用：

```bash
python3 mini_md_rag.py --docs ./example_docs eval \
  --dataset ./example_eval_dataset.jsonl \
  --assembler tokenlean \
  --token-policy balanced \
  --answer-style concise \
  --top-k 4
```

### 更省 token 的评测

```bash
python3 mini_md_rag.py --docs ./example_docs eval \
  --dataset ./example_eval_dataset.jsonl \
  --assembler tokenlean \
  --token-policy aggressive \
  --answer-style concise \
  --top-k 3
```

### 更稳的评测

```bash
python3 mini_md_rag.py --docs ./example_docs eval \
  --dataset ./example_eval_dataset.jsonl \
  --assembler tokenlean \
  --token-policy safe \
  --answer-style concise \
  --top-k 5
```

## 评测输出怎么看

每次 `eval` 会生成三类文件：

- `data/evals/<timestamp>.json`
- `data/evals/<timestamp>.jsonl`
- `data/evals/<timestamp>.ragas.jsonl`

其中：

- `.json` 是汇总结果
- `.jsonl` 是逐题结果
- `.ragas.jsonl` 是后续接 Ragas 的兼容导出

评测汇总里常见字段：

- `mean_answer_relevance`
- `mean_faithfulness`
- `mean_answer_correctness`
- `retrieval_hit_rate`
- `generation_token_usage`
- `judge_token_usage`

## 什么时候该怎么调

### 目标是少掉分

优先顺序建议是：

1. 保持 `--answer-style concise`
2. 用 `--token-policy balanced` 或 `safe`
3. 把 `--top-k` 保持在 `4` 或 `5`
4. 只在确认不掉分后再试 `aggressive`

### 目标是尽量省 token

优先顺序建议是：

1. 先把 `--answer-style` 设成 `concise`
2. 再试 `balanced`
3. 再把 `--top-k` 从 `5` 降到 `4` 或 `3`
4. 最后才考虑 `aggressive`

### 目标是最接近原生 TokenLean / Headroom

优先顺序建议是：

1. `--assembler tokenlean`
2. 需要 proxy 时加 `--headroom-base-url`
3. 不要在本地再手工加一层额外压缩

## 常见问题

### 1. 没有外网还能不能用

可以，只要：

- 文档是本地文件
- Python 包能从内部源安装
- LLM API 可以访问

### 2. 需要 Docker 吗

不需要。

### 3. 需要数据库吗

不需要。

### 4. 需要 UI 吗

不需要。

### 5. `ask` 和 `eval` 有什么区别

`ask` 是单次问答。

`eval` 是批量跑题、打分、落盘。

### 6. 为什么有时 `auto` 会选 `full`

因为 `auto` 会根据问题复杂度和 token 估计决定是否值得压缩。

如果它判断压缩收益不大，就会保守地选 `full`。

### 7. 为什么评测里会有 judge 分数

因为这个项目不是只看最终回答字面，而是看：

- 回答是否切题
- 是否被上下文支持
- 有参考答案时是否与参考答案一致

## 一个完整示例

```bash
conda create -n mini-rag python=3.10 -y
conda activate mini-rag
python3 -m pip install -r requirements-minimal-rag.txt

export OPENAI_BASE_URL="https://api.deepseek.com/anthropic"
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="deepseek-v4-flash"
export EVAL_BASE_URL="$OPENAI_BASE_URL"
export EVAL_API_KEY="$OPENAI_API_KEY"
export EVAL_MODEL="$OPENAI_MODEL"

python3 mini_md_rag.py --docs ./example_docs index
python3 mini_md_rag.py --docs ./example_docs retrieve "年假怎么申请？"
python3 mini_md_rag.py --docs ./example_docs ask "年假怎么申请？" \
  --assembler tokenlean \
  --prompt-mode auto \
  --token-policy balanced \
  --answer-style concise \
  --show-retrieval --show-sources --show-usage
python3 mini_md_rag.py --docs ./example_docs eval \
  --dataset ./example_eval_dataset.jsonl \
  --assembler tokenlean \
  --token-policy balanced \
  --answer-style concise
```

## 你可以怎么理解这份项目

如果只用一句话概括，它是一个：

- 本地文档
- 本地检索
- 远程大模型问答
- 远程 judge 评测
- 轻量 token 统计
- 可选 TokenLean / Headroom 接入

的命令行 RAG 工具。

它的目标不是“做成一个完整产品”，而是“让你在一台普通 Linux 机器上，把文档问答、token 统计、评测回归都先跑起来”。


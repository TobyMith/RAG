# Minimal Markdown RAG

Lightweight command-line RAG for Linux machines that have local documents and access to an LLM API, but do not need Docker, a database, a UI, or an embedding service.

The full usage guide lives in [README_MINI_RAG.md](README_MINI_RAG.md).

## Quick Start

```bash
python3 -m pip install -r requirements-minimal-rag.txt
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

## Core Environment Variables

```bash
export OPENAI_BASE_URL="https://api.deepseek.com/anthropic"
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="deepseek-v4-flash"
export EVAL_BASE_URL="$OPENAI_BASE_URL"
export EVAL_API_KEY="$OPENAI_API_KEY"
export EVAL_MODEL="$OPENAI_MODEL"
```

## Main Features

- Local document indexing and retrieval
- OpenAI-compatible and Anthropic-compatible API support
- Token usage tracking
- Ask logging to `data/ask_runs.jsonl`
- Batch eval with per-sample JSONL output
- Optional TokenLean prompt assembly
- Optional Headroom proxy / sidecar integration

## Recommended Defaults

- `--assembler tokenlean`
- `--prompt-mode auto`
- `--token-policy balanced`
- `--answer-style concise`
- `--top-k 4`


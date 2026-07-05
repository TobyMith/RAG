#!/usr/bin/env python3
"""
Minimal text RAG CLI.

Features:
- Read markdown or text files from a directory recursively
- Split documents into heading-aware chunks
- Retrieve relevant chunks with a tiny BM25 implementation
- Call OpenAI-compatible chat completion APIs or Anthropic-compatible Messages APIs
- Track token usage and latency
- Evaluate RAG outputs with lightweight LLM-as-a-judge metrics

This intentionally avoids vector databases, Docker, and UI layers.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import requests

from rag_integrations.headroom import resolve_headroom_transport
from rag_integrations.tokenlean import build_tokenlean_plan

try:
    import tiktoken
except ImportError:  # pragma: no cover - handled at runtime
    tiktoken = None


CHINESE_RE = re.compile(r"[\u4e00-\u9fff]+")
WORD_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)
JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
DEFAULT_ASK_LOG = "./data/ask_runs.jsonl"
DEFAULT_INDEX = "./data/mini_md_rag_index.json"
DEFAULT_EVAL_DIR = "./data/evals"
DEFAULT_REQUEST_TIMEOUT = 120
DEFAULT_REQUEST_MAX_RETRIES = 2
PROMPT_LAYOUTS = ("full", "compact", "headroom")
PROMPT_MODES = ("auto",) + PROMPT_LAYOUTS
PROMPT_ASSEMBLERS = ("local", "tokenlean")
TOKEN_POLICIES = ("safe", "balanced", "aggressive")
ANSWER_STYLES = ("concise", "normal", "detailed")
DEFAULT_CACHE_PREFIX_MIN_TOKENS = 1024
DEFAULT_TOKENLEAN_ROOT = Path("/tmp/tokenlean-suite/04-prompt-assembler")
TOKENLEAN_ROOT_ENV = "TOKENLEAN_PROMPT_ASSEMBLER_ROOT"
SYSTEM_PROMPT = (
    "你是一个严谨的文档问答助手。请只根据给定资料回答。"
    "如果资料不足以回答，就明确说“资料里没有足够信息”。"
    "请优先使用最直接支持答案的证据，避免复述无关细节。"
    "尽量给出简洁、直接的答案，并在结尾列出引用的文件名。"
)
ANSWER_STYLE_PROMPTS = {
    "concise": "回答控制：默认用 1-3 句话直接回答；只保留必要事实和引用，不展开背景。",
    "normal": "回答控制：完整回答问题，但避免无关展开；必要时用简短条目组织。",
    "detailed": "回答控制：在资料支持的范围内给出更充分解释；仍然不要添加资料外信息。",
}


@dataclass
class Chunk:
    chunk_id: str
    source: str
    heading: str
    text: str


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def append_jsonl(path: Path, item: Dict[str, Any]) -> None:
    ensure_parent(path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def write_json(path: Path, item: Any) -> None:
    ensure_parent(path)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(path)


def write_jsonl(path: Path, items: Sequence[Dict[str, Any]]) -> None:
    ensure_parent(path)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    temp_path.replace(path)


def tokenize(text: str) -> List[str]:
    tokens: List[str] = []
    lowered = text.lower()
    tokens.extend(WORD_RE.findall(lowered))
    for phrase in CHINESE_RE.findall(lowered):
        if len(phrase) == 1:
            tokens.append(phrase)
            continue
        tokens.extend(list(phrase))
        tokens.extend(phrase[i : i + 2] for i in range(len(phrase) - 1))
    return tokens


def stable_chunk_key(chunk: Dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(chunk.get("source") or ""),
        str(chunk.get("heading") or ""),
        str(chunk.get("chunk_id") or ""),
    )


def infer_provider_name(model: str = "", base_url: str = "") -> str:
    haystack = f"{model} {base_url}".lower()
    if "deepseek" in haystack:
        return "deepseek"
    if "anthropic" in haystack or "claude" in haystack:
        return "anthropic"
    if "gemini" in haystack:
        return "gemini"
    if "openai" in haystack or "gpt" in haystack:
        return "openai"
    return "unknown"


def prompt_prefix_min_tokens(model: str = "", base_url: str = "") -> int:
    provider = infer_provider_name(model, base_url)
    if provider == "deepseek":
        return 0
    return DEFAULT_CACHE_PREFIX_MIN_TOKENS


TOKENLEAN_ROLE_ORDER = {"tools": 0, "system": 1, "messages": 2}
TOKENLEAN_STABILITY_NAME = ["STATIC", "SESSION", "ROLLING", "VOLATILE"]
TOKENLEAN_VOLATILE_MARKERS = [
    (re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}"), "ISO timestamp"),
    (re.compile(r"\bDate\.now\b|\$\(\s*date\b|`date\b", re.IGNORECASE), "date call"),
    (re.compile(r"\{\{\s*(date|now|today|time|timestamp)\s*\}\}", re.IGNORECASE), "date placeholder"),
    (re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE), "uuid"),
    (re.compile(r"\{\{\s*(uuid|session_id|sessionId|nonce|random|request_id)\s*\}\}", re.IGNORECASE), "random id placeholder"),
]
TOKENLEAN_STABILITY = {"STATIC": 0, "SESSION": 1, "ROLLING": 2, "VOLATILE": 3}


def tokenlean_hash_id(text: str) -> str:
    h = 5381
    for ch in text:
        h = ((h << 5) + h + ord(ch)) & 0xFFFFFFFF
    return f"h{h:x}"


def tokenlean_scan_volatile(text: Any) -> List[str]:
    candidate = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False, sort_keys=True)
    hits = []
    for pattern, reason in TOKENLEAN_VOLATILE_MARKERS:
        if pattern.search(candidate):
            hits.append(reason)
    return hits


def tokenlean_normalize_retrieved(retrieved: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    arr: List[Dict[str, Any]] = []
    for chunk in retrieved or []:
        if isinstance(chunk, str):
            text = chunk
            arr.append({"id": tokenlean_hash_id(text), "chunk_id": tokenlean_hash_id(text), "text": text})
            continue
        text = str(chunk.get("text") or "")
        chunk_id = str(chunk.get("id") or chunk.get("chunk_id") or tokenlean_hash_id(text))
        arr.append(
            {
                "id": chunk_id,
                "chunk_id": chunk_id,
                "text": text,
                "source": chunk.get("source"),
                "heading": chunk.get("heading"),
                "score": chunk.get("score"),
                "rank": chunk.get("rank"),
            }
        )

    seen = set()
    deduped: List[Dict[str, Any]] = []
    for chunk in arr:
        if chunk["id"] in seen:
            continue
        seen.add(chunk["id"])
        deduped.append(chunk)
    deduped.sort(key=lambda item: item["id"])
    return deduped


def tokenlean_build_kb_index(retrieved: Sequence[Dict[str, Any]]) -> str:
    lines = []
    for idx, chunk in enumerate(retrieved, start=1):
        source = chunk.get("source") or ""
        heading = chunk.get("heading") or ""
        lines.append(f"{idx}. {chunk['id']} | {source} | {heading}")
    return "\n".join(lines)


def tokenlean_select_retrieved_chunks(retrieved: Sequence[Dict[str, Any]], context_token_budget: Optional[int] = None) -> List[Dict[str, Any]]:
    items = [dict(chunk) for chunk in retrieved or []]
    if len(items) <= 2:
        return items

    scored = [chunk for chunk in items if isinstance(chunk.get("score"), (int, float))]
    if not scored:
        return items[:3]

    ranked = sorted(
        items,
        key=lambda chunk: (
            -float(chunk.get("score") or 0.0) if isinstance(chunk.get("score"), (int, float)) else 0.0,
            str(chunk.get("id") or chunk.get("chunk_id") or ""),
        ),
    )
    top_score = max(float(chunk.get("score") or 0.0) for chunk in scored)
    if top_score <= 0:
        return ranked[:3]

    if context_token_budget is not None and context_token_budget > 0:
        cap = 4 if context_token_budget >= 360 else 3 if context_token_budget >= 220 else 2
    else:
        cap = 2

    threshold = top_score * (0.62 if len(items) > 3 else 0.5)
    selected: List[Dict[str, Any]] = []
    for chunk in ranked:
        score = float(chunk.get("score") or 0.0) if chunk.get("score") is not None else 0.0
        if chunk.get("score") is None or score >= threshold:
            selected.append(chunk)
        if len(selected) >= cap:
            break

    if not selected:
        selected = ranked[: min(cap, len(ranked))]
    return selected


def tokenlean_assemble(segments: Sequence[Dict[str, Any]], provider: str = "", min_prefix_tokens: Optional[int] = None) -> Dict[str, Any]:
    resolved_min = 0 if min_prefix_tokens is None else min_prefix_tokens
    ordered = sorted(
        [dict(seg) for seg in segments],
        key=lambda seg: (TOKENLEAN_ROLE_ORDER.get(seg.get("role"), 99), TOKENLEAN_STABILITY.get(str(seg.get("stability")).upper(), 99)),
    )

    seam = 0
    for idx, seg in enumerate(ordered):
        stability_name = str(seg.get("stability")).upper()
        if TOKENLEAN_STABILITY.get(stability_name, 99) <= TOKENLEAN_STABILITY["SESSION"]:
            seam = idx + 1
        else:
            break

    prefix = ordered[:seam]
    tail = ordered[seam:]
    leaks: List[Dict[str, Any]] = []
    for seg in prefix:
        reasons = tokenlean_scan_volatile(seg.get("text") or "")
        if reasons:
            leaks.append({"id": seg.get("id"), "reasons": reasons})

    breakpoints: List[Dict[str, Any]] = []
    if prefix:
        last_static = -1
        for idx, seg in enumerate(prefix):
            if str(seg.get("stability")).upper() == "STATIC":
                last_static = idx
        if last_static >= 0 and last_static < len(prefix) - 1:
            breakpoints.append({"afterIndex": last_static, "kind": "static/session seam"})
        breakpoints.append({"afterIndex": len(prefix) - 1, "kind": "prefix/volatile seam"})

    prefix_tokens = sum(estimate_tokens_for_text(str(seg.get("text") or ""), provider or "cl100k_base") for seg in prefix)
    tail_tokens = sum(estimate_tokens_for_text(str(seg.get("text") or ""), provider or "cl100k_base") for seg in tail)
    below_min = prefix_tokens < resolved_min

    return {
        "ordered": ordered,
        "prefix": prefix,
        "tail": tail,
        "breakpoints": breakpoints,
        "leaks": leaks,
        "prefixTokens": prefix_tokens,
        "tailTokens": tail_tokens,
        "belowMin": below_min,
        "cacheable": bool(prefix) and not leaks and not below_min,
        "minPrefixTokens": resolved_min,
    }


def tokenlean_report_assembly(plan: Dict[str, Any]) -> str:
    lines = [
        "# prompt assembly plan",
        f"prefix (cacheable):  {len(plan.get('prefix', []))} segment(s), ~{plan.get('prefixTokens')} tokens",
        f"tail (volatile):     {len(plan.get('tail', []))} segment(s), ~{plan.get('tailTokens')} tokens",
        "breakpoints:         "
        + (
            ", ".join(f"after #{bp.get('afterIndex')} ({bp.get('kind')})" for bp in plan.get("breakpoints", []))
            if plan.get("breakpoints")
            else "none"
        ),
        f"cacheable prefix:    {'YES' if plan.get('cacheable') else 'NO'}",
    ]
    if plan.get("belowMin"):
        lines.append("  ⚠ prefix below provider minimum (~1024 tok) — too short to cache")
    if plan.get("leaks"):
        lines.append("  ✗ volatile content leaking into the cached prefix:")
        for leak in plan.get("leaks", []):
            lines.append(f"     - {leak.get('id')}: {', '.join(leak.get('reasons', []))}  → move after the breakpoint")
    lines.append("")
    lines.append("order (most-stable first):")
    ordered = plan.get("ordered", [])
    prefix_len = len(plan.get("prefix", []))
    for idx, seg in enumerate(ordered):
        seam = "  ── breakpoint ──\n" if idx == prefix_len else ""
        stability = str(seg.get("stability")).upper()
        lines.append(f"{seam}  {idx}. [{seg.get('role')}/{stability}] {seg.get('id')}  (~{estimate_tokens_for_text(str(seg.get('text') or ''), 'cl100k_base')} tok)")
    return "\n".join(lines)


def resolve_tokenlean_root(value: Optional[str]) -> Optional[Path]:
    candidate = env_or_value(value, TOKENLEAN_ROOT_ENV)
    if candidate:
        path = Path(candidate).expanduser()
        if path.exists():
            return path
    if DEFAULT_TOKENLEAN_ROOT.exists():
        return DEFAULT_TOKENLEAN_ROOT
    return None


def run_tokenlean_plan(
    question: str,
    top_chunks: Sequence[Dict[str, Any]],
    model: str,
    context_token_budget: Optional[int],
    tokenlean_root: Optional[str],
    token_policy: str = "safe",
    answer_style: str = "concise",
) -> Optional[Dict[str, Any]]:
    return build_tokenlean_plan(
        question=question,
        top_chunks=top_chunks,
        model=model,
        context_token_budget=context_token_budget,
        tokenlean_root=tokenlean_root,
        system_prompt=build_system_prompt(answer_style),
        estimate_tokens_for_text=estimate_tokens_for_text,
        token_policy=token_policy,
    )


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_documents(root: Path) -> Dict[str, str]:
    docs: Dict[str, str] = {}
    patterns = ("*.md", "*.txt")
    paths = []
    for pattern in patterns:
        paths.extend(root.rglob(pattern))
    for path in sorted({p for p in paths if p.is_file()}):
        docs[str(path.relative_to(root))] = normalize_text(path.read_text(encoding="utf-8"))
    return docs


def split_markdown(source: str, text: str, chunk_size: int = 1200, overlap: int = 150) -> List[Chunk]:
    sections: List[tuple[str, str]] = []
    current_heading = source
    current_lines: List[str] = []

    for line in text.splitlines():
        if line.startswith("#"):
            if current_lines:
                sections.append((current_heading, "\n".join(current_lines).strip()))
                current_lines = []
            current_heading = line.lstrip("#").strip() or source
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_heading, "\n".join(current_lines).strip()))

    chunks: List[Chunk] = []
    chunk_idx = 0
    for heading, body in sections:
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        current = ""
        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
            if len(candidate) <= chunk_size:
                current = candidate
                continue
            if current:
                chunks.append(
                    Chunk(
                        chunk_id=f"{source}#{chunk_idx}",
                        source=source,
                        heading=heading,
                        text=current,
                    )
                )
                chunk_idx += 1
                tail = current[-overlap:] if overlap > 0 else ""
                current = f"{tail}\n\n{paragraph}".strip() if tail else paragraph
            else:
                start = 0
                while start < len(paragraph):
                    part = paragraph[start : start + chunk_size]
                    chunks.append(
                        Chunk(
                            chunk_id=f"{source}#{chunk_idx}",
                            source=source,
                            heading=heading,
                            text=part,
                        )
                    )
                    chunk_idx += 1
                    start += max(chunk_size - overlap, 1)
                current = ""
        if current:
            chunks.append(
                Chunk(
                    chunk_id=f"{source}#{chunk_idx}",
                    source=source,
                    heading=heading,
                    text=current,
                )
            )
            chunk_idx += 1
    return chunks


class BM25Index:
    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(chunk.text) for chunk in self.chunks]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl = sum(self.doc_lengths) / max(len(self.doc_lengths), 1)
        self.df: Dict[str, int] = {}
        self.term_freqs: List[Dict[str, int]] = []
        for tokens in self.doc_tokens:
            tf: Dict[str, int] = {}
            seen = set()
            for token in tokens:
                tf[token] = tf.get(token, 0) + 1
                if token not in seen:
                    self.df[token] = self.df.get(token, 0) + 1
                    seen.add(token)
            self.term_freqs.append(tf)

    def score(self, query: str) -> List[tuple[float, Chunk]]:
        query_tokens = tokenize(query)
        total_docs = len(self.chunks)
        scores: List[tuple[float, Chunk]] = []
        for idx, chunk in enumerate(self.chunks):
            score = 0.0
            tf = self.term_freqs[idx]
            doc_length = self.doc_lengths[idx] or 1
            for token in query_tokens:
                df = self.df.get(token, 0)
                if df == 0:
                    continue
                idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
                freq = tf.get(token, 0)
                if freq == 0:
                    continue
                numerator = freq * (self.k1 + 1)
                denominator = freq + self.k1 * (1 - self.b + self.b * doc_length / max(self.avgdl, 1))
                score += idf * numerator / denominator
            if score > 0:
                scores.append((score, chunk))
        scores.sort(key=lambda item: item[0], reverse=True)
        return scores


def build_chunks(docs_dir: Path) -> List[Chunk]:
    docs = read_documents(docs_dir)
    if not docs:
        raise FileNotFoundError(f"No .md or .txt files found under {docs_dir}")
    chunks: List[Chunk] = []
    for source, text in docs.items():
        chunks.extend(split_markdown(source, text))
    return chunks


def select_relevant_lines(question: str, text: str, max_lines: int = 6) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return select_relevant_spans(question, text, max_spans=max_lines)

    q_tokens = set(tokenize(question))
    scored: List[tuple[int, int, str]] = []
    for idx, line in enumerate(lines):
        line_tokens = set(tokenize(line))
        overlap = len(q_tokens & line_tokens)
        if overlap:
            scored.append((overlap, idx, line))

    if not scored:
        if len(lines) <= max_lines:
            return "\n".join(lines)
        head = lines[: max(2, max_lines // 2)]
        tail = lines[-max(2, max_lines // 2) :]
        merged = head + (["..."] if len(lines) > max_lines else []) + tail
        return "\n".join(merged)

    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen_indexes = []
    for _, idx, _ in scored[:max_lines]:
        chosen_indexes.extend([idx - 1, idx, idx + 1])
    seen = set()
    ordered_lines: List[str] = []
    for idx in sorted(set(i for i in chosen_indexes if 0 <= i < len(lines))):
        if idx not in seen:
            line = lines[idx]
            if len(line) > 400:
                line = select_relevant_spans(question, line, max_spans=3)
            ordered_lines.append(line)
            seen.add(idx)
    if len(ordered_lines) > max_lines:
        ordered_lines = ordered_lines[:max_lines]
    return "\n".join(ordered_lines)


def select_relevant_spans(question: str, text: str, max_spans: int = 6) -> str:
    spans = [span.strip() for span in re.split(r"(?<=[。！？!?；;])", text) if span.strip()]
    if not spans:
        return text.strip()

    q_tokens = set(tokenize(question))
    scored: List[tuple[int, int, str]] = []
    for idx, span in enumerate(spans):
        span_tokens = set(tokenize(span))
        overlap = len(q_tokens & span_tokens)
        if overlap:
            scored.append((overlap, idx, span))

    if not scored:
        if len(spans) <= max_spans:
            return "".join(spans)
        head = spans[: max(2, max_spans // 2)]
        tail = spans[-max(2, max_spans // 2) :]
        merged = head + (["..."] if len(spans) > max_spans else []) + tail
        return "".join(merged)

    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen_indexes = []
    for _, idx, _ in scored[:max_spans]:
        chosen_indexes.extend([idx - 1, idx, idx + 1])
    kept = []
    for idx in sorted(set(i for i in chosen_indexes if 0 <= i < len(spans))):
        kept.append(spans[idx])
        if len(kept) >= max_spans:
            break
    return "".join(kept)


def compress_chunk_text(question: str, chunk: Dict[str, Any], mode: str) -> str:
    text = str(chunk.get("text") or "")
    if mode == "full":
        return text
    if mode == "compact":
        return select_relevant_lines(question, text, max_lines=8)
    if mode == "headroom":
        shortened = select_relevant_lines(question, text, max_lines=5)
        if len(shortened) > 1400:
            shortened = select_relevant_spans(question, shortened, max_spans=4)
        return shortened
    raise ValueError(f"Unsupported prompt mode: {mode}")


def normalize_prompt_chunks(
    top_chunks: Sequence[Dict[str, Any]],
    assembler: str = "local",
    mode: str = "full",
) -> List[Dict[str, Any]]:
    chunks = [dict(chunk) for chunk in top_chunks]
    if assembler not in PROMPT_ASSEMBLERS:
        assembler = "local"

    should_normalize = assembler == "tokenlean" or mode != "full"
    if not should_normalize:
        return chunks

    ordered = sorted(chunks, key=stable_chunk_key)
    deduped: List[Dict[str, Any]] = []
    seen = set()
    for chunk in ordered:
        key = stable_chunk_key(chunk)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(chunk)
    return deduped


def build_system_prompt(answer_style: str = "concise") -> str:
    style_prompt = ANSWER_STYLE_PROMPTS.get(answer_style, ANSWER_STYLE_PROMPTS["concise"])
    return SYSTEM_PROMPT + style_prompt


def render_context_section(index: int, chunk: Dict[str, Any], chunk_text: str) -> str:
    return (
        f"[资料{index}] 文件: {chunk['source']}\n"
        f"标题: {chunk['heading']}\n"
        f"内容:\n{chunk_text}"
    )


def build_prompt_plan(
    question: str,
    top_chunks: Sequence[Dict[str, Any]],
    mode: str = "full",
    model: str = "",
    context_token_budget: Optional[int] = None,
    assembler: str = "local",
    tokenlean_root: Optional[str] = None,
    prefer_raw_context: bool = False,
    token_policy: str = "safe",
    answer_style: str = "concise",
) -> Dict[str, Any]:
    if mode not in PROMPT_LAYOUTS:
        raise ValueError(f"Unsupported prompt mode: {mode}")
    if assembler not in PROMPT_ASSEMBLERS:
        assembler = "local"
    if token_policy not in TOKEN_POLICIES:
        token_policy = "safe"
    if answer_style not in ANSWER_STYLES:
        answer_style = "concise"

    tokenlean_external = (
        run_tokenlean_plan(question, top_chunks, model, context_token_budget, tokenlean_root, token_policy, answer_style)
        if assembler == "tokenlean"
        else None
    )
    normalized_chunks = (
        tokenlean_external.get("selected_retrieved", tokenlean_external.get("normalized_retrieved", []))
        if tokenlean_external and tokenlean_external.get("normalized_retrieved") is not None
        else normalize_prompt_chunks(top_chunks, assembler=assembler, mode=mode)
    )
    context_parts: List[str] = []
    selected_chunks: List[Dict[str, Any]] = []
    used_budget = 0
    encoder_model = model or "cl100k_base"

    include_tokenlean_index = bool(tokenlean_external and tokenlean_external.get("kb_index") and len(tokenlean_external.get("selected_retrieved") or []) > 2)
    pinned_context_tokens = 0
    if include_tokenlean_index:
        kb_index_section = f"[导航索引]\n{tokenlean_external.get('kb_index') or ''}"
        pinned_context_tokens = estimate_tokens_for_text(kb_index_section, encoder_model)
        context_parts.append(kb_index_section)
        selected_chunks.append(
            {
                "rank": 0,
                "chunk_id": "kb-index",
                "source": "tokenlean",
                "heading": "导航索引",
                "section_tokens": pinned_context_tokens,
                "pinned": True,
            }
        )

    for idx, chunk in enumerate(normalized_chunks, start=1):
        chunk_text = chunk.get("text", "") if prefer_raw_context and assembler == "tokenlean" else compress_chunk_text(question, chunk, mode)
        section = render_context_section(idx, chunk, chunk_text)
        section_tokens = estimate_tokens_for_text(section, encoder_model)
        if context_token_budget is not None and mode != "full" and token_policy != "safe":
            if context_parts and used_budget + section_tokens > context_token_budget:
                break
            if not context_parts and section_tokens > context_token_budget:
                budget_chars = max(context_token_budget * 4, 200)
                section = section[:budget_chars]
                section_tokens = estimate_tokens_for_text(section, encoder_model)
            used_budget += section_tokens
        context_parts.append(section)
        selected_chunks.append(
            {
                "rank": idx,
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "heading": chunk["heading"],
                "section_tokens": section_tokens,
            }
        )

    context = "\n\n".join(context_parts)
    user_prompt = f"资料:\n{context}\n\n问题: {question}" if context else f"问题: {question}"
    messages = build_messages(user_prompt, answer_style=answer_style)
    system_prompt = build_system_prompt(answer_style)
    prompt_token_estimate = estimate_tokens_for_messages(messages, encoder_model)
    stable_prefix_token_estimate = estimate_tokens_for_text(system_prompt, encoder_model)
    volatile_tail_token_estimate = max(prompt_token_estimate - stable_prefix_token_estimate, 0)
    provider_guess = infer_provider_name(model)
    cache_prefix_min_tokens = prompt_prefix_min_tokens(model)
    cacheable_estimate = stable_prefix_token_estimate >= cache_prefix_min_tokens

    segments = [
        {
            "id": "system",
            "role": "system",
            "scope": "tenant",
            "stability": "static",
            "token_estimate": stable_prefix_token_estimate,
        },
    ]
    for section in selected_chunks:
        segments.append(
            {
                "id": f"retrieved:{section['chunk_id']}",
                "role": "messages",
                "scope": "request",
                "stability": "volatile",
                "token_estimate": section["section_tokens"],
                "chunk_id": section["chunk_id"],
                "source": section["source"],
                "heading": section["heading"],
            }
        )
    segments.append(
        {
            "id": "question",
            "role": "messages",
            "scope": "request",
            "stability": "volatile",
            "token_estimate": estimate_tokens_for_text(question, encoder_model),
        }
    )

    breakpoints = [{"after": "system", "kind": "static/volatile seam"}]
    if selected_chunks:
        breakpoints.append({"after": "context", "kind": "evidence/question seam"})

    diagnostics = {
        "assembler": assembler,
        "assembler_backend": tokenlean_external.get("backend") if tokenlean_external else "builtin",
        "provider_guess": provider_guess,
        "cache_strategy": (
            "tokenlean-planrag"
            if tokenlean_external and tokenlean_external.get("used_plan_rag")
            else "tokenlean-assembled"
            if tokenlean_external
            else ("stable-id-order-deduped" if assembler == "tokenlean" or mode != "full" else "score-order")
        ),
        "prompt_mode": mode,
        "token_policy": token_policy,
        "answer_style": answer_style,
        "requested_context_token_budget": context_token_budget,
        "normalized_chunk_ids": [chunk["chunk_id"] for chunk in (tokenlean_external.get("normalized_retrieved", []) if tokenlean_external else normalized_chunks)],
        "selected_retrieved_chunk_ids": [chunk["id"] for chunk in tokenlean_external.get("selected_retrieved", [])] if tokenlean_external else [],
        "dropped_chunk_ids": tokenlean_external.get("dropped_chunk_ids", []) if tokenlean_external else [],
        "selected_chunk_ids": [entry["chunk_id"] for entry in selected_chunks],
        "selected_chunk_count": len(selected_chunks),
        "normalized_chunk_count": len(tokenlean_external.get("normalized_retrieved", [])) if tokenlean_external else len(normalized_chunks),
        "stable_prefix_token_estimate": tokenlean_external.get("plan", {}).get("prefixTokens", stable_prefix_token_estimate) if tokenlean_external else stable_prefix_token_estimate,
        "volatile_tail_token_estimate": tokenlean_external.get("plan", {}).get("tailTokens", volatile_tail_token_estimate) if tokenlean_external else volatile_tail_token_estimate,
        "prompt_token_estimate": prompt_token_estimate,
        "pinned_context_token_estimate": pinned_context_tokens,
        "context_token_estimate": used_budget,
        "cacheable_prefix_min_tokens": cache_prefix_min_tokens,
        "cacheable_estimate": tokenlean_external.get("plan", {}).get("cacheable", cacheable_estimate) if tokenlean_external else cacheable_estimate,
        "normalized_for_cache": assembler == "tokenlean" or mode != "full",
        "tokenlean_root": tokenlean_external.get("root") if tokenlean_external else None,
        "tokenlean_external_error": tokenlean_external.get("external_error") if tokenlean_external else None,
        "tokenlean_plan": tokenlean_external.get("plan") if tokenlean_external else None,
        "tokenlean_report": tokenlean_external.get("report") if tokenlean_external else None,
        "tokenlean_used_plan_rag": tokenlean_external.get("used_plan_rag") if tokenlean_external else False,
        "context_strategy": (
            "tokenlean-pinned-index"
            if include_tokenlean_index
            else ("tokenlean-minimal" if tokenlean_external else ("local-compressed" if mode != "full" else "raw-full"))
        ),
    }

    return {
        "assembler": assembler,
        "mode": mode,
        "model": model,
        "question": question,
        "context_token_budget": context_token_budget,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "prompt": user_prompt,
        "messages": messages,
        "context": context,
        "normalized_chunks": normalized_chunks,
        "selected_chunks": selected_chunks,
        "segments": segments,
        "breakpoints": breakpoints,
        "diagnostics": diagnostics,
    }


def summarize_prompt_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    diagnostics = plan.get("diagnostics") or {}
    return {
        "assembler": plan.get("assembler"),
        "assembler_backend": diagnostics.get("assembler_backend"),
        "mode": plan.get("mode"),
        "model": plan.get("model"),
        "token_policy": diagnostics.get("token_policy"),
        "answer_style": diagnostics.get("answer_style"),
        "context_token_budget": plan.get("context_token_budget"),
        "provider_guess": diagnostics.get("provider_guess"),
        "cache_strategy": diagnostics.get("cache_strategy"),
        "normalized_chunk_ids": diagnostics.get("normalized_chunk_ids", []),
        "selected_chunk_ids": diagnostics.get("selected_chunk_ids", []),
        "selected_chunk_count": diagnostics.get("selected_chunk_count", 0),
        "stable_prefix_token_estimate": diagnostics.get("stable_prefix_token_estimate"),
        "volatile_tail_token_estimate": diagnostics.get("volatile_tail_token_estimate"),
        "prompt_token_estimate": diagnostics.get("prompt_token_estimate"),
        "pinned_context_token_estimate": diagnostics.get("pinned_context_token_estimate"),
        "context_token_estimate": diagnostics.get("context_token_estimate"),
        "cacheable_prefix_min_tokens": diagnostics.get("cacheable_prefix_min_tokens"),
        "cacheable_estimate": diagnostics.get("cacheable_estimate"),
        "normalized_for_cache": diagnostics.get("normalized_for_cache"),
        "context_strategy": diagnostics.get("context_strategy"),
        "tokenlean_root": diagnostics.get("tokenlean_root"),
        "tokenlean_external_error": diagnostics.get("tokenlean_external_error"),
        "tokenlean_plan": diagnostics.get("tokenlean_plan"),
        "tokenlean_report": diagnostics.get("tokenlean_report"),
        "tokenlean_used_plan_rag": diagnostics.get("tokenlean_used_plan_rag"),
        "breakpoints": list(plan.get("breakpoints") or []),
        "segments": list(plan.get("segments") or []),
        "selected_chunks": list(plan.get("selected_chunks") or []),
    }


def question_complexity(question: str) -> Dict[str, bool]:
    markers_simple = ("谁", "什么", "哪", "几", "多少", "是否", "有没有", "何人", "何地", "何时")
    markers_complex = (
        "为什么",
        "如何",
        "原因",
        "比较",
        "区别",
        "多跳",
        "经过",
        "推理",
        "解释",
        "转折",
        "最终",
        "最后",
        "三策",
        "哪一策",
        "哪一计",
        "采用",
        "凭什么",
        "过程",
        "先后",
        "后来",
    )
    return {
        "simple": any(marker in question for marker in markers_simple),
        "complex": any(marker in question for marker in markers_complex),
    }


def estimate_prompt_tokens_for_mode(
    question: str,
    top_chunks: Sequence[Dict[str, Any]],
    mode: str,
    model: str = "",
    context_token_budget: Optional[int] = None,
    assembler: str = "local",
    prefer_raw_context: bool = False,
    token_policy: str = "safe",
    answer_style: str = "concise",
) -> int:
    plan = build_prompt_plan(
        question,
        top_chunks,
        mode=mode,
        model=model,
        context_token_budget=context_token_budget,
        assembler=assembler,
        prefer_raw_context=prefer_raw_context,
        token_policy=token_policy,
        answer_style=answer_style,
    )
    return estimate_tokens_for_messages(plan["messages"], model or "cl100k_base")


def choose_prompt_policy(
    question: str,
    top_chunks: Sequence[Dict[str, Any]],
    model: str = "",
    requested_mode: str = "auto",
    requested_budget: Optional[int] = None,
    assembler: str = "local",
    prefer_raw_context: bool = False,
    allow_compaction: bool = True,
    token_policy: str = "safe",
    answer_style: str = "concise",
) -> Dict[str, Any]:
    normalized_mode = requested_mode if requested_mode in PROMPT_LAYOUTS else "auto"
    if not allow_compaction:
        if normalized_mode == "full":
            return {
                "mode": "full",
                "context_token_budget": None,
                "fallback_chain": [],
                "allow_fallback": False,
                "reason": "proxy_handles_compression",
            }
        if normalized_mode != "auto":
            return {
                "mode": "full",
                "context_token_budget": None,
                "fallback_chain": [],
                "allow_fallback": False,
                "reason": "proxy_handles_compression",
            }
        return {
            "mode": "full",
            "context_token_budget": None,
            "fallback_chain": [],
            "allow_fallback": False,
            "reason": "proxy_handles_compression",
        }
    if normalized_mode != "auto":
        return {
            "mode": normalized_mode,
            "context_token_budget": requested_budget,
            "fallback_chain": [] if normalized_mode == "full" else [{"mode": "full", "context_token_budget": None}],
            "allow_fallback": normalized_mode != "full",
            "reason": "manual_mode",
        }

    features = question_complexity(question)
    full_tokens = estimate_prompt_tokens_for_mode(
        question,
        top_chunks,
        "full",
        model=model,
        assembler=assembler,
        prefer_raw_context=prefer_raw_context,
        token_policy=token_policy,
        answer_style=answer_style,
    )

    if full_tokens <= 1800:
        mode = "full"
        budget = None
        reason = "small_context"
    elif features["complex"]:
        mode = "full"
        budget = None
        reason = "complex_prefer_full"
    else:
        compact_budget = max(1400, min(2400, int(full_tokens * 0.85)))
        headroom_budget = max(900, min(1800, int(full_tokens * 0.55)))
        compact_tokens = estimate_prompt_tokens_for_mode(
            question,
            top_chunks,
            "compact",
            model=model,
            context_token_budget=compact_budget,
            assembler=assembler,
            prefer_raw_context=prefer_raw_context,
            token_policy=token_policy,
            answer_style=answer_style,
        )
        headroom_tokens = estimate_prompt_tokens_for_mode(
            question,
            top_chunks,
            "headroom",
            model=model,
            context_token_budget=headroom_budget,
            assembler=assembler,
            prefer_raw_context=prefer_raw_context,
            token_policy=token_policy,
            answer_style=answer_style,
        )
        if features["simple"]:
            ranked = [
                ("headroom", headroom_budget, headroom_tokens, 0.15, 250),
                ("compact", compact_budget, compact_tokens, 0.10, 200),
            ]
            reason_prefix = "simple"
        else:
            ranked = [
                ("compact", compact_budget, compact_tokens, 0.08, 150),
                ("headroom", headroom_budget, headroom_tokens, 0.20, 350),
            ]
            reason_prefix = "complex"

        chosen: Optional[tuple[str, int, int, float, int]] = None
        for candidate in ranked:
            candidate_mode, candidate_budget, candidate_tokens, min_pct, min_abs = candidate
            if candidate_tokens < full_tokens:
                savings = full_tokens - candidate_tokens
                if savings >= min_abs and savings / max(full_tokens, 1) >= min_pct:
                    chosen = candidate
                    break

        if chosen is None:
            mode = "full"
            budget = None
            reason = f"{reason_prefix}_no_savings"
        else:
            mode, budget, _, _, _ = chosen
            reason = f"{reason_prefix}_{mode}_cheaper"

    if requested_budget is not None and mode != "full":
        budget = min(budget, requested_budget)

    return {
        "mode": mode,
        "context_token_budget": budget,
        "fallback_chain": [],
        "allow_fallback": False,
        "reason": reason,
    }


def build_prompt(
    question: str,
    top_chunks: Sequence[Dict[str, Any]],
    mode: str = "full",
    model: str = "",
    context_token_budget: Optional[int] = None,
    assembler: str = "local",
    tokenlean_root: Optional[str] = None,
    prefer_raw_context: bool = False,
    token_policy: str = "safe",
    answer_style: str = "concise",
) -> str:
    return build_prompt_plan(
        question,
        top_chunks,
        mode=mode,
        model=model,
        context_token_budget=context_token_budget,
        assembler=assembler,
        tokenlean_root=tokenlean_root,
        prefer_raw_context=prefer_raw_context,
        token_policy=token_policy,
        answer_style=answer_style,
    )["prompt"]


def build_messages(prompt: str, answer_style: str = "concise") -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": build_system_prompt(answer_style)},
        {"role": "user", "content": prompt},
    ]


def get_encoder(model: str):
    if tiktoken is None:
        return None
    try:
        return tiktoken.encoding_for_model(model)
    except Exception:
        return tiktoken.get_encoding("cl100k_base")


def estimate_tokens_for_messages(messages: Sequence[Dict[str, str]], model: str) -> int:
    encoder = get_encoder(model)
    if encoder is None:
        return sum(max(len(message.get("content", "")) // 4, 1) for message in messages) + 6

    total = 0
    for message in messages:
        total += 4
        for key in ("role", "content", "name"):
            value = message.get(key)
            if value:
                total += len(encoder.encode(value))
                if key == "name":
                    total -= 1
    total += 2
    return total


def estimate_tokens_for_text(text: str, model: str) -> int:
    encoder = get_encoder(model)
    if encoder is None:
        return max(len(text) // 4, 1) if text else 0
    return len(encoder.encode(text))


def parse_token_usage(
    payload: Dict[str, Any], messages: Sequence[Dict[str, str]], answer: str, model: str
) -> Dict[str, Any]:
    usage = payload.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    total_tokens = usage.get("total_tokens")

    if all(isinstance(value, int) for value in [prompt_tokens, completion_tokens, total_tokens]):
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "source": "api_usage",
        }

    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    if isinstance(input_tokens, int) and isinstance(output_tokens, int):
        return {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "source": "api_usage",
        }

    prompt_tokens = estimate_tokens_for_messages(messages, model)
    completion_tokens = estimate_tokens_for_text(answer, model)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "source": "local_estimate",
    }


def is_anthropic_messages_base(base_url: str, model: str = "") -> bool:
    return infer_provider_name(model, base_url) == "anthropic" or base_url.rstrip("/").endswith("/anthropic")


def build_anthropic_messages_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    if trimmed.endswith("/v1"):
        return trimmed + "/messages"
    if trimmed.endswith("/messages"):
        return trimmed
    return trimmed + "/v1/messages"


def split_anthropic_messages(messages: Sequence[Dict[str, str]]) -> tuple[Optional[str], List[Dict[str, str]]]:
    system_parts: List[str] = []
    conversation: List[Dict[str, str]] = []
    for message in messages:
        role = message.get("role", "")
        content = message.get("content", "")
        if role == "system":
            system_parts.append(content)
        else:
            conversation.append({"role": role, "content": content})
    return ("\n\n".join(system_parts) if system_parts else None), conversation


def extract_anthropic_text(payload: Dict[str, Any]) -> str:
    content = payload.get("content") or []
    parts: List[str] = []
    if isinstance(content, str):
        return content
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text") or ""))
    return "".join(parts)


def standardize_retrieved_chunks(results: Sequence[tuple[float, Chunk]], top_k: int) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for rank, (score, chunk) in enumerate(results[:top_k], start=1):
        items.append(
            {
                "rank": rank,
                "score": round(score, 6),
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "heading": chunk.heading,
                "text": chunk.text,
            }
        )
    return items


def chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: Sequence[Dict[str, str]],
    temperature: float = 0.2,
    timeout: int = DEFAULT_REQUEST_TIMEOUT,
    max_retries: int = DEFAULT_REQUEST_MAX_RETRIES,
) -> Dict[str, Any]:
    use_anthropic_messages = is_anthropic_messages_base(base_url, model)
    if use_anthropic_messages:
        url = build_anthropic_messages_url(base_url)
        system_prompt, anthropic_messages = split_anthropic_messages(messages)
        request_body: Dict[str, Any] = {
            "model": model,
            "messages": anthropic_messages,
            "max_tokens": 1024,
        }
        if system_prompt:
            request_body["system"] = system_prompt
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        if api_key:
            headers["x-api-key"] = api_key
    else:
        url = base_url.rstrip("/") + "/chat/completions"
        request_body = {
            "model": model,
            "messages": list(messages),
            "temperature": temperature,
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
    last_error: Optional[Exception] = None

    for attempt in range(max_retries + 1):
        start_time = time.time()
        try:
            response = requests.post(
                url,
                headers=headers,
                json=request_body,
                timeout=timeout,
            )
            latency_ms = int((time.time() - start_time) * 1000)
            response.raise_for_status()
            payload = response.json()
            break
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt >= max_retries:
                raise
            time.sleep(min(2 ** attempt, 3))
    else:  # pragma: no cover - loop always breaks or raises
        raise RuntimeError(f"Chat completion failed unexpectedly: {last_error}")

    if use_anthropic_messages:
        answer = extract_anthropic_text(payload)
        actual_model = payload.get("model", model)
    else:
        answer = payload["choices"][0]["message"]["content"]
        actual_model = payload.get("model", model)
    token_usage = parse_token_usage(payload, messages, answer, actual_model)
    return {
        "answer": answer,
        "model": actual_model,
        "token_usage": token_usage,
        "latency_ms": latency_ms,
        "raw_payload": payload,
    }


def save_index(index_path: Path, chunks: Sequence[Chunk]) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = index_path.with_suffix(index_path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps([asdict(chunk) for chunk in chunks], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp_path.replace(index_path)


def load_index(index_path: Path) -> List[Chunk]:
    data = json.loads(index_path.read_text(encoding="utf-8"))
    return [Chunk(**item) for item in data]


def ensure_index(docs_dir: Path, index_path: Path, rebuild: bool) -> List[Chunk]:
    if index_path.exists() and not rebuild:
        return load_index(index_path)
    chunks = build_chunks(docs_dir)
    save_index(index_path, chunks)
    return chunks


def resolve_index_path(docs_dir: Path, index_arg: str) -> Path:
    if index_arg == DEFAULT_INDEX:
        return (docs_dir / ".mini_md_rag_index.json").resolve()
    return Path(index_arg).resolve()


def print_retrieval(results: Sequence[tuple[float, Chunk]], top_k: int) -> None:
    for rank, (score, chunk) in enumerate(results[:top_k], start=1):
        preview = chunk.text[:240].replace("\n", " ")
        print(f"{rank}. score={score:.3f} | {chunk.source} | {chunk.heading}")
        print(f"   {preview}")


def env_or_value(value: Optional[str], env_name: str) -> Optional[str]:
    return value if value else os.environ.get(env_name)


def resolve_generation_target(
    base_url: Optional[str],
    api_key: Optional[str],
    model: Optional[str],
    proxy_base_url: Optional[str] = None,
    proxy_api_key: Optional[str] = None,
    base_url_env: str = "OPENAI_BASE_URL",
    api_key_env: str = "OPENAI_API_KEY",
    model_env: str = "OPENAI_MODEL",
    proxy_base_url_env: str = "HEADROOM_BASE_URL",
    proxy_api_key_env: str = "HEADROOM_API_KEY",
) -> Dict[str, Any]:
    return resolve_headroom_transport(
        base_url=base_url,
        api_key=api_key,
        model=model,
        headroom_base_url=proxy_base_url,
        headroom_api_key=proxy_api_key,
        base_url_env=base_url_env,
        api_key_env=api_key_env,
        model_env=model_env,
        headroom_base_url_env=proxy_base_url_env,
        headroom_api_key_env=proxy_api_key_env,
    )


def validate_generation_config(base_url: Optional[str], model: Optional[str]) -> None:
    if base_url and model:
        return
    raise RuntimeError("Missing API configuration. Set OPENAI_BASE_URL, OPENAI_MODEL or pass flags.")


def validate_judge_config(base_url: Optional[str], model: Optional[str]) -> None:
    if base_url and model:
        return
    raise RuntimeError("Missing judge configuration. Set EVAL_BASE_URL, EVAL_MODEL or pass flags.")


def build_ask_result(
    question: str,
    model: str,
    retrieved_chunks: Sequence[Dict[str, Any]],
    completion_result: Dict[str, Any],
    docs_dir: Path,
    top_k: int,
    prompt_mode: str,
    assembler: str,
    tokenlean_root: Optional[str] = None,
    generation_transport: Optional[Dict[str, Any]] = None,
    token_policy: str = "safe",
    answer_style: str = "concise",
) -> Dict[str, Any]:
    return {
        "timestamp": now_iso(),
        "docs_dir": str(docs_dir),
        "question": question,
        "model": completion_result["model"] or model,
        "top_k": top_k,
        "prompt_mode": prompt_mode,
        "assembler": assembler,
        "token_policy": completion_result.get("token_policy", token_policy),
        "answer_style": completion_result.get("answer_style", answer_style),
        "tokenlean_root": tokenlean_root,
        "prompt_mode_effective": completion_result.get("prompt_mode_effective", prompt_mode),
        "effective_context_token_budget": completion_result.get("effective_context_token_budget"),
        "fallback_used": completion_result.get("fallback_used", False),
        "fallback_reason": completion_result.get("fallback_reason"),
        "attempts": completion_result.get("attempts", 1),
        "attempt_log": completion_result.get("attempt_log", []),
        "generation_transport": generation_transport,
        "prompt_plan": completion_result.get("prompt_plan"),
        "retrieved_chunks": list(retrieved_chunks),
        "answer": completion_result["answer"],
        "token_usage": completion_result["token_usage"],
        "latency_ms": completion_result["latency_ms"],
    }


def print_token_usage(token_usage: Dict[str, Any], prefix: str = "Token usage") -> None:
    print(
        f"{prefix}: prompt={token_usage.get('prompt_tokens')} "
        f"completion={token_usage.get('completion_tokens')} "
        f"total={token_usage.get('total_tokens')} "
        f"source={token_usage.get('source')}"
    )


def looks_like_refusal(answer: str) -> bool:
    markers = [
        "资料里没有足够信息",
        "资料不足",
        "信息不足",
        "无法判断",
        "无法确定",
        "无法回答",
        "无法给出",
        "没有提供",
        "未提供",
        "未提及",
        "没有找到",
    ]
    normalized = answer.replace("\n", " ")
    return any(marker in normalized for marker in markers)


def build_unique_sources(retrieved_chunks: Sequence[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    seen = set()
    for chunk in retrieved_chunks:
        key = (chunk["source"], chunk["heading"])
        if key not in seen:
            lines.append(f"- {chunk['source']} / {chunk['heading']}")
            seen.add(key)
    return lines


def run_single_ask(
    docs_dir: Path,
    index_path: Path,
    question: str,
    top_k: int,
    rebuild: bool,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    prompt_mode: str,
    context_token_budget: Optional[int],
    assembler: str,
    tokenlean_root: Optional[str] = None,
    generation_transport: Optional[Dict[str, Any]] = None,
    token_policy: str = "safe",
    answer_style: str = "concise",
) -> Dict[str, Any]:
    chunks = ensure_index(docs_dir, index_path, rebuild=rebuild)
    index = BM25Index(chunks)
    results = index.score(question)
    if not results:
        raise RuntimeError("No relevant chunks found.")

    top_chunks = [
        {
            **asdict(chunk),
            "score": round(score, 6),
            "rank": rank,
        }
        for rank, (score, chunk) in enumerate(results[:top_k], start=1)
    ]
    retrieved_chunks = standardize_retrieved_chunks(results, top_k)
    prefer_raw_context = assembler == "tokenlean"
    allow_compaction = not bool((generation_transport or {}).get("using_headroom_proxy"))
    policy = choose_prompt_policy(
        question,
        top_chunks,
        model=model,
        requested_mode=prompt_mode,
        requested_budget=context_token_budget,
        assembler=assembler,
        prefer_raw_context=prefer_raw_context,
        allow_compaction=allow_compaction,
        token_policy=token_policy,
        answer_style=answer_style,
    )

    candidates = [
        {
            "mode": policy["mode"],
            "context_token_budget": policy["context_token_budget"],
            "reason": policy["reason"],
        }
    ]
    if policy.get("allow_fallback", False):
        candidates.extend(policy["fallback_chain"])
        if not candidates or candidates[-1]["mode"] != "full":
            candidates.append({"mode": "full", "context_token_budget": None, "reason": "safety_net"})

    attempts: List[Dict[str, Any]] = []
    attempt_usages: List[Dict[str, Any]] = []
    refusal_result: Optional[Dict[str, Any]] = None

    for idx, candidate in enumerate(candidates, start=1):
        prompt_plan = build_prompt_plan(
            question,
            top_chunks,
            mode=candidate["mode"],
            model=model,
            context_token_budget=candidate.get("context_token_budget"),
            assembler=assembler,
            tokenlean_root=tokenlean_root,
            prefer_raw_context=prefer_raw_context,
            token_policy=token_policy,
            answer_style=answer_style,
        )
        messages = prompt_plan["messages"]
        completion_result = chat_completion(base_url, api_key, model, messages, temperature=temperature)
        attempts.append(
            {
                "mode": candidate["mode"],
                "context_token_budget": candidate.get("context_token_budget"),
                "reason": candidate.get("reason"),
                "token_usage": completion_result["token_usage"],
                "latency_ms": completion_result["latency_ms"],
                "answer_preview": completion_result["answer"][:120],
                "prompt_plan": summarize_prompt_plan(prompt_plan),
            }
        )
        attempt_usages.append(completion_result["token_usage"])
        refusal_result = completion_result
        if candidate["mode"] == "full" or not looks_like_refusal(completion_result["answer"]):
            completion_result["prompt_mode_effective"] = candidate["mode"]
            completion_result["effective_context_token_budget"] = candidate.get("context_token_budget")
            completion_result["fallback_used"] = idx > 1
            completion_result["fallback_reason"] = None if idx == 1 else "auto-adjusted after refusal-like answer"
            completion_result["attempts"] = idx
            completion_result["attempt_log"] = attempts
            completion_result["prompt_plan"] = summarize_prompt_plan(prompt_plan)
            completion_result["token_policy"] = token_policy
            completion_result["answer_style"] = answer_style
            if generation_transport is not None:
                completion_result["generation_transport"] = generation_transport
            break
    else:  # pragma: no cover - loop always breaks by full mode
        completion_result = refusal_result or {}

    if attempt_usages:
        combined_usage = sum_token_usage(attempt_usages)
        completion_result["token_usage"] = combined_usage
        completion_result["latency_ms"] = sum(item["latency_ms"] for item in attempts)

    return build_ask_result(
        question,
        model,
        retrieved_chunks,
        completion_result,
        docs_dir,
        top_k,
        prompt_mode,
        assembler=assembler,
        tokenlean_root=tokenlean_root,
        generation_transport=generation_transport,
        token_policy=token_policy,
        answer_style=answer_style,
    )


def extract_json_object(text: str) -> Dict[str, Any]:
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = JSON_OBJECT_RE.search(stripped)
        if not match:
            raise
        return json.loads(match.group(0))


def judge_metric_prompt(metric_name: str, question: str, answer: str, contexts: Sequence[str], reference: str) -> str:
    context_text = "\n\n".join(f"[上下文{idx}] {ctx}" for idx, ctx in enumerate(contexts, start=1))
    if metric_name == "answer_relevance":
        return (
            "你是 RAG 评测员。请评估 answer_relevance，即回答是否真正回应了问题本身。\n"
            "只输出 JSON，格式为 {\"score\": 0到1之间的小数, \"reason\": \"简短理由\"}。\n"
            "评分标准：1.0 表示完全切题且直接回答；0.5 表示部分相关但遗漏关键点；0.0 表示答非所问、拒答或明显没有回答问题。\n"
            "不要因为回答语气自然就给高分；如果回答只是说“资料不足”“无法判断”，通常应给低分。\n\n"
            f"问题: {question}\n"
            f"回答: {answer}\n"
        )
    if metric_name == "faithfulness":
        return (
            "你是 RAG 评测员。请评估 faithfulness，即回答中的关键信息是否被检索到的上下文支持，是否存在幻觉或超出上下文的断言。\n"
            "只输出 JSON，格式为 {\"score\": 0到1之间的小数, \"reason\": \"简短理由\"}。\n"
            "评分标准：1.0 表示关键信息都能从上下文得到支持；0.5 表示大体可支持但有部分推断、扩展或措辞过强；0.0 表示关键结论缺乏上下文支持或与上下文冲突。\n"
            "如果回答保守地承认信息不足，并且这与上下文一致，可以给高分。\n\n"
            f"问题: {question}\n"
            f"回答: {answer}\n"
            f"上下文:\n{context_text}\n"
        )
    if metric_name == "answer_correctness":
        return (
            "你是 RAG 评测员。请评估 answer_correctness，即回答与参考答案是否一致。\n"
            "只输出 JSON，格式为 {\"score\": 0到1之间的小数, \"reason\": \"简短理由\"}。\n"
            "评分标准：1.0 表示核心事实一致；0.5 表示部分正确但缺少关键事实或有轻微错误；0.0 表示核心事实错误、拒答，或与参考答案明显不一致。\n"
            "只关注事实正确性，不要因为文风不同而扣分。\n\n"
            f"问题: {question}\n"
            f"回答: {answer}\n"
            f"参考答案: {reference}\n"
        )
    if metric_name == "contextual_precision":
        return (
            "你是 RAG 评测员。请评估 contextual_precision，即检索到的上下文是否大多与问题直接相关、且对作答有帮助。\n"
            "只输出 JSON，格式为 {\"score\": 0到1之间的小数, \"reason\": \"简短理由\"}。\n"
            "评分标准：1.0 表示大部分上下文都高度相关且信息密集；0.5 表示有一部分相关，但混入不少无关或噪声内容；0.0 表示上下文大多无关，难以支持作答。\n"
            "只评估检索上下文本身，不评估最终回答写得好不好。\n\n"
            f"问题: {question}\n"
            f"上下文:\n{context_text}\n"
        )
    if metric_name == "contextual_recall":
        return (
            "你是 RAG 评测员。请评估 contextual_recall，即检索到的上下文是否已经覆盖了回答该问题所需的关键信息。\n"
            "只输出 JSON，格式为 {\"score\": 0到1之间的小数, \"reason\": \"简短理由\"}。\n"
            "评分标准：1.0 表示回答问题所需的关键事实基本都已出现在上下文中；0.5 表示只覆盖了部分关键事实；0.0 表示缺少核心信息，即使模型努力也难以答对。\n"
            "请结合参考答案来判断是否覆盖充分。\n\n"
            f"问题: {question}\n"
            f"参考答案: {reference}\n"
            f"上下文:\n{context_text}\n"
        )
    raise ValueError(f"Unsupported metric: {metric_name}")


def score_metric(
    metric_name: str,
    question: str,
    answer: str,
    contexts: Sequence[str],
    reference: str,
    judge_base_url: str,
    judge_api_key: str,
    judge_model: str,
) -> Dict[str, Any]:
    prompt = judge_metric_prompt(metric_name, question, answer, contexts, reference)
    result = chat_completion(
        judge_base_url,
        judge_api_key,
        judge_model,
        [{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    raw_answer = result["answer"]
    try:
        parsed = extract_json_object(raw_answer)
        score_value = float(parsed["score"])
        score_value = max(0.0, min(1.0, score_value))
        reason = str(parsed["reason"])
        return {
            "score": score_value,
            "reason": reason,
            "token_usage": result["token_usage"],
            "raw_output": raw_answer,
        }
    except Exception:
        return {
            "score": None,
            "reason": "Judge output was not valid JSON",
            "token_usage": result["token_usage"],
            "raw_output": raw_answer,
        }


def load_eval_samples(dataset_path: Path) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        sample = json.loads(line)
        question = sample.get("question")
        if not question:
            raise ValueError("Each eval sample must contain a question")
        samples.append(
            {
                "question": question,
                "reference_answer": sample.get("reference_answer"),
                "expected_sources": sample.get("expected_sources") or [],
                "tags": sample.get("tags") or [],
            }
        )
    if not samples:
        raise ValueError(f"No eval samples found in {dataset_path}")
    return samples


def compute_retrieval_hit(retrieved_chunks: Sequence[Dict[str, Any]], expected_sources: Sequence[str]) -> Optional[int]:
    if not expected_sources:
        return None
    retrieved_sources = {chunk["source"] for chunk in retrieved_chunks}
    return 1 if any(source in retrieved_sources for source in expected_sources) else 0


def sum_token_usage(items: Sequence[Optional[Dict[str, Any]]]) -> Dict[str, int]:
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    for item in items:
        if not item:
            continue
        prompt_tokens += int(item.get("prompt_tokens") or 0)
        completion_tokens += int(item.get("completion_tokens") or 0)
        total_tokens += int(item.get("total_tokens") or 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def average_numeric(values: Sequence[Optional[float]]) -> Optional[float]:
    filtered = [value for value in values if value is not None]
    if not filtered:
        return None
    return round(sum(filtered) / len(filtered), 6)


def ragas_record_from_eval(item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "user_input": item["question"],
        "response": item.get("generated_answer"),
        "retrieved_contexts": [chunk["text"] for chunk in item.get("retrieved_chunks") or []],
        "reference": item.get("reference_answer"),
    }


def build_eval_summary(
    dataset_path: Path,
    docs_dir: Path,
    results: Sequence[Dict[str, Any]],
    generation_token_usage: Dict[str, int],
    judge_token_usage: Dict[str, int],
) -> Dict[str, Any]:
    retrieval_values = [item["retrieval_hit_at_k"] for item in results if item.get("retrieval_hit_at_k") is not None]
    total_token_usage = sum_token_usage([generation_token_usage, judge_token_usage])
    failure_count = sum(1 for item in results if item.get("status") != "ok")
    return {
        "timestamp": now_iso(),
        "dataset": str(dataset_path),
        "docs_dir": str(docs_dir),
        "sample_count": len(results),
        "success_count": len(results) - failure_count,
        "failure_count": failure_count,
        "mean_contextual_precision": average_numeric([item.get("contextual_precision") for item in results]),
        "mean_contextual_recall": average_numeric([item.get("contextual_recall") for item in results]),
        "mean_answer_relevance": average_numeric([item.get("answer_relevance") for item in results]),
        "mean_faithfulness": average_numeric([item.get("faithfulness") for item in results]),
        "mean_answer_correctness": average_numeric([item.get("answer_correctness") for item in results]),
        "retrieval_hit_rate": average_numeric(retrieval_values),
        "generation_token_usage": generation_token_usage,
        "judge_token_usage": judge_token_usage,
        "total_token_usage": total_token_usage,
        "results": list(results),
    }


def cmd_index(args: argparse.Namespace) -> int:
    docs_dir = Path(args.docs).resolve()
    index_path = resolve_index_path(docs_dir, args.index)
    chunks = ensure_index(docs_dir, index_path, rebuild=True)
    print(f"Indexed {len(chunks)} chunks from {docs_dir}")
    print(f"Index file: {index_path}")
    return 0


def cmd_retrieve(args: argparse.Namespace) -> int:
    docs_dir = Path(args.docs).resolve()
    index_path = resolve_index_path(docs_dir, args.index)
    chunks = ensure_index(docs_dir, index_path, rebuild=args.rebuild)
    index = BM25Index(chunks)
    results = index.score(args.question)
    print_retrieval(results, args.top_k)
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    docs_dir = Path(args.docs).resolve()
    index_path = resolve_index_path(docs_dir, args.index)

    generation_target = resolve_generation_target(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        proxy_base_url=getattr(args, "proxy_base_url", None),
        proxy_api_key=getattr(args, "proxy_api_key", None),
    )

    result = run_single_ask(
        docs_dir=docs_dir,
        index_path=index_path,
        question=args.question,
        top_k=args.top_k,
        rebuild=args.rebuild,
        base_url=generation_target["base_url"],
        api_key=generation_target["api_key"],
        model=generation_target["model"],
        temperature=args.temperature,
        prompt_mode=args.prompt_mode,
        context_token_budget=args.context_token_budget,
        assembler=args.assembler,
        tokenlean_root=getattr(args, "tokenlean_root", None),
        generation_transport=generation_target["transport"],
        token_policy=args.token_policy,
        answer_style=args.answer_style,
    )

    if not args.no_log:
        append_jsonl(Path(DEFAULT_ASK_LOG), result)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.show_retrieval:
        print("Retrieved chunks:")
        for chunk in result["retrieved_chunks"]:
            preview = chunk["text"][:240].replace("\n", " ")
            print(f"{chunk['rank']}. score={chunk['score']:.3f} | {chunk['source']} | {chunk['heading']}")
            print(f"   {preview}")
        print("")

    print(result["answer"])
    if args.show_sources:
        print("\nSources:")
        print("\n".join(build_unique_sources(result["retrieved_chunks"])))
    if args.show_usage:
        print("")
        print_token_usage(result["token_usage"])
        print(f"Latency: {result['latency_ms']} ms")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    docs_dir = Path(args.docs).resolve()
    index_path = resolve_index_path(docs_dir, args.index)
    dataset_path = Path(args.dataset).resolve()
    output_dir = Path(args.output_dir).resolve()

    generation_target = resolve_generation_target(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        proxy_base_url=getattr(args, "proxy_base_url", None),
        proxy_api_key=getattr(args, "proxy_api_key", None),
    )
    base_url = generation_target["base_url"]
    api_key = generation_target["api_key"]
    model = generation_target["model"]

    judge_base_url = env_or_value(args.eval_base_url, "EVAL_BASE_URL") or base_url
    judge_api_key = env_or_value(args.eval_api_key, "EVAL_API_KEY") or api_key
    judge_model = env_or_value(args.eval_model, "EVAL_MODEL") or model
    validate_judge_config(judge_base_url, judge_model)

    samples = load_eval_samples(dataset_path)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results: List[Dict[str, Any]] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{timestamp}.json"
    jsonl_path = output_dir / f"{timestamp}.jsonl"
    ragas_path = output_dir / f"{timestamp}.ragas.jsonl"

    for sample in samples:
        item = {
            "timestamp": now_iso(),
            "question": sample["question"],
            "reference_answer": sample.get("reference_answer"),
            "expected_sources": sample["expected_sources"],
            "tags": sample["tags"],
            "prompt_mode": args.prompt_mode,
            "assembler": args.assembler,
            "token_policy": args.token_policy,
            "answer_style": args.answer_style,
            "prompt_mode_effective": None,
            "effective_context_token_budget": None,
            "fallback_used": None,
            "fallback_reason": None,
            "attempts": None,
            "generated_answer": None,
            "retrieved_chunks": [],
            "token_usage": None,
            "prompt_plan": None,
            "generation_transport": generation_target["transport"],
            "judge_transport": {
                "base_url": judge_base_url,
                "model": judge_model,
            },
            "retrieval_hit_at_k": None,
            "contextual_precision": None,
            "contextual_recall": None,
            "answer_relevance": None,
            "faithfulness": None,
            "answer_correctness": None,
            "judge_reason": {
                "contextual_precision": None,
                "contextual_recall": None,
                "answer_relevance": None,
                "faithfulness": None,
                "answer_correctness": None,
            },
            "judge_token_usage": {
                "contextual_precision": None,
                "contextual_recall": None,
                "answer_relevance": None,
                "faithfulness": None,
                "answer_correctness": None,
            },
            "latency_ms": None,
            "status": "pending",
            "error": None,
        }
        try:
            ask_result = run_single_ask(
                docs_dir=docs_dir,
                index_path=index_path,
                question=sample["question"],
                top_k=args.top_k,
                rebuild=args.rebuild,
                base_url=base_url,
                api_key=api_key,
                model=model,
                temperature=args.temperature,
                prompt_mode=args.prompt_mode,
                context_token_budget=args.context_token_budget,
                assembler=args.assembler,
                tokenlean_root=getattr(args, "tokenlean_root", None),
                generation_transport=generation_target["transport"],
                token_policy=args.token_policy,
                answer_style=args.answer_style,
            )
        except Exception as exc:
            item["status"] = "generation_failed"
            item["error"] = str(exc)
        else:
            item["generated_answer"] = ask_result["answer"]
            item["retrieved_chunks"] = ask_result["retrieved_chunks"]
            item["token_usage"] = ask_result["token_usage"]
            item["latency_ms"] = ask_result["latency_ms"]
            item["assembler"] = ask_result.get("assembler")
            item["token_policy"] = ask_result.get("token_policy")
            item["answer_style"] = ask_result.get("answer_style")
            item["prompt_plan"] = ask_result.get("prompt_plan")
            item["generation_transport"] = ask_result.get("generation_transport")
            item["prompt_mode_effective"] = ask_result.get("prompt_mode_effective")
            item["effective_context_token_budget"] = ask_result.get("effective_context_token_budget")
            item["fallback_used"] = ask_result.get("fallback_used")
            item["fallback_reason"] = ask_result.get("fallback_reason")
            item["attempts"] = ask_result.get("attempts")
            item["retrieval_hit_at_k"] = compute_retrieval_hit(ask_result["retrieved_chunks"], sample["expected_sources"])

            try:
                contexts = [chunk["text"] for chunk in ask_result["retrieved_chunks"]]
                contextual_precision = score_metric(
                    "contextual_precision",
                    sample["question"],
                    ask_result["answer"],
                    contexts,
                    sample.get("reference_answer") or "",
                    judge_base_url or "",
                    judge_api_key or "",
                    judge_model or "",
                )
                if sample.get("reference_answer"):
                    contextual_recall = score_metric(
                        "contextual_recall",
                        sample["question"],
                        ask_result["answer"],
                        contexts,
                        sample["reference_answer"],
                        judge_base_url or "",
                        judge_api_key or "",
                        judge_model or "",
                    )
                else:
                    contextual_recall = {"score": None, "reason": "No reference_answer provided", "token_usage": None}
                relevance = score_metric(
                    "answer_relevance",
                    sample["question"],
                    ask_result["answer"],
                    contexts,
                    sample.get("reference_answer") or "",
                    judge_base_url or "",
                    judge_api_key or "",
                    judge_model or "",
                )
                faithfulness = score_metric(
                    "faithfulness",
                    sample["question"],
                    ask_result["answer"],
                    contexts,
                    sample.get("reference_answer") or "",
                    judge_base_url or "",
                    judge_api_key or "",
                    judge_model or "",
                )
                if sample.get("reference_answer"):
                    correctness = score_metric(
                        "answer_correctness",
                        sample["question"],
                        ask_result["answer"],
                        contexts,
                        sample["reference_answer"],
                        judge_base_url or "",
                        judge_api_key or "",
                        judge_model or "",
                    )
                else:
                    correctness = {"score": None, "reason": "No reference_answer provided", "token_usage": None}

                item["contextual_precision"] = contextual_precision["score"]
                item["contextual_recall"] = contextual_recall["score"]
                item["answer_relevance"] = relevance["score"]
                item["faithfulness"] = faithfulness["score"]
                item["answer_correctness"] = correctness["score"]
                item["judge_reason"] = {
                    "contextual_precision": contextual_precision["reason"],
                    "contextual_recall": contextual_recall["reason"],
                    "answer_relevance": relevance["reason"],
                    "faithfulness": faithfulness["reason"],
                    "answer_correctness": correctness["reason"],
                }
                item["judge_token_usage"] = {
                    "contextual_precision": contextual_precision.get("token_usage"),
                    "contextual_recall": contextual_recall.get("token_usage"),
                    "answer_relevance": relevance.get("token_usage"),
                    "faithfulness": faithfulness.get("token_usage"),
                    "answer_correctness": correctness.get("token_usage"),
                }
                item["status"] = "ok"
            except Exception as exc:
                item["status"] = "judge_failed"
                item["error"] = str(exc)

        results.append(item)

        generation_token_usage = sum_token_usage([item.get("token_usage") for item in results])
        judge_token_usage = sum_token_usage(
            [
                metric_usage
                for item in results
                for metric_usage in item.get("judge_token_usage", {}).values()
                if metric_usage is not None
            ]
        )
        summary = build_eval_summary(dataset_path, docs_dir, results, generation_token_usage, judge_token_usage)
        append_jsonl(jsonl_path, item)
        append_jsonl(ragas_path, ragas_record_from_eval(item))
        write_json(json_path, summary)

    generation_token_usage = sum_token_usage([item.get("token_usage") for item in results])
    judge_token_usage = sum_token_usage(
        [
            metric_usage
            for item in results
            for metric_usage in item.get("judge_token_usage", {}).values()
            if metric_usage is not None
        ]
    )
    summary = build_eval_summary(dataset_path, docs_dir, results, generation_token_usage, judge_token_usage)
    write_json(json_path, summary)

    print(f"Evaluated {len(results)} samples")
    print(f"Success count: {summary['success_count']}")
    print(f"Failure count: {summary['failure_count']}")
    print(f"Mean contextual precision: {summary['mean_contextual_precision']}")
    print(f"Mean contextual recall: {summary['mean_contextual_recall']}")
    print(f"Mean answer relevance: {summary['mean_answer_relevance']}")
    print(f"Mean faithfulness: {summary['mean_faithfulness']}")
    print(f"Mean answer correctness: {summary['mean_answer_correctness']}")
    print(f"Retrieval hit rate: {summary['retrieval_hit_rate']}")
    print_token_usage(summary["total_token_usage"], prefix="Total token usage")
    print(f"Results saved to: {json_path}")
    print(f"Line-by-line results: {jsonl_path}")
    print(f"Ragas-compatible export: {ragas_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Minimal text RAG CLI")
    parser.add_argument("--docs", default="./example_docs", help="Directory containing .md or .txt files")
    parser.add_argument("--index", default=DEFAULT_INDEX, help="Path to cached index json")

    subparsers = parser.add_subparsers(dest="command", required=True)

    parser_index = subparsers.add_parser("index", help="Build index only")
    parser_index.set_defaults(func=cmd_index)

    parser_retrieve = subparsers.add_parser("retrieve", help="Preview retrieval results")
    parser_retrieve.add_argument("question", help="Question to retrieve against")
    parser_retrieve.add_argument("--top-k", type=int, default=5)
    parser_retrieve.add_argument("--rebuild", action="store_true")
    parser_retrieve.set_defaults(func=cmd_retrieve)

    parser_ask = subparsers.add_parser("ask", help="Retrieve and call LLM")
    parser_ask.add_argument("question", help="Question to ask")
    parser_ask.add_argument("--top-k", type=int, default=5)
    parser_ask.add_argument("--temperature", type=float, default=0.2)
    parser_ask.add_argument("--base-url", help="OpenAI-compatible base URL, without /chat/completions")
    parser_ask.add_argument("--api-key", help="API key")
    parser_ask.add_argument("--model", help="Model name")
    parser_ask.add_argument(
        "--headroom-base-url",
        "--proxy-base-url",
        dest="proxy_base_url",
        help="Headroom proxy base URL that overrides --base-url",
    )
    parser_ask.add_argument(
        "--headroom-api-key",
        "--proxy-api-key",
        dest="proxy_api_key",
        help="Optional Headroom proxy API key",
    )
    parser_ask.add_argument("--tokenlean-root", help="Path to a TokenLean prompt-assembler checkout")
    parser_ask.add_argument("--rebuild", action="store_true")
    parser_ask.add_argument("--show-retrieval", action="store_true")
    parser_ask.add_argument("--show-sources", action="store_true")
    parser_ask.add_argument("--show-usage", action="store_true")
    parser_ask.add_argument("--json", action="store_true")
    parser_ask.add_argument("--no-log", action="store_true")
    parser_ask.add_argument("--prompt-mode", choices=PROMPT_MODES, default="auto", help="Prompt layout mode")
    parser_ask.add_argument("--assembler", choices=PROMPT_ASSEMBLERS, default="local", help="Prompt assembly strategy")
    parser_ask.add_argument("--token-policy", choices=TOKEN_POLICIES, default="safe", help="Token/quality tradeoff policy")
    parser_ask.add_argument("--answer-style", choices=ANSWER_STYLES, default="concise", help="Answer length/detail style")
    parser_ask.add_argument("--context-token-budget", type=int, help="Budget for retrieved context tokens in compact/headroom modes")
    parser_ask.set_defaults(func=cmd_ask)

    parser_eval = subparsers.add_parser("eval", help="Run lightweight RAG evaluation")
    parser_eval.add_argument("--dataset", required=True, help="Path to evaluation dataset jsonl")
    parser_eval.add_argument("--output-dir", default=DEFAULT_EVAL_DIR, help="Directory for eval outputs")
    parser_eval.add_argument("--top-k", type=int, default=5)
    parser_eval.add_argument("--temperature", type=float, default=0.2)
    parser_eval.add_argument("--base-url", help="OpenAI-compatible base URL, without /chat/completions")
    parser_eval.add_argument("--api-key", help="API key")
    parser_eval.add_argument("--model", help="Model name")
    parser_eval.add_argument(
        "--headroom-base-url",
        "--proxy-base-url",
        dest="proxy_base_url",
        help="Headroom proxy base URL that overrides --base-url",
    )
    parser_eval.add_argument(
        "--headroom-api-key",
        "--proxy-api-key",
        dest="proxy_api_key",
        help="Optional Headroom proxy API key",
    )
    parser_eval.add_argument("--tokenlean-root", help="Path to a TokenLean prompt-assembler checkout")
    parser_eval.add_argument("--eval-base-url", help="Judge base URL")
    parser_eval.add_argument("--eval-api-key", help="Judge API key")
    parser_eval.add_argument("--eval-model", help="Judge model name")
    parser_eval.add_argument("--rebuild", action="store_true")
    parser_eval.add_argument("--prompt-mode", choices=PROMPT_MODES, default="auto", help="Prompt layout mode")
    parser_eval.add_argument("--assembler", choices=PROMPT_ASSEMBLERS, default="local", help="Prompt assembly strategy")
    parser_eval.add_argument("--token-policy", choices=TOKEN_POLICIES, default="safe", help="Token/quality tradeoff policy")
    parser_eval.add_argument("--answer-style", choices=ANSWER_STYLES, default="concise", help="Answer length/detail style")
    parser_eval.add_argument("--context-token-budget", type=int, help="Budget for retrieved context tokens in compact/headroom modes")
    parser_eval.set_defaults(func=cmd_eval)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except requests.HTTPError as exc:
        print(f"HTTP error: {exc}")
        if exc.response is not None:
            try:
                print(exc.response.text)
            except Exception:
                pass
        return 1
    except Exception as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

"""TokenLean prompt-assembly adapter for the minimal RAG CLI."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

DEFAULT_TOKENLEAN_ROOT = Path("/tmp/tokenlean-suite/04-prompt-assembler")
TOKENLEAN_ROOT_ENV = "TOKENLEAN_PROMPT_ASSEMBLER_ROOT"
TOKENLEAN_ROLE_ORDER = {"tools": 0, "system": 1, "messages": 2}
TOKENLEAN_VOLATILE_MARKERS = [
    (re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}"), "ISO timestamp"),
    (re.compile(r"\bDate\.now\b|\$\(\s*date\b|`date\b", re.IGNORECASE), "date call"),
    (re.compile(r"\{\{\s*(date|now|today|time|timestamp)\s*\}\}", re.IGNORECASE), "date placeholder"),
    (re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE), "uuid"),
    (re.compile(r"\{\{\s*(uuid|session_id|sessionId|nonce|random|request_id)\s*\}\}", re.IGNORECASE), "random id placeholder"),
]
TOKENLEAN_STABILITY = {"STATIC": 0, "SESSION": 1, "ROLLING": 2, "VOLATILE": 3}
TOKENLEAN_STABILITY_NAME = ["STATIC", "SESSION", "ROLLING", "VOLATILE"]


def env_or_value(value: Optional[str], env_name: str) -> Optional[str]:
    return value if value else os.environ.get(env_name)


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
    return 1024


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


def tokenlean_select_retrieved_chunks(
    retrieved: Sequence[Dict[str, Any]],
    context_token_budget: Optional[int] = None,
    token_policy: str = "safe",
) -> List[Dict[str, Any]]:
    """Select retrieved chunks according to the requested token/quality tradeoff.

    safe keeps every retrieved chunk and only normalizes layout. This is the
    default because it should not reduce evidence coverage. balanced/aggressive
    apply the older score-threshold selector, and aggressive uses a tighter cap.
    """
    items = [dict(chunk) for chunk in retrieved or []]
    if token_policy == "safe" and context_token_budget is None:
        return items
    if len(items) <= 2:
        return items

    scored = [chunk for chunk in items if isinstance(chunk.get("score"), (int, float))]
    if not scored:
        if token_policy == "safe":
            return items
        return items[:3 if token_policy == "balanced" else 2]

    ranked = sorted(
        items,
        key=lambda chunk: (
            -float(chunk.get("score") or 0.0) if isinstance(chunk.get("score"), (int, float)) else 0.0,
            str(chunk.get("id") or chunk.get("chunk_id") or ""),
        ),
    )
    top_score = max(float(chunk.get("score") or 0.0) for chunk in scored)
    if top_score <= 0:
        return ranked if token_policy == "safe" else ranked[:3 if token_policy == "balanced" else 2]

    if context_token_budget is not None and context_token_budget > 0:
        cap = 5 if token_policy == "safe" and context_token_budget >= 700 else 4 if context_token_budget >= 360 else 3 if context_token_budget >= 220 else 2
    elif token_policy == "aggressive":
        cap = 2
    else:
        cap = 3

    if token_policy == "balanced":
        return ranked[: min(cap, len(ranked))]

    threshold = top_score * 0.72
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


def tokenlean_assemble(
    segments: Sequence[Dict[str, Any]],
    provider: str = "",
    min_prefix_tokens: Optional[int] = None,
    estimate_tokens_for_text: Optional[Callable[[str, str], int]] = None,
) -> Dict[str, Any]:
    resolved_min = 0 if min_prefix_tokens is None else min_prefix_tokens
    estimate = estimate_tokens_for_text or (lambda text, _model: max(len(text) // 4, 1) if text else 0)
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

    prefix_tokens = sum(estimate(str(seg.get("text") or ""), provider or "cl100k_base") for seg in prefix)
    tail_tokens = sum(estimate(str(seg.get("text") or ""), provider or "cl100k_base") for seg in tail)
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


def tokenlean_report_assembly(plan: Dict[str, Any], estimate_tokens_for_text: Callable[[str, str], int]) -> str:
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
        lines.append(
            f"{seam}  {idx}. [{seg.get('role')}/{stability}] {seg.get('id')}  "
            f"(~{estimate_tokens_for_text(str(seg.get('text') or ''), 'cl100k_base')} tok)"
        )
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


def build_tokenlean_segments(
    question: str,
    selected_retrieved: Sequence[Dict[str, Any]],
    system_prompt: str,
    kb_index: str,
) -> List[Dict[str, Any]]:
    return [
        {
            "id": "system",
            "role": "system",
            "stability": "STATIC",
            "scope": "tenant",
            "text": system_prompt,
        },
        *(
            [
                {
                    "id": "kb-index",
                    "role": "system",
                    "stability": "SESSION",
                    "scope": "session",
                    "text": kb_index,
                    "pinned": True,
                }
            ]
            if kb_index
            else []
        ),
        *[
            {
                "id": f"retrieved:{chunk['id']}",
                "role": "messages",
                "stability": "VOLATILE",
                "scope": "request",
                "text": chunk.get("text") or "",
            }
            for chunk in selected_retrieved
        ],
        {
            "id": "question",
            "role": "messages",
            "stability": "VOLATILE",
            "scope": "request",
            "text": question,
        },
    ]


def external_tokenlean_available(root: Path) -> bool:
    return (root / "lib" / "assembler.mjs").exists()


def resolve_node_command() -> str:
    node = shutil.which("node") or shutil.which("nodejs")
    if not node:
        raise FileNotFoundError("node executable not found; install Node.js to use external TokenLean")
    return node


def to_external_segment(segment: Dict[str, Any]) -> Dict[str, Any]:
    stability = segment.get("stability")
    if isinstance(stability, str):
        stability = TOKENLEAN_STABILITY.get(stability.upper(), 3)
    return {**segment, "stability": stability}


def from_external_segment(segment: Dict[str, Any]) -> Dict[str, Any]:
    stability = segment.get("stability")
    if isinstance(stability, int) and 0 <= stability < len(TOKENLEAN_STABILITY_NAME):
        stability = TOKENLEAN_STABILITY_NAME[stability]
    return {**segment, "stability": stability}


def normalize_external_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(plan)
    for key in ("ordered", "prefix", "tail"):
        normalized[key] = [from_external_segment(seg) for seg in normalized.get(key, [])]
    normalized["minPrefixTokens"] = normalized.get("minPrefixTokens")
    return normalized


def try_external_tokenlean(
    root: Path,
    segments: Sequence[Dict[str, Any]],
    provider: str,
    min_prefix_tokens: int,
    timeout: int = 15,
) -> Dict[str, Any]:
    if not external_tokenlean_available(root):
        raise FileNotFoundError(f"TokenLean assembler not found under {root}")

    payload = {
        "segments": [to_external_segment(seg) for seg in segments],
        "provider": provider,
        "minPrefixTokens": min_prefix_tokens,
    }
    script = r"""
import { readFileSync } from 'node:fs';
import { assemble, planRag, normalizeRetrieved, reportAssembly } from './lib/assembler.mjs';
const input = JSON.parse(readFileSync(process.argv[1], 'utf8'));
const system = input.segments.find((s) => s.id === 'system');
const kbIndex = input.segments.find((s) => s.id === 'kb-index');
const question = input.segments.find((s) => s.id === 'question');
const retrieved = input.segments
  .filter((s) => String(s.id || '').startsWith('retrieved:'))
  .map((s) => ({ id: String(s.id).replace(/^retrieved:/, ''), text: s.text }));
const rag = planRag({ index: kbIndex?.text || '' }, normalizeRetrieved(retrieved), { hotCount: 0 });
const planSegments = [system, ...rag.pinned, ...rag.retrievedTail, question].filter(Boolean);
const plan = assemble(planSegments, {
  provider: input.provider,
  minPrefixTokens: input.minPrefixTokens,
});
console.log(JSON.stringify({
  plan,
  report: reportAssembly(plan),
  normalizedRetrieved: rag.normalizedRetrieved,
  usedPlanRag: true,
}));
"""
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as handle:
        json.dump(payload, handle, ensure_ascii=False)
        input_path = handle.name
    try:
        result = subprocess.run(
            [resolve_node_command(), "--input-type=module", "-e", script, input_path],
            cwd=str(root),
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = json.loads(result.stdout)
    finally:
        try:
            Path(input_path).unlink()
        except OSError:
            pass

    if not isinstance(output.get("plan"), dict):
        raise ValueError("TokenLean external output did not contain a plan object")
    return {
        "plan": normalize_external_plan(output["plan"]),
        "report": str(output.get("report") or ""),
        "used_plan_rag": bool(output.get("usedPlanRag")),
    }


def build_tokenlean_plan(
    question: str,
    top_chunks: Sequence[Dict[str, Any]],
    model: str,
    context_token_budget: Optional[int],
    tokenlean_root: Optional[str],
    system_prompt: str,
    estimate_tokens_for_text: Callable[[str, str], int],
    token_policy: str = "safe",
    pin_kb_index: bool = False,
) -> Dict[str, Any]:
    root = resolve_tokenlean_root(tokenlean_root)
    normalized_retrieved = tokenlean_normalize_retrieved(top_chunks)
    selected_retrieved = tokenlean_select_retrieved_chunks(
        normalized_retrieved, context_token_budget=context_token_budget, token_policy=token_policy
    )
    kb_index = tokenlean_build_kb_index(selected_retrieved) if pin_kb_index else ""
    provider = infer_provider_name(model)
    min_prefix_tokens = prompt_prefix_min_tokens(model)
    segments = build_tokenlean_segments(question, selected_retrieved, system_prompt, kb_index)

    external_error = None
    if root is not None:
        try:
            external = try_external_tokenlean(root, segments, provider, min_prefix_tokens)
            plan = external["plan"]
            if plan.get("minPrefixTokens") is None:
                plan["minPrefixTokens"] = min_prefix_tokens
            return {
                "backend": "external-tokenlean",
                "root": str(root),
                "question": question,
                "system_prompt": system_prompt,
                "kb_index": kb_index,
                "normalized_retrieved": normalized_retrieved,
                "selected_retrieved": selected_retrieved,
                "dropped_chunk_ids": [chunk["id"] for chunk in normalized_retrieved if chunk not in selected_retrieved],
                "plan": plan,
                "report": external["report"],
                "external_error": None,
                "used_plan_rag": external.get("used_plan_rag", False),
                "token_policy": token_policy,
            }
        except Exception as exc:  # fall back by design
            external_error = f"{type(exc).__name__}: {exc}"

    plan = tokenlean_assemble(
        segments,
        provider=provider,
        min_prefix_tokens=min_prefix_tokens,
        estimate_tokens_for_text=estimate_tokens_for_text,
    )
    return {
        "backend": "builtin-tokenlean-fallback",
        "root": str(root) if root else None,
        "question": question,
        "system_prompt": system_prompt,
        "kb_index": kb_index,
        "normalized_retrieved": normalized_retrieved,
        "selected_retrieved": selected_retrieved,
        "dropped_chunk_ids": [chunk["id"] for chunk in normalized_retrieved if chunk not in selected_retrieved],
        "plan": plan,
        "report": tokenlean_report_assembly(plan, estimate_tokens_for_text),
        "external_error": external_error,
        "used_plan_rag": False,
        "token_policy": token_policy,
    }

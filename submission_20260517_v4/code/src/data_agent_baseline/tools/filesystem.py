from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from data_agent_baseline.benchmark.schema import PublicTask


def _read_with_encoding_fallback(path: Path) -> str:
    """Read a file trying multiple encodings before falling back to replace mode."""
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            return path.read_text(encoding=encoding)
        except (UnicodeDecodeError, ValueError):
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def _open_csv_with_encoding_fallback(path: Path):
    """Open a CSV file with encoding fallback, returning a file handle."""
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            handle = path.open(newline="", encoding=encoding)
            # Read a small chunk to verify encoding works
            handle.read(1024)
            handle.seek(0)
            return handle
        except (UnicodeDecodeError, ValueError):
            continue
    return path.open(newline="", encoding="utf-8", errors="replace")


def resolve_context_path(task: PublicTask, relative_path: str) -> Path:
    candidate = (task.context_dir / relative_path).resolve()
    context_root = task.context_dir.resolve()
    if context_root not in candidate.parents and candidate != context_root:
        raise ValueError(f"Path escapes context dir: {relative_path}")
    if not candidate.exists():
        raise FileNotFoundError(f"Missing context asset: {relative_path}")
    return candidate


def list_context_tree(task: PublicTask, *, max_depth: int = 4) -> dict[str, object]:
    entries: list[dict[str, object]] = []

    def walk(path: Path, depth: int) -> None:
        if depth > max_depth:
            return
        for child in sorted(path.iterdir(), key=lambda item: (item.is_file(), item.name)):
            rel_path = child.relative_to(task.context_dir).as_posix()
            entries.append(
                {
                    "path": rel_path,
                    "kind": "dir" if child.is_dir() else "file",
                    "size": child.stat().st_size if child.is_file() else None,
                }
            )
            if child.is_dir():
                walk(child, depth + 1)

    walk(task.context_dir, 1)
    return {
        "root": str(task.context_dir),
        "entries": entries,
    }


def read_csv_preview(task: PublicTask, relative_path: str, *, max_rows: int = 20) -> dict[str, object]:
    path = resolve_context_path(task, relative_path)
    with _open_csv_with_encoding_fallback(path) as handle:
        reader = csv.reader(handle)
        rows = list(reader)

    if not rows:
        return {
            "path": relative_path,
            "columns": [],
            "rows": [],
            "row_count": 0,
        }

    header = rows[0]
    data_rows = rows[1:]
    return {
        "path": relative_path,
        "columns": header,
        "rows": data_rows[:max_rows],
        "row_count": len(data_rows),
    }


def read_json_preview(task: PublicTask, relative_path: str, *, max_chars: int = 4000) -> dict[str, object]:
    path = resolve_context_path(task, relative_path)
    payload = json.loads(_read_with_encoding_fallback(path))
    preview = json.dumps(payload, ensure_ascii=False, indent=2)
    return {
        "path": relative_path,
        "preview": preview[:max_chars],
        "truncated": len(preview) > max_chars,
    }


def read_doc_preview(task: PublicTask, relative_path: str, *, max_chars: int = 4000) -> dict[str, object]:
    path = resolve_context_path(task, relative_path)
    text = _read_with_encoding_fallback(path)
    return {
        "path": relative_path,
        "preview": text[:max_chars],
        "truncated": len(text) > max_chars,
    }


_MD_HEADING_RE = re.compile(r"^#{1,6}\s+\S")
# Numbered headings like "2.0 Academic Program Profiles" or "3.1 Methodology".
_NUMBERED_HEADING_RE = re.compile(r"^\s*\d{1,2}(?:\.\d{1,2}){0,2}\s+[A-Z][^\n]{0,100}$")
_DOC_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{2,}")
_DOC_STOPWORDS = frozenset({
    "the", "and", "for", "what", "which", "list", "give", "name", "their",
    "from", "with", "this", "that", "have", "many", "much", "into", "more",
    "than", "show", "find", "first", "last", "who", "where", "when", "how",
    "are", "was", "were", "all", "any", "some", "does", "did",
})


def _split_markdown_sections(md: str) -> list[tuple[str, str]]:
    """Split a markdown doc into (heading, body) pairs.

    Three strategies, in order of preference:
      1. Split on `#`-prefixed markdown headings.
      2. Split on numbered headings like "2.0 Title".
      3. Split into ~1500-char paragraph clusters (fallback for plain prose
         docs like internal memos that have no formal heading structure).
    """
    # Strategy 1: markdown headings.
    parts: list[tuple[str, str]] = []
    cur_heading = "(intro)"
    cur_body: list[str] = []
    for line in md.splitlines():
        if _MD_HEADING_RE.match(line):
            if cur_body:
                parts.append((cur_heading, "\n".join(cur_body).strip()))
            cur_heading = line.strip()
            cur_body = []
        else:
            cur_body.append(line)
    if cur_body:
        parts.append((cur_heading, "\n".join(cur_body).strip()))
    parts = [(h, b) for h, b in parts if b]
    if len(parts) >= 2:
        return parts

    # Strategy 2: numbered headings.
    parts = []
    cur_heading = "(intro)"
    cur_body = []
    for line in md.splitlines():
        if _NUMBERED_HEADING_RE.match(line):
            if cur_body:
                parts.append((cur_heading, "\n".join(cur_body).strip()))
            cur_heading = line.strip()
            cur_body = []
        else:
            cur_body.append(line)
    if cur_body:
        parts.append((cur_heading, "\n".join(cur_body).strip()))
    parts = [(h, b) for h, b in parts if b]
    if len(parts) >= 2:
        return parts

    # Strategy 3: paragraph-clustered fallback. Split on double newlines
    # (paragraphs), then group consecutive paragraphs into ~1500-char chunks.
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", md) if p.strip()]
    if not paragraphs:
        return [("(full)", md.strip())] if md.strip() else []
    parts = []
    cur_chunk: list[str] = []
    cur_size = 0
    chunk_idx = 1
    target = 1500
    for p in paragraphs:
        if cur_size + len(p) > target and cur_chunk:
            parts.append((f"(part {chunk_idx})", "\n\n".join(cur_chunk)))
            chunk_idx += 1
            cur_chunk = []
            cur_size = 0
        cur_chunk.append(p)
        cur_size += len(p) + 2
    if cur_chunk:
        parts.append((f"(part {chunk_idx})", "\n\n".join(cur_chunk)))
    return parts


def _bm25_score(
    query_tokens: set[str],
    section_tokens: list[str],
    avgdl: float,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """Simple BM25 score for one section. Treats sections as documents,
    query as a bag of unique tokens. Term frequency from section_tokens."""
    if not section_tokens or not query_tokens:
        return 0.0
    dl = len(section_tokens)
    score = 0.0
    from collections import Counter
    tf_counter = Counter(section_tokens)
    for term in query_tokens:
        tf = tf_counter.get(term, 0)
        if tf == 0:
            continue
        # IDF approximated as 1 since corpus is small and query terms recur.
        num = tf * (k1 + 1)
        denom = tf + k1 * (1 - b + b * dl / avgdl) if avgdl > 0 else (tf + k1)
        score += num / denom
    return score


def read_doc_chunks(
    task: PublicTask,
    relative_path: str,
    *,
    query: str,
    top_k: int = 3,
    max_chunk_chars: int = 2000,
) -> dict[str, object]:
    """Return top-K markdown sections from a doc, ranked by BM25 overlap with
    the query. Each section is bounded by ``max_chunk_chars``; the caller
    sees only the relevant slices, not the full doc.

    For tiny docs (< 2 * max_chunk_chars) returns the full doc, since
    chunking buys nothing.
    """
    path = resolve_context_path(task, relative_path)
    text = _read_with_encoding_fallback(path)
    if len(text) <= 2 * max_chunk_chars:
        return {
            "path": relative_path,
            "mode": "full",
            "total_chars": len(text),
            "chunks": [{"heading": "(full doc)", "body": text}],
        }

    sections = _split_markdown_sections(text)
    if not sections:
        return {
            "path": relative_path,
            "mode": "head",
            "total_chars": len(text),
            "chunks": [{"heading": "(head)", "body": text[:max_chunk_chars]}],
        }

    q_tokens = {
        w.lower() for w in _DOC_WORD_RE.findall(query or "")
    } - _DOC_STOPWORDS
    sec_tokens = [
        [w.lower() for w in _DOC_WORD_RE.findall(h + " " + b)] for h, b in sections
    ]
    avgdl = sum(len(t) for t in sec_tokens) / max(len(sec_tokens), 1)
    scored: list[tuple[float, int]] = []
    for i, toks in enumerate(sec_tokens):
        s = _bm25_score(q_tokens, toks, avgdl)
        if s > 0:
            scored.append((s, i))
    scored.sort(reverse=True)

    if not scored:
        # No keyword overlap — return the first K sections as a fallback.
        scored = [(0.0, i) for i in range(min(top_k, len(sections)))]

    chunks: list[dict] = []
    for score, i in scored[:top_k]:
        h, b = sections[i]
        if len(b) > max_chunk_chars:
            b = b[:max_chunk_chars].rstrip() + " …[truncated]"
        chunks.append({
            "heading": h,
            "body": b,
            "score": round(float(score), 3),
            "section_index": i,
        })

    return {
        "path": relative_path,
        "mode": "chunked",
        "total_chars": len(text),
        "n_sections": len(sections),
        "query": query,
        "chunks": chunks,
    }

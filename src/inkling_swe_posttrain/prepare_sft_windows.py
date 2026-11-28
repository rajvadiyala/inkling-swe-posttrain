#!/usr/bin/env python3
"""Prepare 32K turn-boundary windowed SFT splits + fixed unseen-repo eval probes for Inkling-2-Mini.

Runs locally (zero GPU needed) on curated Parquet files:
- Keeps traces <= max_est_tokens whole.
- Splits long multi-turn sessions cleanly on user-turn boundaries so every training window has:
    system -> user -> ... -> final assistant (0 unpaired tool calls, strict role alternation).
- For single mega-turns > max_est_tokens, extracts a clean resolution window preserving the original
  user prompt + final debugging/fix arc.
- Exports fixed mid-session probes from unseen val projects + 5 base-intelligence forgetting canaries.
- Runs a non-destructive secret scan (and optional --redact-secrets) before cloud GPU upload.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

from inkling_swe_posttrain.tools_canonical import build_declared_tools


def _get_window_schema() -> Any:
    import pyarrow as pa

    return pa.schema([
        ("example_id", pa.large_string()),
        ("trace_id", pa.large_string()),
        ("harness", pa.large_string()),
        ("project_key", pa.large_string()),
        ("primary_model", pa.large_string()),
        ("window_index", pa.int32()),
        ("window_type", pa.large_string()),  # full | turn_slice | tail_resolution
        ("est_tokens", pa.int32()),
        ("num_messages", pa.int32()),
        ("num_tool_calls", pa.int32()),
        ("has_reasoning", pa.bool_()),
        ("tools_json", pa.large_string()),
        ("messages_json", pa.large_string()),
    ])

_SECRET_PATTERNS = [
    ("openai_key", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{24,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{24,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{24,}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----")),
]

CANARY_PROBES = [
    {
        "probe_id": "canary_01_python_bug",
        "kind": "canary",
        "project_key": "canary",
        "tools": [],
        "messages": [
            {"role": "system", "content": "You are a helpful software engineering assistant."},
            {"role": "user", "content": "Find and fix the subtle bug in this Python function:\n```python\ndef append_item(item, bucket=[]):\n    bucket.append(item)\n    return bucket\n```"},
        ],
        "expected_tool_names": [],
        "expected_has_reasoning": True,
        "reference_summary": "Mutable default argument `bucket=[]` is shared across calls; default to `None` and initialize `bucket = []` inside.",
    },
    {
        "probe_id": "canary_02_rust_borrow",
        "kind": "canary",
        "project_key": "canary",
        "tools": [],
        "messages": [
            {"role": "system", "content": "You are a helpful software engineering assistant."},
            {"role": "user", "content": "Why does this Rust snippet fail to compile, and what is the cleanest fix?\n```rust\nlet mut v = vec![1, 2, 3];\nlet first = &v[0];\nv.push(4);\nprintln!(\"{first}\");\n```"},
        ],
        "expected_tool_names": [],
        "expected_has_reasoning": True,
        "reference_summary": "Immutable borrow `first` is still live when `v.push(4)` mutably borrows `v`; copy the i32 value (`let first = v[0];`) or finish using `first` before `push`.",
    },
    {
        "probe_id": "canary_03_sql_null",
        "kind": "canary",
        "project_key": "canary",
        "tools": [],
        "messages": [
            {"role": "system", "content": "You are a helpful software engineering assistant."},
            {"role": "user", "content": "Why does `SELECT * FROM users WHERE deleted_at != '2026-01-01'` skip rows where `deleted_at` is NULL in PostgreSQL?"},
        ],
        "expected_tool_names": [],
        "expected_has_reasoning": True,
        "reference_summary": "SQL three-valued logic evaluates `NULL != '...'` to UNKNOWN (falsy); use `IS DISTINCT FROM` or `deleted_at IS NULL OR deleted_at != '...'`.",
    },
    {
        "probe_id": "canary_04_git_rebase",
        "kind": "canary",
        "project_key": "canary",
        "tools": [],
        "messages": [
            {"role": "system", "content": "You are a helpful software engineering assistant."},
            {"role": "user", "content": "Explain in 3 concise bullet points when to prefer `git merge` over `git rebase` on a shared branch."},
        ],
        "expected_tool_names": [],
        "expected_has_reasoning": True,
        "reference_summary": "Avoid rewriting published history; preserve exact merge context; prevent forced pushes breaking collaborators.",
    },
    {
        "probe_id": "canary_05_async_race",
        "kind": "canary",
        "project_key": "canary",
        "tools": [],
        "messages": [
            {"role": "system", "content": "You are a helpful software engineering assistant."},
            {"role": "user", "content": "In TypeScript/React, why can a `useEffect` fetch overwrite newer state with a stale response, and how do you prevent it?"},
        ],
        "expected_tool_names": [],
        "expected_has_reasoning": True,
        "reference_summary": "Out-of-order network resolution; prevent with `AbortController` or a cleanup `cancelled` boolean flag.",
    },
]


def _msg_tokens(m: Dict[str, Any]) -> int:
    chars = len(m.get("content") or "") + len(m.get("reasoning_content") or "")
    for tc in (m.get("tool_calls") or []):
        fn = tc.get("function") or {}
        chars += len(fn.get("name") or "") + len(fn.get("arguments") or "")
    return max(8, int(chars / 3.6) + 12)


def _clean_msg(m: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
    if m.get("reasoning_content"):
        out["reasoning_content"] = m["reasoning_content"]
    if m.get("tool_calls"):
        out["tool_calls"] = m["tool_calls"]
    if m.get("tool_call_id"):
        out["tool_call_id"] = m["tool_call_id"]
    if m.get("name"):
        out["name"] = m["name"]
    return out


def _group_atomic_steps(msgs: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group messages into atomic units that must never be split:
    - a single `user` message
    - an `assistant` turn WITH all its paired `tool` response messages immediately following it
    """
    units: List[List[Dict[str, Any]]] = []
    i = 0
    n = len(msgs)
    while i < n:
        m = msgs[i]
        if m["role"] == "assistant" and m.get("tool_calls"):
            grp = [m]
            j = i + 1
            while j < n and msgs[j]["role"] == "tool":
                grp.append(msgs[j])
                j += 1
            units.append(grp)
            i = j
        else:
            units.append([m])
            i += 1
    return units


def _split_user_episodes(units: List[List[Dict[str, Any]]]) -> List[List[List[Dict[str, Any]]]]:
    """Group atomic units into user-initiated episodes [user_unit, asst/tool_units...]."""
    episodes: List[List[List[Dict[str, Any]]]] = []
    cur: List[List[Dict[str, Any]]] = []
    for u in units:
        if u[0]["role"] == "user" and cur:
            episodes.append(cur)
            cur = [u]
        else:
            cur.append(u)
    if cur:
        episodes.append(cur)
    return episodes


def _flatten(units: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    return [m for u in units for m in u]


def validate_window(msgs: List[Dict[str, Any]]) -> bool:
    """Verify strict system -> user -> ... -> final assistant structure with zero orphaned tool calls."""
    if len(msgs) < 3:
        return False
    if msgs[0]["role"] != "system" or msgs[1]["role"] != "user" or msgs[-1]["role"] != "assistant":
        return False
    if msgs[-1].get("tool_calls"):
        return False
    tc_ids: Set[str] = set()
    tr_ids: Set[str] = set()
    for i, m in enumerate(msgs):
        if i > 0 and m["role"] == msgs[i - 1]["role"] and m["role"] in ("user", "assistant"):
            return False
        for tc in (m.get("tool_calls") or []):
            tc_ids.add(tc["id"])
        if m["role"] == "tool" and m.get("tool_call_id"):
            tr_ids.add(m["tool_call_id"])
    return len(tc_ids - tr_ids) == 0


def build_windows_for_trace(row: Dict[str, Any], max_tokens: int) -> List[Tuple[str, List[Dict[str, Any]], int]]:
    """Split a long multi-turn trajectory into clean context windows preserving tool-call pairing."""
    msgs = [_clean_msg(m) for m in row["messages"]]
    if len(msgs) < 3 or msgs[0]["role"] != "system":
        return []
    sys_msg = msgs[0]
    sys_toks = _msg_tokens(sys_msg)
    body = msgs[1:]
    total_toks = sys_toks + sum(_msg_tokens(m) for m in body)

    if total_toks <= max_tokens:
        return [("full", msgs, total_toks)] if validate_window(msgs) else []

    units = _group_atomic_steps(body)
    episodes = _split_user_episodes(units)
    windows: List[Tuple[str, List[Dict[str, Any]], int]] = []

    cur_units: List[List[Dict[str, Any]]] = []
    cur_toks = sys_toks

    def flush_cur() -> None:
        nonlocal cur_units, cur_toks
        if not cur_units:
            return
        w_msgs = [sys_msg] + _flatten(cur_units)
        if validate_window(w_msgs):
            windows.append(("turn_slice", w_msgs, cur_toks))
        cur_units = []
        cur_toks = sys_toks

    for ep in episodes:
        ep_toks = sum(_msg_tokens(m) for u in ep for m in u)
        if sys_toks + ep_toks <= max_tokens:
            if cur_units and cur_toks + ep_toks > max_tokens:
                flush_cur()
            cur_units.extend(ep)
            cur_toks += ep_toks
        else:
            flush_cur()
            if ep[0][0]["role"] != "user" or len(ep) < 2:
                continue
            user_unit = ep[0]
            user_toks = sum(_msg_tokens(m) for m in user_unit)
            if sys_toks + user_toks + 500 > max_tokens:
                continue
            tail_units: List[List[Dict[str, Any]]] = []
            tail_toks = sys_toks + user_toks + 60
            for u in reversed(ep[1:]):
                ut = sum(_msg_tokens(m) for m in u)
                if tail_toks + ut > max_tokens:
                    break
                tail_units.append(u)
                tail_toks += ut
            tail_units.reverse()
            while tail_units and tail_units[0][0]["role"] != "assistant":
                tail_units.pop(0)
            if not tail_units:
                continue
            omitted = len(ep) - 1 - len(tail_units)
            u_copy = dict(user_unit[0])
            if omitted > 0:
                u_copy["content"] = (
                    f"{u_copy['content']}\n\n"
                    f"[Note: {omitted} earlier intermediate tool steps were omitted to fit the context window; "
                    f"continue from the latest workspace state.]"
                )
            w_msgs = [sys_msg, u_copy] + _flatten(tail_units)
            w_toks = sum(_msg_tokens(m) for m in w_msgs)
            if validate_window(w_msgs) and w_toks <= max_tokens + 200:
                windows.append(("tail_resolution", w_msgs, w_toks))

    flush_cur()
    return windows


def scan_and_optionally_redact(text: str, redact: bool, hits: Counter) -> str:
    """Detect and optionally redact common API keys and private key blocks."""
    for name, pat in _SECRET_PATTERNS:
        found = pat.findall(text)
        if found:
            hits[name] += len(found)
            if redact:
                text = pat.sub(f"<REDACTED_{name.upper()}>", text)
    return text


def build_eval_probes(val_rows: List[Dict[str, Any]], max_probe_tokens: int = 10_000, n_probes: int = 30) -> List[Dict[str, Any]]:
    """Extract fixed mid-session probes across unseen val projects right before a real assistant tool/answer turn."""
    probes: List[Dict[str, Any]] = []
    by_proj: Dict[str, List[Dict[str, Any]]] = {}
    for r in val_rows:
        by_proj.setdefault(r["project_key"], []).append(r)

    proj_keys = sorted(by_proj.keys())
    idx_per_proj = {k: 0 for k in proj_keys}
    while len(probes) < n_probes:
        made_progress = False
        for pk in proj_keys:
            if len(probes) >= n_probes:
                break
            plist = by_proj[pk]
            if idx_per_proj[pk] >= len(plist):
                continue
            row = plist[idx_per_proj[pk]]
            idx_per_proj[pk] += 1
            made_progress = True

            msgs = [_clean_msg(m) for m in row["messages"]]
            tok_acc = 0
            best_cut: Optional[int] = None
            for i, m in enumerate(msgs):
                mt = _msg_tokens(m)
                if i >= 2 and m["role"] == "assistant" and tok_acc <= max_probe_tokens:
                    if m.get("tool_calls") and m.get("reasoning_content"):
                        best_cut = i
                        if tok_acc >= 1500:
                            break
                    elif best_cut is None and m.get("tool_calls"):
                        best_cut = i
                tok_acc += mt
                if tok_acc > max_probe_tokens:
                    break

            if best_cut is None:
                continue
            prefix = msgs[:best_cut]
            target = msgs[best_cut]
            if prefix[-1]["role"] == "assistant":
                continue

            probes.append({
                "probe_id": f"val_{len(probes)+1:02d}_{row['harness']}_{pk}",
                "kind": "agent_val",
                "trace_id": row["trace_id"],
                "harness": row["harness"],
                "project_key": pk,
                "primary_model": row.get("primary_model"),
                "tools": json.loads(row["tools_json"]),
                "messages": prefix,
                "expected_tool_names": [tc["function"]["name"] for tc in (target.get("tool_calls") or [])],
                "expected_has_reasoning": bool(target.get("reasoning_content")),
                "reference_summary": (target.get("reasoning_content") or target.get("content") or "")[:300],
            })
        if not made_progress:
            break

    probes.extend(CANARY_PROBES)
    return probes


def process_split(
    in_parquet: str,
    out_parquet: str,
    max_tokens: int,
    redact_secrets: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    window_schema = _get_window_schema()
    pf = pq.ParquetFile(in_parquet)
    os.makedirs(os.path.dirname(out_parquet) or ".", exist_ok=True)
    writer = pq.ParquetWriter(out_parquet, window_schema, compression="zstd")

    wtypes: Counter = Counter()
    secret_hits: Counter = Counter()
    raw_rows_for_probes: List[Dict[str, Any]] = []
    n_source = 0
    n_windows = 0
    total_toks = 0
    total_tc = 0
    buf: List[Dict[str, Any]] = []

    try:
        for rg in range(pf.num_row_groups):
            for row in pf.read_row_group(rg).to_pylist():
                n_source += 1
                if len(raw_rows_for_probes) < 200:
                    raw_rows_for_probes.append(row)
                wins = build_windows_for_trace(row, max_tokens)
                for widx, (wtype, wmsgs, wtoks) in enumerate(wins):
                    used_tools = {
                        tc["function"]["name"]
                        for m in wmsgs
                        for tc in (m.get("tool_calls") or [])
                    }
                    base_tools = {t["function"]["name"] for t in json.loads(row["tools_json"])}
                    tools_json = json.dumps(build_declared_tools(base_tools | used_tools), ensure_ascii=False)
                    msgs_json = json.dumps(wmsgs, ensure_ascii=False)
                    msgs_json = scan_and_optionally_redact(msgs_json, redact_secrets, secret_hits)
                    n_tc = sum(len(m.get("tool_calls") or []) for m in wmsgs)
                    has_rsn = any(bool(m.get("reasoning_content")) for m in wmsgs)

                    buf.append({
                        "example_id": f"{row['trace_id']}#w{widx}",
                        "trace_id": row["trace_id"],
                        "harness": row["harness"],
                        "project_key": row["project_key"],
                        "primary_model": row.get("primary_model") or "unknown",
                        "window_index": widx,
                        "window_type": wtype,
                        "est_tokens": int(wtoks),
                        "num_messages": len(wmsgs),
                        "num_tool_calls": n_tc,
                        "has_reasoning": has_rsn,
                        "tools_json": tools_json,
                        "messages_json": msgs_json,
                    })
                    wtypes[wtype] += 1
                    n_windows += 1
                    total_toks += wtoks
                    total_tc += n_tc
                    if len(buf) >= 100:
                        writer.write_table(pa.Table.from_pylist(buf, schema=window_schema))
                        buf.clear()
        if buf:
            writer.write_table(pa.Table.from_pylist(buf, schema=window_schema))
            buf.clear()
    finally:
        writer.close()

    stats = {
        "source_traces": n_source,
        "window_examples": n_windows,
        "window_types": dict(wtypes),
        "total_est_tokens": total_toks,
        "total_tool_calls": total_tc,
        "parquet_bytes": os.path.getsize(out_parquet),
        "secret_pattern_hits": dict(secret_hits),
        "secrets_redacted": redact_secrets,
    }
    return stats, raw_rows_for_probes


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 32K turn-windowed SFT datasets + fixed eval probes")
    ap.add_argument("--curated-dir", default="data/curated")
    ap.add_argument("--out-dir", default="data/windowed")
    ap.add_argument("--split", choices=("reasoning", "standard"), default="reasoning")
    ap.add_argument("--max-tokens", type=int, default=28000, help="Target max est tokens per window (leaves 4K buffer in 32K)")
    ap.add_argument("--redact-secrets", action="store_true", help="Redact detected API key / private key patterns before cloud upload")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    prefix = "pilot" if args.split == "reasoning" else "standard"
    train_in = os.path.join(args.curated_dir, "parquet", f"sft_{args.split}_train.parquet")
    val_in = os.path.join(args.curated_dir, "parquet", f"sft_{args.split}_val.parquet")
    train_out = os.path.join(args.out_dir, f"{prefix}_train_32k.parquet")
    val_out = os.path.join(args.out_dir, f"{prefix}_val_32k.parquet")

    train_stats, _ = process_split(train_in, train_out, args.max_tokens, args.redact_secrets)
    val_stats, val_rows = process_split(val_in, val_out, args.max_tokens, args.redact_secrets)

    summary = {"split": args.split, "max_est_tokens": args.max_tokens, "train": train_stats, "val": val_stats}

    if args.split == "reasoning":
        probes = build_eval_probes(val_rows, max_probe_tokens=10000, n_probes=30)
        probes_path = os.path.join(args.out_dir, "eval_probes.jsonl")
        probe_hits: Counter = Counter()
        with open(probes_path, "w", encoding="utf-8") as fh:
            for p in probes:
                line = json.dumps(p, ensure_ascii=False)
                line = scan_and_optionally_redact(line, args.redact_secrets, probe_hits)
                fh.write(line + "\n")
        summary["eval_probes"] = {
            "path": probes_path,
            "total": len(probes),
            "agent_val_probes": sum(1 for p in probes if p["kind"] == "agent_val"),
            "canary_probes": sum(1 for p in probes if p["kind"] == "canary"),
            "secret_pattern_hits": dict(probe_hits),
        }

    stats_path = os.path.join(args.out_dir, f"{prefix}_window_stats.json")
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

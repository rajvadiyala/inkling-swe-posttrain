"""Pure-CPU unit tests for canonical tools, windowing, secret redaction, and Inkling output parsing."""
from __future__ import annotations

import json
from collections import Counter

from inkling_swe_posttrain.eval_probes import canonicalize_messages_for_inkling, parse_generation
from inkling_swe_posttrain.prepare_sft_windows import (
    CANARY_PROBES,
    build_windows_for_trace,
    scan_and_optionally_redact,
    validate_window,
)
from inkling_swe_posttrain.tools_canonical import (
    CANONICAL_TOOL_SCHEMAS,
    build_declared_tools,
    normalize_tool_call,
)


def test_canonical_tool_normalization() -> None:
    name, args_json = normalize_tool_call("Bash", json.dumps({"cmd": ["pytest", "-q"], "cwd": "/repo"}))
    assert name == "shell"
    assert json.loads(args_json) == {"command": "pytest -q", "workdir": "/repo"}

    name2, args2 = normalize_tool_call("Read", json.dumps({"filePath": "app.py", "read_range": [10, 40]}))
    assert name2 == "read_file"
    assert json.loads(args2) == {"path": "app.py", "start_line": 10, "end_line": 40}

    # Unknown / MCP tools remain intact
    mcp_name, mcp_args = normalize_tool_call("custom_mcp_query", json.dumps({"table": "users"}))
    assert mcp_name == "custom_mcp_query"
    assert json.loads(mcp_args) == {"table": "users"}


def test_build_declared_tools_covers_canonical_and_custom() -> None:
    assert len(CANONICAL_TOOL_SCHEMAS) == 24
    declared = build_declared_tools({"shell", "read_file", "custom_tool"})
    names = [t["function"]["name"] for t in declared]
    assert names == ["custom_tool", "read_file", "shell"]


def test_windowing_preserves_atomic_tool_pairs() -> None:
    trace = {
        "messages": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Check tests."},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Let's run pytest first to see failures.",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "shell", "arguments": '{"command": "pytest"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "shell", "content": "1 passed"},
            {"role": "assistant", "content": "All tests pass."},
        ]
    }
    wins = build_windows_for_trace(trace, max_tokens=4096)
    assert len(wins) == 1
    wtype, wmsgs, _ = wins[0]
    assert wtype == "full"
    assert validate_window(wmsgs)

    # Orphaned tool call must fail validation
    bad_msgs = trace["messages"][:3] + [{"role": "assistant", "content": "Done"}]
    assert not validate_window(bad_msgs)


def test_secret_redaction() -> None:
    hits: Counter = Counter()
    fake_tok = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"
    redacted = scan_and_optionally_redact(f"token={fake_tok}", redact=True, hits=hits)
    assert hits["github_pat"] == 1
    assert fake_tok not in redacted
    assert "<REDACTED_GITHUB_PAT>" in redacted


def test_inkling_message_canonicalizer_and_parser() -> None:
    msgs = [
        {"role": "user", "content": "Read main.py"},
        {
            "role": "assistant",
            "name": "agent",
            "content": "",
            "tool_calls": [
                {"id": "tc1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "main.py"}'}}
            ],
        },
    ]
    canon = canonicalize_messages_for_inkling(msgs)
    assert "name" not in canon[1]
    assert canon[1]["tool_calls"][0]["function"]["arguments"] == {"path": "main.py"}

    raw_output = (
        '<|content_thinking|>Need to inspect main.py before editing any functions.<|end_message|>'
        '<|content_invoke_tool_json|>{"name": "read_file", "args": {"path": "main.py"}}<|end_message|>'
    )
    parsed = parse_generation(raw_output)
    assert parsed["has_thinking"] is True
    assert parsed["tool_calls"] == [{"name": "read_file", "arguments": {"path": "main.py"}}]
    assert len(CANARY_PROBES) == 5

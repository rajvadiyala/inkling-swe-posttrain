"""Canonical software-engineering tool definitions and cross-harness normalizer."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Set, Tuple

CANONICAL_TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "shell": {
        "type": "function",
        "function": {
            "name": "shell",
            "description": "Execute a shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "workdir": {"type": "string", "description": "Optional working directory."},
                    "timeout_ms": {"type": "integer", "description": "Optional timeout in milliseconds."},
                    "background": {"type": "boolean", "description": "Whether to run in the background."},
                },
                "required": ["command"],
            },
        },
    },
    "read_file": {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file, optionally within a line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file."},
                    "start_line": {"type": "integer", "description": "1-based start line."},
                    "end_line": {"type": "integer", "description": "1-based end line."},
                    "offset": {"type": "integer", "description": "Line offset."},
                    "limit": {"type": "integer", "description": "Maximum number of lines to read."},
                },
                "required": ["path"],
            },
        },
    },
    "edit_file": {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace a target string with a new string in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file."},
                    "old_str": {"type": "string", "description": "Exact existing text to replace."},
                    "new_str": {"type": "string", "description": "Replacement text."},
                    "replace_all": {"type": "boolean", "description": "Replace all occurrences if true."},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    "multi_edit_file": {
        "type": "function",
        "function": {
            "name": "multi_edit_file",
            "description": "Apply multiple targeted string replacements across one or more files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "replacements": {"type": "array", "items": {"type": "object"}, "description": "List of file edit objects."},
                    "explanation": {"type": "string", "description": "Optional summary of edits."},
                },
                "required": ["replacements"],
            },
        },
    },
    "apply_patch": {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Apply a unified/structured multi-file patch to the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "patch": {"type": "string", "description": "Patch text to apply."},
                },
                "required": ["patch"],
            },
        },
    },
    "write_file": {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with the given content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to write."},
                    "content": {"type": "string", "description": "Full file contents."},
                },
                "required": ["path", "content"],
            },
        },
    },
    "create_directory": {
        "type": "function",
        "function": {
            "name": "create_directory",
            "description": "Create a directory (and parent directories if needed).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path to create."},
                },
                "required": ["path"],
            },
        },
    },
    "grep_search": {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search file contents in the workspace by text or regular expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Search query or regex pattern."},
                    "path": {"type": "string", "description": "Optional directory or file path."},
                    "glob": {"type": "string", "description": "Optional file glob filter."},
                    "is_regexp": {"type": "boolean", "description": "Treat pattern as regex."},
                    "max_results": {"type": "integer", "description": "Maximum matches to return."},
                },
                "required": ["pattern"],
            },
        },
    },
    "semantic_search": {
        "type": "function",
        "function": {
            "name": "semantic_search",
            "description": "Run a semantic/natural-language search across the codebase.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural-language search query."},
                    "path": {"type": "string", "description": "Optional scope path."},
                    "max_results": {"type": "integer", "description": "Maximum results."},
                },
                "required": ["query"],
            },
        },
    },
    "find_files": {
        "type": "function",
        "function": {
            "name": "find_files",
            "description": "Find files matching a glob or filename pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob or filename pattern."},
                    "path": {"type": "string", "description": "Optional root path."},
                    "max_results": {"type": "integer", "description": "Maximum results."},
                },
                "required": ["pattern"],
            },
        },
    },
    "list_dir": {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and subdirectories in a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path."},
                },
                "required": ["path"],
            },
        },
    },
    "todo_write": {
        "type": "function",
        "function": {
            "name": "todo_write",
            "description": "Create or update the agent's structured task/plan checklist.",
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {"type": "array", "description": "List of task items.", "items": {"type": "object"}},
                    "explanation": {"type": "string", "description": "Optional status note."},
                },
                "required": ["todos"],
            },
        },
    },
    "spawn_agent": {
        "type": "function",
        "function": {
            "name": "spawn_agent",
            "description": "Delegate a scoped subtask to a subagent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Task instructions for the subagent."},
                    "description": {"type": "string", "description": "Short label for the subtask."},
                    "agent_type": {"type": "string", "description": "Optional specialist role/type."},
                },
                "required": ["prompt"],
            },
        },
    },
    "wait_agent": {
        "type": "function",
        "function": {
            "name": "wait_agent",
            "description": "Wait for one or more spawned subagents to finish and return results.",
            "parameters": {
                "type": "object",
                "properties": {
                    "targets": {"type": "array", "items": {"type": "string"}, "description": "Subagent IDs to await."},
                    "timeout_ms": {"type": "integer", "description": "Optional wait timeout in ms."},
                },
                "required": ["targets"],
            },
        },
    },
    "close_agent": {
        "type": "function",
        "function": {
            "name": "close_agent",
            "description": "Terminate or close a spawned subagent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Subagent ID to close."},
                },
                "required": ["target"],
            },
        },
    },
    "exec": {
        "type": "function",
        "function": {
            "name": "exec",
            "description": "Run a JavaScript orchestration script to compose and execute workspace tool calls.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "JavaScript code to evaluate."},
                    "title": {"type": "string", "description": "Optional short label."},
                    "timeout_ms": {"type": "integer", "description": "Optional timeout in ms."},
                },
                "required": ["code"],
            },
        },
    },
    "wait": {
        "type": "function",
        "function": {
            "name": "wait",
            "description": "Wait for a running background command or execution cell to produce output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cell_id": {"type": "string", "description": "Execution cell or session identifier."},
                    "yield_time_ms": {"type": "integer", "description": "Wait duration in ms."},
                    "max_tokens": {"type": "integer", "description": "Maximum output tokens to return."},
                    "terminate": {"type": "boolean", "description": "Whether to terminate the running cell."},
                },
            },
        },
    },
    "write_stdin": {
        "type": "function",
        "function": {
            "name": "write_stdin",
            "description": "Send input characters to an interactive terminal session and read output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Terminal session ID."},
                    "chars": {"type": "string", "description": "Characters to write to stdin."},
                    "yield_time_ms": {"type": "integer", "description": "Wait duration in ms."},
                    "max_output_tokens": {"type": "integer", "description": "Maximum output tokens."},
                },
                "required": ["session_id"],
            },
        },
    },
    "get_terminal_output": {
        "type": "function",
        "function": {
            "name": "get_terminal_output",
            "description": "Read recent output from a background terminal process.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "Terminal process ID."},
                },
                "required": ["id"],
            },
        },
    },
    "memory": {
        "type": "function",
        "function": {
            "name": "memory",
            "description": "Read, create, or edit persistent agent memory notes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Memory operation (view, create, str_replace, etc.)."},
                    "path": {"type": "string", "description": "Memory file path."},
                    "file_text": {"type": "string", "description": "Content when creating a file."},
                    "old_str": {"type": "string", "description": "Existing text to replace."},
                    "new_str": {"type": "string", "description": "Replacement text."},
                },
                "required": ["command"],
            },
        },
    },
    "get_changed_files": {
        "type": "function",
        "function": {
            "name": "get_changed_files",
            "description": "List modified/untracked files in the git repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "repository_path": {"type": "string", "description": "Optional git repository path."},
                },
            },
        },
    },
    "web_search": {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for documentation or up-to-date information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                },
                "required": ["query"],
            },
        },
    },
    "web_fetch": {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch and read a web page by URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Target URL."},
                    "objective": {"type": "string", "description": "Optional extraction goal."},
                },
                "required": ["url"],
            },
        },
    },
    "get_diagnostics": {
        "type": "function",
        "function": {
            "name": "get_diagnostics",
            "description": "Retrieve compiler/linter errors and diagnostics for files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "paths": {"type": "array", "items": {"type": "string"}, "description": "Target file paths."},
                },
            },
        },
    },
}

_SHELL_ALIASES = {"shell_command", "exec_command", "shell", "Bash", "bash", "run_in_terminal"}
_READ_ALIASES = {"Read", "read", "read_file"}
_EDIT_ALIASES = {"edit_file", "edit", "replace_string_in_file"}
_MULTI_EDIT_ALIASES = {"multi_replace_string_in_file", "multi_edit_file"}
_WRITE_ALIASES = {"create_file", "write"}
_GREP_ALIASES = {"Grep", "grep", "grep_search"}
_FIND_ALIASES = {"glob", "file_search"}
_LIST_DIR_ALIASES = {"list_dir", "list_directory"}
_TODO_ALIASES = {"todo_write", "todowrite", "manage_todo_list", "update_plan"}
_AGENT_ALIASES = {
    "Task", "task", "runSubagent", "spawn_agent",
    "oracle", "finder", "codebase_search_agent", "search_subagent",
}
_EXEC_ALIASES = {"exec", "js"}
_WEB_SEARCH_ALIASES = {"web_search", "websearch"}
_WEB_FETCH_ALIASES = {"read_web_page", "webfetch"}
_DIAG_ALIASES = {"get_diagnostics", "get_errors"}


def _drop_none(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def _parse_args(raw: str) -> Tuple[Optional[Dict[str, Any]], str]:
    try:
        obj = json.loads(raw) if raw else {}
        if isinstance(obj, dict):
            return obj, raw
        return None, raw
    except Exception:
        return None, raw


def normalize_tool_call(name: str, raw_arguments: str) -> Tuple[str, str]:
    """Map harness-specific tool names and argument keys to canonical equivalents."""
    args, orig = _parse_args(raw_arguments)
    if args is None:
        return name, orig

    if name in _SHELL_ALIASES:
        cmd = args.get("command") or args.get("cmd")
        if isinstance(cmd, list):
            cmd = " ".join(str(x) for x in cmd)
        norm = _drop_none({
            "command": str(cmd) if cmd is not None else "",
            "workdir": args.get("workdir") or args.get("cwd"),
            "timeout_ms": args.get("timeout_ms") or args.get("timeout"),
            "background": args.get("isBackground") if "isBackground" in args else args.get("run_in_background"),
        })
        return "shell", json.dumps(norm, ensure_ascii=False)

    if name in _READ_ALIASES:
        path = args.get("path") or args.get("filePath") or ""
        start = args.get("startLine") or args.get("start_line")
        end = args.get("endLine") or args.get("end_line")
        rr = args.get("read_range")
        if isinstance(rr, list) and len(rr) == 2 and start is None:
            start, end = rr[0], rr[1]
        norm = _drop_none({
            "path": path,
            "start_line": start,
            "end_line": end,
            "offset": args.get("offset"),
            "limit": args.get("limit"),
        })
        return "read_file", json.dumps(norm, ensure_ascii=False)

    if name in _EDIT_ALIASES:
        norm = _drop_none({
            "path": args.get("path") or args.get("filePath") or "",
            "old_str": args.get("old_str") if "old_str" in args else args.get("oldString", ""),
            "new_str": args.get("new_str") if "new_str" in args else args.get("newString", ""),
            "replace_all": args.get("replace_all") if "replace_all" in args else args.get("replaceAll"),
        })
        return "edit_file", json.dumps(norm, ensure_ascii=False)

    if name in _MULTI_EDIT_ALIASES:
        norm = _drop_none({
            "replacements": args.get("replacements") or [],
            "explanation": args.get("explanation"),
        })
        return "multi_edit_file", json.dumps(norm, ensure_ascii=False)

    if name == "apply_patch":
        patch = args.get("input") if "input" in args else args.get("patch", "")
        return "apply_patch", json.dumps({"patch": patch}, ensure_ascii=False)

    if name in _WRITE_ALIASES:
        norm = {
            "path": args.get("path") or args.get("filePath") or "",
            "content": args.get("content", ""),
        }
        return "write_file", json.dumps(norm, ensure_ascii=False)

    if name == "create_directory":
        path = args.get("dirPath") or args.get("path") or ""
        return "create_directory", json.dumps({"path": path}, ensure_ascii=False)

    if name in _GREP_ALIASES:
        norm = _drop_none({
            "pattern": args.get("pattern") or args.get("query") or "",
            "path": args.get("path"),
            "glob": args.get("glob") or args.get("include") or args.get("includePattern"),
            "is_regexp": args.get("isRegexp") if "isRegexp" in args else args.get("is_regexp"),
            "max_results": args.get("maxResults") or args.get("limit"),
        })
        return "grep_search", json.dumps(norm, ensure_ascii=False)

    if name == "semantic_search":
        norm = _drop_none({
            "query": args.get("query") or "",
            "path": args.get("path"),
            "max_results": args.get("max_results") or args.get("top_k") or args.get("maxResults"),
        })
        return "semantic_search", json.dumps(norm, ensure_ascii=False)

    if name in _FIND_ALIASES:
        norm = _drop_none({
            "pattern": args.get("pattern") or args.get("filePattern") or args.get("query") or "",
            "path": args.get("path"),
            "max_results": args.get("maxResults") or args.get("limit"),
        })
        return "find_files", json.dumps(norm, ensure_ascii=False)

    if name in _LIST_DIR_ALIASES:
        return "list_dir", json.dumps({"path": args.get("path") or args.get("dirPath") or "."}, ensure_ascii=False)

    if name in _TODO_ALIASES:
        todos = args.get("todos") or args.get("todoList") or args.get("plan") or []
        norm = _drop_none({
            "todos": todos,
            "explanation": args.get("explanation"),
        })
        return "todo_write", json.dumps(norm, ensure_ascii=False)

    if name in _AGENT_ALIASES:
        prompt = args.get("prompt") or args.get("message") or args.get("task") or args.get("query") or ""
        norm = _drop_none({
            "prompt": prompt,
            "description": args.get("description"),
            "agent_type": (
                args.get("agent_type")
                or args.get("subagent_type")
                or args.get("agentName")
                or (name if name in ("oracle", "finder", "codebase_search_agent", "search_subagent") else None)
            ),
        })
        return "spawn_agent", json.dumps(norm, ensure_ascii=False)

    if name == "wait_agent":
        norm = _drop_none({
            "targets": args.get("targets") or [],
            "timeout_ms": args.get("timeout_ms"),
        })
        return "wait_agent", json.dumps(norm, ensure_ascii=False)

    if name == "close_agent":
        return "close_agent", json.dumps({"target": args.get("target") or ""}, ensure_ascii=False)

    if name in _EXEC_ALIASES:
        code = args.get("code") if "code" in args else args.get("input", "")
        norm = _drop_none({
            "code": str(code) if code is not None else "",
            "title": args.get("title"),
            "timeout_ms": args.get("timeout_ms"),
        })
        return "exec", json.dumps(norm, ensure_ascii=False)

    if name == "wait":
        norm = _drop_none({
            "cell_id": str(args["cell_id"]) if args.get("cell_id") is not None else None,
            "yield_time_ms": args.get("yield_time_ms"),
            "max_tokens": args.get("max_tokens"),
            "terminate": args.get("terminate"),
        })
        return "wait", json.dumps(norm, ensure_ascii=False)

    if name == "write_stdin":
        norm = _drop_none({
            "session_id": str(args.get("session_id") or ""),
            "chars": args.get("chars"),
            "yield_time_ms": args.get("yield_time_ms"),
            "max_output_tokens": args.get("max_output_tokens"),
        })
        return "write_stdin", json.dumps(norm, ensure_ascii=False)

    if name == "get_terminal_output":
        tid = args.get("id") or args.get("terminalId") or ""
        return "get_terminal_output", json.dumps({"id": str(tid)}, ensure_ascii=False)

    if name == "memory":
        norm = _drop_none({
            "command": args.get("command") or "",
            "path": args.get("path"),
            "file_text": args.get("file_text"),
            "old_str": args.get("old_str"),
            "new_str": args.get("new_str"),
        })
        return "memory", json.dumps(norm, ensure_ascii=False)

    if name == "get_changed_files":
        norm = _drop_none({"repository_path": args.get("repositoryPath") or args.get("repository_path")})
        return "get_changed_files", json.dumps(norm, ensure_ascii=False)

    if name in _WEB_SEARCH_ALIASES:
        q = args.get("query")
        if not q and isinstance(args.get("queries"), list) and args["queries"]:
            q = args["queries"][0]
        norm = _drop_none({"query": q or json.dumps(args, ensure_ascii=False)})
        return "web_search", json.dumps(norm, ensure_ascii=False)

    if name in _WEB_FETCH_ALIASES:
        norm = _drop_none({
            "url": args.get("url") or "",
            "objective": args.get("objective") or args.get("prompt"),
        })
        return "web_fetch", json.dumps(norm, ensure_ascii=False)

    if name in _DIAG_ALIASES:
        paths = args.get("filePaths") or args.get("paths")
        if paths is None and args.get("path"):
            paths = [args["path"]]
        return "get_diagnostics", json.dumps(_drop_none({"paths": paths}), ensure_ascii=False)

    # Preserve specialized/MCP tools intact
    return name, orig


def build_declared_tools(tool_names: Set[str]) -> List[Dict[str, Any]]:
    """Return explicit OpenAI tool schemas for all tools invoked in a trajectory."""
    declared: List[Dict[str, Any]] = []
    for name in sorted(tool_names):
        if name in CANONICAL_TOOL_SCHEMAS:
            declared.append(CANONICAL_TOOL_SCHEMAS[name])
        else:
            declared.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": f"Workspace or MCP tool `{name}`.",
                    "parameters": {"type": "object", "properties": {}, "additionalProperties": True},
                },
            })
    return declared

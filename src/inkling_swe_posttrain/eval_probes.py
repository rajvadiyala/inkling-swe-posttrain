#!/usr/bin/env python3
"""Evaluate base or LoRA-adapted Inkling-2-Mini on fixed unseen-repo probes + forgetting canaries."""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from typing import Any, Dict, List, Optional

# Native Inkling-2-Mini tokens from chat_template.jinja + fallback generic tags
_INK_THINK_RE = re.compile(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|$)", re.DOTALL)
_INK_TEXT_RE = re.compile(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|$)", re.DOTALL)
_INK_TOOL_RE = re.compile(r"<\|content_invoke_tool_json\|>\s*(\{.*?\})\s*(?:<\|end_message\|>|$)", re.DOTALL)
_THINK_FALLBACK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_TOOL_FALLBACK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_HOST_PATH_LEAK_RE = re.compile(r"(?:[A-Za-z]:\\\\|C:\\\\Users\\\\|D:\\\\)", re.IGNORECASE)


def canonicalize_messages_for_inkling(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Parse tool_call JSON string arguments into dicts as required by Inkling-2-Mini's Jinja template."""
    out: List[Dict[str, Any]] = []
    for m in messages:
        cm = dict(m)
        if cm.get("role") == "assistant":
            cm.pop("name", None)  # Inkling template requires assistant.name == tc.name if set
            tcs = cm.get("tool_calls")
            if tcs:
                new_tcs = []
                for tc in tcs:
                    fn = dict(tc["function"])
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            parsed = json.loads(raw_args) if raw_args.strip() else {}
                        except Exception:
                            parsed = {"raw": raw_args}
                        if not isinstance(parsed, dict):
                            parsed = {"value": parsed}
                        fn["arguments"] = parsed
                    elif not isinstance(raw_args, dict):
                        fn["arguments"] = {}
                    new_tcs.append({"id": tc.get("id", ""), "type": "function", "function": fn})
                cm["tool_calls"] = new_tcs
        out.append(cm)
    return out


def parse_generation(text: str) -> Dict[str, Any]:
    """Extract thinking, visible prose, and tool calls from Inkling-2-Mini native output."""
    think_chunks = _INK_THINK_RE.findall(text) or _THINK_FALLBACK_RE.findall(text)
    thinking_txt = "\n".join(c.strip() for c in think_chunks if c.strip())
    has_thinking = len(thinking_txt) >= 20

    tool_calls: List[Dict[str, Any]] = []
    for pat in (_INK_TOOL_RE, _TOOL_FALLBACK_RE):
        for raw_json in pat.findall(text):
            try:
                obj = json.loads(raw_json)
                if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                    tool_calls.append({
                        "name": obj["name"],
                        "arguments": obj.get("args") if "args" in obj else obj.get("arguments", {}),
                    })
            except Exception:
                pass
        if tool_calls:
            break

    text_chunks = _INK_TEXT_RE.findall(text)
    if text_chunks:
        visible = "\n".join(c.strip() for c in text_chunks if c.strip())
    else:
        visible = _INK_THINK_RE.sub("", text)
        visible = _INK_TOOL_RE.sub("", visible)
        visible = re.sub(r"<\|[^|]+\|>", "", visible).strip()

    return {
        "has_thinking": has_thinking,
        "thinking_chars": len(thinking_txt),
        "tool_calls": tool_calls,
        "visible_text": visible,
    }


def run_probe_eval(
    model: Any,
    processor: Any,
    probes_path: str,
    *,
    step: int,
    max_agent_probes: int = 6,
    max_canary_probes: int = 3,
    max_new_tokens: int = 320,
    max_prompt_tokens: int = 8192,
    scoreboard_md: Optional[str] = None,
    out_json: Optional[str] = None,
) -> Dict[str, Any]:
    import torch

    tok = getattr(processor, "tokenizer", processor)
    with open(probes_path, encoding="utf-8") as fh:
        all_probes = [json.loads(ln) for ln in fh if ln.strip()]
    agent_probes = [p for p in all_probes if p["kind"] == "agent_val"][:max_agent_probes]
    canary_probes = [p for p in all_probes if p["kind"] == "canary"][:max_canary_probes]
    selected = agent_probes + canary_probes

    t0 = time.time()
    was_training = model.training
    model.eval()
    try:
        from unsloth import FastLanguageModel
        FastLanguageModel.for_inference(model)
    except Exception:
        pass

    results: List[Dict[str, Any]] = []
    agent_total = 0
    agent_valid_tool = 0
    agent_top1_match = 0
    agent_thinking = 0
    canary_total = 0
    canary_clean = 0

    for p in selected:
        msgs = canonicalize_messages_for_inkling(p["messages"])
        tools = p.get("tools") or None
        eff = "low" if p["kind"] == "canary" else "high"
        prompt_text = processor.apply_chat_template(
            msgs,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=eff,
        )
        enc = tok(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_prompt_tokens,
        ).to(model.device)
        in_len = enc["input_ids"].shape[1]

        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        new_tokens = gen[0][in_len:]
        raw_out = tok.decode(new_tokens, skip_special_tokens=False)
        parsed = parse_generation(raw_out)

        declared = {t["function"]["name"] for t in (tools or [])}
        expected = p.get("expected_tool_names") or []
        emitted_names = [tc["name"] for tc in parsed["tool_calls"]]
        valid_declared = bool(emitted_names) and all(n in declared for n in emitted_names)
        top1_match = bool(emitted_names) and (emitted_names[0] in expected)

        if p["kind"] == "agent_val":
            agent_total += 1
            if valid_declared:
                agent_valid_tool += 1
            if top1_match:
                agent_top1_match += 1
            if parsed["has_thinking"]:
                agent_thinking += 1
        else:
            canary_total += 1
            no_spurious_tool = len(emitted_names) == 0
            no_host_leak = not _HOST_PATH_LEAK_RE.search(parsed["visible_text"])
            substantive = len(parsed["visible_text"]) >= 40
            if no_spurious_tool and no_host_leak and substantive:
                canary_clean += 1

        results.append({
            "probe_id": p["probe_id"],
            "kind": p["kind"],
            "expected_tools": expected,
            "emitted_tools": emitted_names,
            "valid_declared": valid_declared,
            "top1_match": top1_match,
            "has_thinking": parsed["has_thinking"],
            "thinking_chars": parsed["thinking_chars"],
            "output_preview": raw_out[:600],
        })

    try:
        from unsloth import FastLanguageModel
        FastLanguageModel.for_training(model)
    except Exception:
        pass
    if was_training:
        model.train()

    metrics = {
        "step": step,
        "elapsed_s": round(time.time() - t0, 1),
        "agent_probes": agent_total,
        "tool_valid_pct": round(100.0 * agent_valid_tool / max(1, agent_total), 1),
        "tool_top1_pct": round(100.0 * agent_top1_match / max(1, agent_total), 1),
        "thinking_pct": round(100.0 * agent_thinking / max(1, agent_total), 1),
        "canary_clean_pct": round(100.0 * canary_clean / max(1, canary_total), 1),
        "results": results,
    }

    if out_json:
        os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2, ensure_ascii=False)

    if scoreboard_md:
        os.makedirs(os.path.dirname(scoreboard_md) or ".", exist_ok=True)
        new_file = not os.path.exists(scoreboard_md)
        with open(scoreboard_md, "a", encoding="utf-8") as fh:
            if new_file:
                fh.write("# Inkling-2-Mini Live Training Scoreboard\n\n")
                fh.write("| Step | Tool JSON Valid | Next-Tool Top-1 | Thinking % | Canary Clean | Eval Time |\n")
                fh.write("|---:|---:|---:|---:|---:|---:|\n")
            fh.write(
                f"| {step} | {metrics['tool_valid_pct']:.1f}% | {metrics['tool_top1_pct']:.1f}% | "
                f"{metrics['thinking_pct']:.1f}% | {metrics['canary_clean_pct']:.1f}% | {metrics['elapsed_s']}s |\n"
            )
            fh.write(f"\n<details><summary>Step {step} sample generations (2 agent + 1 canary)</summary>\n\n")
            samples = [r for r in results if r["kind"] == "agent_val"][:2] + [r for r in results if r["kind"] == "canary"][:1]
            for s in samples:
                fh.write(
                    f"**{s['probe_id']}** — expected `{s['expected_tools']}`, emitted `{s['emitted_tools']}`, "
                    f"thinking={s['has_thinking']} ({s['thinking_chars']} chars)\n```text\n{s['output_preview']}\n```\n\n"
                )
            fh.write("</details>\n\n")

    print(
        f"[eval step={step}] tool_valid={metrics['tool_valid_pct']:.1f}% "
        f"top1={metrics['tool_top1_pct']:.1f}% thinking={metrics['thinking_pct']:.1f}% "
        f"canary={metrics['canary_clean_pct']:.1f}% ({metrics['elapsed_s']}s)",
        flush=True,
    )
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone Inkling-2-Mini probe evaluator")
    ap.add_argument("--model", default="unsloth/Inkling-2-Mini")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--probes", default="data/windowed/eval_probes.jsonl")
    ap.add_argument("--max-seq-length", type=int, default=32768)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--max-agent-probes", type=int, default=30)
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--out-dir", default="outputs/eval")
    args = ap.parse_args()

    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel

    load_path = args.adapter if args.adapter else args.model
    model, processor = FastLanguageModel.from_pretrained(
        model_name=load_path,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=args.load_in_4bit,
    )
    run_probe_eval(
        model,
        processor,
        args.probes,
        step=args.step,
        max_agent_probes=args.max_agent_probes,
        scoreboard_md=os.path.join(args.out_dir, "live_scoreboard.md"),
        out_json=os.path.join(args.out_dir, f"eval_step_{args.step:04d}.json"),
    )


if __name__ == "__main__":
    main()

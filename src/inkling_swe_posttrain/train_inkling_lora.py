#!/usr/bin/env python3
"""Inkling-2-Mini Unsloth LoRA Trainer with Native Exact Assistant-Only Loss Masking.

Supports:
- Single-GPU cloud training (A100 80GB / RTX PRO 6000 96GB)
- `--init-from-adapter <ckpt_dir>`: initialize trained LoRA weights with a fresh cosine LR schedule
- `--auto-resume`: automatically resume from the newest `checkpoint-*` inside `--out-dir`
- `--skip-first-examples N`: skip examples already seen in an earlier pilot run
"""
from __future__ import annotations

import unsloth  # Must be imported before transformers/trl for fused kernels
import argparse
import glob
import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import pyarrow.parquet as pq
import torch
from datasets import Dataset, load_from_disk
from peft import set_peft_model_state_dict
from safetensors.torch import load_file as load_safetensors
from transformers import Trainer, TrainerCallback, TrainingArguments
from unsloth import FastLanguageModel

from inkling_swe_posttrain.eval_probes import canonicalize_messages_for_inkling, run_probe_eval


def tokenize_with_assistant_mask(
    row: Dict[str, Any],
    processor: Any,
    max_seq_length: int,
) -> Dict[str, Any]:
    """Use Inkling-2-Mini's native {% generation %} template tags for single-pass exact assistant masking."""
    messages = canonicalize_messages_for_inkling(json.loads(row["messages_json"]))
    tools = json.loads(row["tools_json"])

    out = processor.apply_chat_template(
        messages,
        tools=tools or None,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    input_ids = out["input_ids"]
    if input_ids and isinstance(input_ids[0], list):
        input_ids = input_ids[0]
    mask = out.get("assistant_masks")
    if mask and isinstance(mask[0], list):
        mask = mask[0]

    input_ids = list(input_ids[:max_seq_length])
    mask = list(mask[:max_seq_length]) if mask else [1] * len(input_ids)
    labels = [tid if m == 1 else -100 for tid, m in zip(input_ids, mask)]
    n_unmasked = sum(1 for m in mask if m == 1)

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "seq_len": len(input_ids),
        "unmasked_tokens": n_unmasked,
    }


def load_tokenized_split(
    parquet_path: str,
    processor: Any,
    max_seq_length: int,
    max_examples: Optional[int] = None,
    cache_dir: Optional[str] = None,
) -> Dataset:
    if cache_dir and os.path.isdir(cache_dir):
        ds = load_from_disk(cache_dir)
        print(f"[data] Loaded cached {len(ds)} examples from {cache_dir} (clip in collator to {max_seq_length})", flush=True)
        return ds
    rows = pq.read_table(parquet_path, columns=["example_id", "tools_json", "messages_json"]).to_pylist()
    if max_examples is not None:
        rows = rows[:max_examples]
    t0 = time.time()
    records = []
    tot_tok = 0
    tot_unmasked = 0
    for r in rows:
        item = tokenize_with_assistant_mask(r, processor, max_seq_length)
        if item["unmasked_tokens"] < 16:
            continue
        tot_tok += item["seq_len"]
        tot_unmasked += item["unmasked_tokens"]
        records.append({
            "input_ids": item["input_ids"],
            "attention_mask": item["attention_mask"],
            "labels": item["labels"],
        })
    pct = 100.0 * tot_unmasked / max(1, tot_tok)
    print(
        f"[data] {os.path.basename(parquet_path)}: {len(records)}/{len(rows)} examples | "
        f"{tot_tok/1e6:.2f}M total tokens | {tot_unmasked/1e6:.2f}M assistant-loss tokens ({pct:.1f}%) "
        f"in {time.time()-t0:.1f}s",
        flush=True,
    )
    ds = Dataset.from_list(records)
    if cache_dir:
        os.makedirs(os.path.dirname(cache_dir) or ".", exist_ok=True)
        ds.save_to_disk(cache_dir)
    return ds


def find_latest_checkpoint(out_dir: str) -> Optional[str]:
    if not os.path.isdir(out_dir):
        return None
    ckpts = []
    for p in glob.glob(os.path.join(out_dir, "checkpoint-*")):
        m = re.search(r"checkpoint-(\d+)$", p)
        if m and os.path.isdir(p):
            ckpts.append((int(m.group(1)), p))
    if not ckpts:
        return None
    ckpts.sort()
    return ckpts[-1][1]


def load_adapter_weights_into_peft(model: Any, adapter_dir: str) -> None:
    st_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    bin_path = os.path.join(adapter_dir, "adapter_model.bin")
    if os.path.exists(st_path):
        sd = load_safetensors(st_path, device="cpu")
    elif os.path.exists(bin_path):
        sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin in {adapter_dir}")
    res = set_peft_model_state_dict(model, sd)
    unexp = getattr(res, "unexpected_keys", [])
    print(
        f"[adapter] Loaded {len(sd)} LoRA tensors from {adapter_dir} "
        f"(unexpected_keys={len(unexp)})",
        flush=True,
    )
    if unexp:
        print(f"[adapter] WARNING unexpected keys sample: {unexp[:5]}", flush=True)


class SingleExampleCollator:
    def __init__(self, pad_token_id: int, max_seq_length: int):
        self.pad_token_id = pad_token_id
        self.max_seq_length = max_seq_length

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        clipped = [
            {
                "input_ids": f["input_ids"][: self.max_seq_length],
                "attention_mask": f["attention_mask"][: self.max_seq_length],
                "labels": f["labels"][: self.max_seq_length],
            }
            for f in features
        ]
        max_len = max(len(f["input_ids"]) for f in clipped)
        input_ids, attn, labels = [], [], []
        for f in clipped:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            attn.append(f["attention_mask"] + [0] * pad)
            labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class LiveScoreboardCallback(TrainerCallback):
    """Logs assistant-only val_loss every eval_steps and runs generative probes at probe_every intervals."""

    def __init__(self, processor: Any, probes_path: str, out_dir: str, max_agent_probes: int, probe_every: int):
        self.processor = processor
        self.probes_path = probes_path
        self.out_dir = out_dir
        self.max_agent_probes = max_agent_probes
        self.probe_every = probe_every
        self.scoreboard_md = os.path.join(out_dir, "live_scoreboard.md")

    def on_evaluate(self, args, state, control, model=None, metrics=None, **kwargs):
        if metrics:
            vl = metrics.get("eval_loss")
            if vl is not None:
                os.makedirs(self.out_dir, exist_ok=True)
                with open(self.scoreboard_md, "a", encoding="utf-8") as fh:
                    fh.write(f"> **Step {state.global_step} assistant-only val_loss:** `{vl:.4f}`\n\n")
        run_gen = self.max_agent_probes > 0 and (
            state.global_step == 0
            or (self.probe_every > 0 and state.global_step % self.probe_every == 0)
            or (state.max_steps > 0 and state.global_step >= state.max_steps)
        )
        if run_gen and os.path.exists(self.probes_path):
            run_probe_eval(
                model,
                self.processor,
                self.probes_path,
                step=state.global_step,
                max_agent_probes=self.max_agent_probes,
                scoreboard_md=self.scoreboard_md,
                out_json=os.path.join(self.out_dir, f"eval_step_{state.global_step:04d}.json"),
            )
            torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Inkling-2-Mini LoRA on curated multi-turn SWE trajectories")
    ap.add_argument("--model", default="unsloth/Inkling-2-Mini")
    ap.add_argument("--train-parquet", default="data/windowed/pilot_train_32k.parquet")
    ap.add_argument("--val-parquet", default="data/windowed/pilot_val_32k.parquet")
    ap.add_argument("--probes", default="data/windowed/eval_probes.jsonl")
    ap.add_argument("--out-dir", default="outputs/inkling-2-mini-lora")
    ap.add_argument("--cache-dir", default="tok_cache", help="Fast local SSD directory for tokenized Arrow cache")
    ap.add_argument("--mode", choices=("pilot", "full"), default="full")
    ap.add_argument("--max-seq-length", type=int, default=24576)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--num-epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=80, help="Used only when --mode pilot")
    ap.add_argument("--eval-steps", type=int, default=40)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--save-total-limit", type=int, default=2)
    ap.add_argument("--probe-every", type=int, default=120)
    ap.add_argument("--eval-probes-count", type=int, default=4)
    ap.add_argument("--val-examples", type=int, default=40)
    ap.add_argument("--skip-first-examples", type=int, default=0, help="Skip first N train examples")
    ap.add_argument("--init-from-adapter", default=None, help="Initialize LoRA weights from a saved checkpoint with fresh LR schedule")
    ap.add_argument("--resume-from-checkpoint", default=None, help="Exact HuggingFace resume (weights + optimizer + scheduler)")
    ap.add_argument("--auto-resume", action="store_true", help="Auto-resume from newest checkpoint-* in --out-dir if present")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--skip-step0-eval", action="store_true")
    args = ap.parse_args()

    resume_ckpt = args.resume_from_checkpoint
    if args.auto_resume and not resume_ckpt:
        resume_ckpt = find_latest_checkpoint(args.out_dir)
        if resume_ckpt:
            print(f"[resume] Auto-detected latest checkpoint in out-dir: {resume_ckpt}", flush=True)

    print(f"[init] Loading {args.model} (max_seq={args.max_seq_length}, 4bit={args.load_in_4bit})...", flush=True)
    model, processor = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=args.load_in_4bit,
    )
    tok = getattr(processor, "tokenizer", processor)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    if args.preflight_only:
        print("\n=== PREFLIGHT: Native Inkling-2-Mini chat template + assistant-only mask ===", flush=True)
        val_ds = load_tokenized_split(args.val_parquet, processor, args.max_seq_length, max_examples=10)
        ex = val_ds[0]
        unmasked_ids = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
        print("First 450 chars of FIRST UNMASKED (assistant) tokens:")
        print(tok.decode(unmasked_ids[:160], skip_special_tokens=False)[:450])
        print("\n[OK] Preflight passed!")
        return

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=args.lora_r * 2,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    if args.init_from_adapter and not resume_ckpt:
        load_adapter_weights_into_peft(model, args.init_from_adapter)

    train_tag = os.path.splitext(os.path.basename(args.train_parquet))[0]
    val_tag = os.path.splitext(os.path.basename(args.val_parquet))[0]
    train_ds = load_tokenized_split(
        args.train_parquet,
        processor,
        args.max_seq_length,
        cache_dir=os.path.join(args.cache_dir, f"{train_tag}_{args.max_seq_length}"),
    )
    if args.skip_first_examples > 0 and args.skip_first_examples < len(train_ds):
        train_ds = train_ds.select(range(args.skip_first_examples, len(train_ds)))
        print(f"[data] Skipped first {args.skip_first_examples} examples -> {len(train_ds)} remaining train examples", flush=True)

    val_ds = load_tokenized_split(
        args.val_parquet,
        processor,
        args.max_seq_length,
        max_examples=args.val_examples,
        cache_dir=os.path.join(args.cache_dir, f"{val_tag}_{args.max_seq_length}_{args.val_examples}"),
    )

    est_total_steps = args.max_steps if args.mode == "pilot" else max(1, int((len(train_ds) * args.num_epochs) / args.grad_accum))
    warmup_steps = max(4, min(20, int(0.06 * est_total_steps)))

    train_args = TrainingArguments(
        output_dir=args.out_dir,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim="adamw_8bit",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        max_steps=args.max_steps if args.mode == "pilot" else -1,
        num_train_epochs=args.num_epochs if args.mode == "full" else 1,
        report_to="tensorboard",
        seed=42,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=SingleExampleCollator(tok.pad_token_id, args.max_seq_length),
        callbacks=[
            LiveScoreboardCallback(
                processor=processor,
                probes_path=args.probes,
                out_dir=args.out_dir,
                max_agent_probes=args.eval_probes_count,
                probe_every=args.probe_every,
            )
        ],
    )

    if not resume_ckpt and not args.skip_step0_eval:
        print("\n=== Computing Initial Assistant-Only Val Loss & Probe Baseline ===", flush=True)
        trainer.evaluate()
        torch.cuda.empty_cache()

    trainer.train(resume_from_checkpoint=resume_ckpt)
    final_dir = os.path.join(args.out_dir, "final_lora")
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    print(f"\n[DONE] Saved final LoRA adapter to {final_dir} | Scoreboard: {args.out_dir}/live_scoreboard.md", flush=True)


if __name__ == "__main__":
    main()

# inkling-swe-posttrain

Clean, reproducible post-training toolkit for adapting Thinking Machines' **`Inkling-2-Mini`** (`inkling2_loop`, 26.4B total / 3.4B active Looped MoE, 128 experts) into a reliable multi-turn software-engineering agent — built with strict assistant-only loss masking, canonical tool normalization, turn-boundary context windowing, and forgetting-canary evaluation.

> **Scope note:** This repository contains **pure training, data-engineering, and evaluation code** (Apache-2.0). No private training traces or model weights are included.

---

## Key Engineering Highlights

1. **Canonical 24-Tool SWE Schema (`tools_canonical.py`)**
   - Unifies tool names and argument schemas across heterogeneous coding-agent harnesses (`shell`, `read_file`, `edit_file`, `multi_edit_file`, `apply_patch`, `write_file`, `grep_search`, `find_files`, `list_dir`, `get_diagnostics`, subagent orchestration, etc.) while preserving custom/MCP tools intact.
2. **Turn-Boundary Long-Context Windowing & Secret Hygiene (`prepare_sft_windows.py`)**
   - Groups assistant turns atomically with all paired `tool` responses so long trajectories (32K+) split strictly on user-turn boundaries — **zero orphaned tool calls** and **strict role alternation**.
   - Handles mega-turns via tail-resolution windows preserving the initial prompt + final debugging/fix arc.
   - Built-in regex secret scanner & optional redaction before cloud GPU upload.
3. **Native `Inkling-2-Mini` Template & Assistant-Only Loss Masking (`train_inkling_lora.py`)**
   - Uses `Inkling-2-Mini`'s native `{% generation %}` Jinja markers (`return_assistant_tokens_mask=True`) in a single pass so loss is computed strictly on assistant thinking, prose, and tool-call tokens (all system/user/tool observations masked to `-100`).
   - Automatically parses stringified OpenAI tool arguments into Python dicts as required by Inkling's Jinja template (`canonicalize_messages_for_inkling`).
   - Supports `--init-from-adapter` (fresh cosine schedule from prior LoRA), `--auto-resume` (disconnect-safe cloud training), and `--skip-first-examples`.
4. **Unseen-Repo Probes + Base-Intelligence Forgetting Canaries (`eval_probes.py`)**
   - Parses `Inkling-2-Mini`'s native special tokens (`<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>`) directly.
   - Evaluates held-out unseen-repository next-tool accuracy and JSON schema validity alongside 5 language/systems forgetting canaries (Python mutable default bug, Rust borrow checker, PostgreSQL `NULL` three-valued logic, Git merge vs. rebase, React `useEffect` race condition) via `LiveScoreboardCallback`.

---

## Verified Experimental Results (`Inkling-2-Mini` QLoRA)

Trained with 4-bit QLoRA (`r=16`, `lora_alpha=32`, 405.1M trainable parameters = 1.51% across attention + all 128 MoE experts, `adamw_8bit`, cosine LR schedule) on project-disjoint multi-turn coding trajectories (0% repository overlap between train and validation splits):

### Phase 1 — Pilot Run (1× RTX PRO 6000 96GB, `max_seq=24576`, `lr=1e-4`)
| Step | Held-Out Unseen-Repo `val_loss` (Assistant-Only) | Δ vs. Base | Forgetting Canaries Clean |
|---:|---:|---:|---:|
| 0 (Base) | `0.4311` | — | `100.0%` |
| 20 | `0.3543` | `-17.8%` | `100.0%` |
| 40 | `0.3433` | **`-20.4%`** | **`100.0%`** |

### Phase 2 — Full Epoch-1 Continuation (1× A100 80GB, `max_seq=16384`, `lr=6e-5`, initialized from Step 40)
| Step | Held-Out Unseen-Repo `val_loss` (`16K`) | Tool JSON Valid % *(4-probe live slice)* | Next-Tool Top-1 % *(4-probe live slice)* | Forgetting Canaries Clean |
|---:|---:|---:|---:|---:|
| 40 | `0.3498` | `50.0%` | `50.0%` | `100.0%` |
| 80 | `0.3445` | — | — | `100.0%` |
| 120 | `0.3401` | `75.0%` | `75.0%` | `100.0%` |
| 160 | `0.3377` | — | — | `100.0%` |
| 200 | `0.3366` | — | — | `100.0%` |
| 240 | `0.3354` | `50.0%` | `50.0%` | `100.0%` |
| **280 (min)** | **`0.3345`** | — | — | **`100.0%`** |
| 320 | `0.3349` | — | — | `100.0%` |
| **326 (final)** | **`0.3350`** | — | — | **`100.0%`** |

Key takeaways:
- Textbook monotonic unseen-repo convergence across full Epoch 1: assistant-only `val_loss` dropped **`0.4311 → 0.3345` min / `0.3350` final (~`-22.3%` vs. base)**, stabilizing cleanly around Step 280–326 with **zero overfitting** and **zero catastrophic forgetting** (`100.0%` clean on base-intelligence canaries at every checkpoint).
- Live 4-probe generative slices peak at **`75.0%`** exact next-tool top-1 match (note: the lightweight in-loop 4-probe check carries 25%-per-probe quantization and a `320`-token generation cap that truncates long `write_file` JSON arguments; full 30-probe standalone eval uses a higher token budget).

---

## Repository Layout

```text
├── pyproject.toml
├── LICENSE
├── src/inkling_swe_posttrain/
│   ├── tools_canonical.py        # 24 canonical SWE tool schemas & normalizer
│   ├── prepare_sft_windows.py    # Turn-boundary windowing, secret hygiene & canaries
│   ├── eval_probes.py            # Inkling-2-Mini native output parser & probe runner
│   └── train_inkling_lora.py     # Native {% generation %} assistant-masked LoRA trainer
└── tests/
    └── test_pipeline.py          # Pure-CPU unit test suite
```

---

## Quickstart

### 1. Install & Run CPU Tests (No GPU Required)
```bash
pip install -e ".[dev]"
pytest -v
```

### 2. Prepare Windowed SFT Splits + Probes
```bash
python -m inkling_swe_posttrain.prepare_sft_windows \
  --curated-dir data/curated \
  --out-dir data/windowed \
  --max-tokens 28000 \
  --redact-secrets
```

### 3. Preflight Mask Check & Train on GPU
```bash
# Verify exact assistant-only token masking before launching GPU training
python -m inkling_swe_posttrain.train_inkling_lora \
  --model unsloth/Inkling-2-Mini \
  --val-parquet data/windowed/pilot_val_32k.parquet \
  --preflight-only

# Launch LoRA training with live held-out scoreboard & forgetting canaries
python -m inkling_swe_posttrain.train_inkling_lora \
  --model unsloth/Inkling-2-Mini \
  --train-parquet data/windowed/pilot_train_32k.parquet \
  --val-parquet data/windowed/pilot_val_32k.parquet \
  --probes data/windowed/eval_probes.jsonl \
  --out-dir outputs/inkling-2-mini-lora \
  --max-seq-length 16384 \
  --load-in-4bit \
  --auto-resume
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).

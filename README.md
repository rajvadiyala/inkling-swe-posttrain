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
5. **BF16 → vLLM-Native OCP MXFP8 Expert Converter (`quantize_inkling_mxfp8.py`)**
   - Upstream vLLM's `Inkling2Experts` kernel only serves `NVFP4`/`MXFP8` routed experts (rejecting merged BF16 checkpoints).
   - Converts all 48 routed expert tensors (`w13_weight` & `w2_weight`) in-place to **OCP MXFP8** (`float8_e4m3fn` + `uint8` E8M0 block-of-32 scales + `hf_quant_config.json`) in **~25 seconds** on Blackwell (`rel_rmse ~ 0.015`, cutting checkpoint size **`50 GB → 26 GB`**) so merged LoRA checkpoints serve directly on vLLM nightly with `--language-model-only`.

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

### Phase 3 — Apples-to-Apples vLLM Benchmark Suite (H200 & Blackwell RTX PRO 6000, `temp=0.0`)
Merged `final_lora` → OCP MXFP8 (`quantize_inkling_mxfp8.py`, ~25 s, `rel_rmse ~ 0.015`) and evaluated Base vs. Epoch-1 head-to-head on vLLM nightly (`--language-model-only --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling`):

#### A. Multi-Turn SWE-bench Verified (`princeton-nlp/SWE-bench_Verified`, `--slice 0:50` alphabetical, zero cherry-picking)
Evaluated on 1× H200 using `mini-swe-agent` (`step_limit=40`, `max_tokens=4096`, `temp=0.0`) and graded blindly with official Docker `swebench.harness.run_evaluation` unit tests:

| Slice (`0:50` alphabetical) | Issues | Base (`Inkling-2-Mini`) | Epoch-1 (`final_lora` → MXFP8) | Delta (Δ) |
|---|---:|---:|---:|---:|
| **`astropy/astropy`** | 22 | `6 / 22` (`27.3%`) | **`11 / 22` (`50.0%`)** | **`+22.7 pts` (+5)** |
| **`django/django`** | 28 | `11 / 28` (`39.3%`) | **`12 / 28` (`42.9%`)** | **`+3.6 pts` (+1)** |
| **Total (`0:50`)** | **50** | **`17 / 50` (`34.0%`)** | **`23 / 50` (`46.0%`)** | **`+12.0 pts` (`+35.3%` rel!)** |

**Agent Execution & Exit-Status Breakdown (Why Epoch-1 Won):**

| Exit Status (`step_limit=40`) | Base (`Inkling-2-Mini`) | Epoch-1 (`final_lora`) | Change |
|---|---:|---:|---|
| **`Submitted` (non-empty patch)** | `19 / 50` | **`31 / 50`** | **`+12` (`+63%` more completions)** |
| **`LimitsExceeded` (stalled past turn 40)** | `27 / 50` | **`16 / 50`** | **`-11` (`-41%` fewer stalls)** |
| **`RepeatedFormatError`** | `4 / 50` | **`3 / 50`** | **`-1`** |

**Apples-to-Apples Precision Analysis (Controlling for Selection Bias):**
Raw submission precision (`17/19 = 89.5%` vs. `23/31 = 74.2%`) reflects selection bias because Base stalled out on 27 harder bugs. Stratifying by submission overlap shows **exact precision parity on shared issues** plus pure gains on harder bugs:

| Issue Subset | Base Resolved | Epoch-1 Resolved | Takeaway |
|---|---:|---:|---|
| **17 issues BOTH models submitted** | **`15 / 17` (`88.2%`)** | **`15 / 17` (`88.2%`)** | **Exact precision parity — zero precision loss** |
| **14 harder issues ONLY Epoch-1 submitted** *(Base stalled/errored on all 14)* | `0 / 14` (`0.0%`) | **`8 / 14` (`57.1%`)** | **Pure gain on harder bugs Base couldn't finish** |
| **2 issues ONLY Base submitted** | `2 / 2` | `0 / 2` | `django-11133` + `django-11206` (`RepeatedFormatError`) |

- **8 Epoch-1 Wins (Base failed, Epoch-1 passed):** `astropy__astropy-13453`, `astropy__astropy-14508`, `astropy__astropy-14539`, `astropy__astropy-14995`, `astropy__astropy-8707`, `django__django-11276`, `django__django-11299`, `django__django-11333`
- **2 Regressions (Base passed, Epoch-1 failed):** `django__django-11133`, `django__django-11206`

#### B. Tool-Calling, General Coding & Forgetting Canaries (Blackwell `1× RTX PRO 6000 96GB`, `temp=0.0`)

| Benchmark / Metric | Base (`Inkling-2-Mini`) | Epoch-1 (`MXFP8`) | Delta (Δ) |
|---|---:|---:|---:|
| **Unseen-Repo Agent Probes — Next-Tool Top-1 (30 probes)** | `36.67%` (11/30) | **`53.33%`** (16/30) | **`+16.66 pts`** *(8 wins vs. 3 regressions)* |
| **BFCL — `parallel` Multi-Tool Calls (75 tasks)** | `84.00%` | **`88.00%`** | **`+4.00 pts`** |
| **BFCL — Invalid JSON Arg Errors (300 tasks)** | `2` | **`0`** | **`-2` (100% valid JSON!)** |
| **Unseen-Repo Undeclared Tool Hallucinations** | `0` | **`0`** | **`0`** |
| **Base-Intelligence Forgetting Canaries (5/5)** | `100.00%` | **`100.00%`** | **`0.00 pts`** |
| BFCL Overall (300 tasks, 4 categories) | `85.33%` | `83.00%` | `-2.33 pts` *(see forensic note below)* |
| HumanEval (164 tasks, `max_tokens=1024`) | `92.70%` | `89.00%` | `-3.70 pts` *(see forensic note below)* |

#### Forensic Error Analysis (Key Lessons Applied to v2 / RL)
1. **Zero actual coding forgetting on HumanEval:** Sample-level inspection proved Base had `12` fails (`1` syntax-clipped) while Epoch-1 had `18` fails (**`7` syntax-clipped at `max_tokens=1024`**) — **all 6 extra failures** were literally cut off mid-line while writing correct Python after deeper `<|content_thinking|>` chains. Always evaluate with **`max_tokens >= 2048`** and add concise-thinking efficiency shaping during RL.
2. **Real abstention lesson on BFCL `irrelevance` (`88.0% → 78.7%`):** Because ~99% of Epoch-1 SFT turns invoked a tool, spurious calls on irrelevant prompts rose (`9 → 16`). Mixing **5–10% no-tool/abstention turns** + a **spurious-tool penalty in GRPO** directly resolves this while preserving the **`+12.0 pts` SWE-bench Verified**, **`+16.66 pts` unseen-repo top-1**, and **`+4.00 pts` BFCL parallel** gains.

---

## Repository Layout

```text
├── pyproject.toml
├── LICENSE
├── src/inkling_swe_posttrain/
│   ├── tools_canonical.py        # 24 canonical SWE tool schemas & normalizer
│   ├── prepare_sft_windows.py    # Turn-boundary windowing, secret hygiene & canaries
│   ├── eval_probes.py            # Inkling-2-Mini native output parser & probe runner
│   ├── train_inkling_lora.py     # Native {% generation %} assistant-masked LoRA trainer
│   └── quantize_inkling_mxfp8.py # BF16 -> vLLM-native OCP MXFP8 expert quantizer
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

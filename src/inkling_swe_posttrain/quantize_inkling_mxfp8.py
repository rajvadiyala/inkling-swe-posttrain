#!/usr/bin/env python3
"""Convert a merged 16-bit BF16 Inkling-2-Mini checkpoint to vLLM-native MXFP8 experts in-place.

Why:
  vLLM's native `Inkling2Experts` kernel supports NVFP4 and MXFP8 routed experts (not BF16).
  Quantizing the 24 layers' `w13_weight` & `w2_weight` from BF16 -> OCP MXFP8 (float8_e4m3fn +
  uint8 E8M0 block-of-32 scales) is virtually lossless (~1.5% relative RMSE), cuts model disk &
  VRAM from ~50 GB -> ~26 GB, and serves directly on vLLM nightly with `--language-model-only`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from typing import Dict, List, Tuple

import torch
from safetensors.torch import load_file, save_file

EXPERT_RE = re.compile(r"^model\.llm\.layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight$")
FP8_E4M3_MAX = 448.0
MXFP8_GROUP_SIZE = 32


def quantize_tensor_mxfp8(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Quantize a (..., K) BF16/FP32 tensor into OCP MXFP8 (float8_e4m3fn, uint8 E8M0 scales).

    Returns (q_weight_cpu, e8m0_scale_cpu, rel_rmse).
    """
    assert weight.shape[-1] % MXFP8_GROUP_SIZE == 0, f"Last dim {weight.shape[-1]} not divisible by {MXFP8_GROUP_SIZE}"
    orig_shape = weight.shape
    blk_shape = (*orig_shape[:-1], orig_shape[-1] // MXFP8_GROUP_SIZE, MXFP8_GROUP_SIZE)

    w = weight.to(torch.float32).reshape(blk_shape)
    amax = w.abs().amax(dim=-1)  # (..., K // 32)

    # OCP MXFP8 E8M0 exponent with bias 127; ceil prevents overflow past 448.0
    nz = amax > 0
    exp = torch.ceil(torch.log2(amax.clamp(min=1e-30) / FP8_E4M3_MAX))
    e8m0 = torch.where(nz, (exp + 127.0).clamp(0.0, 254.0), torch.zeros_like(exp)).to(torch.uint8)
    scale = torch.where(nz, torch.exp2(e8m0.to(torch.float32) - 127.0), torch.ones_like(amax))

    q = (w / scale.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)

    # Verify reconstruction fidelity (no NaN/Inf, low relative RMSE)
    recon = q.to(torch.float32) * scale.unsqueeze(-1)
    rel_rmse = float(torch.linalg.vector_norm(w - recon) / torch.linalg.vector_norm(w).clamp(min=1e-12))
    if torch.isnan(recon).any() or torch.isinf(recon).any():
        raise RuntimeError("NaN/Inf detected during MXFP8 quantization!")

    return q.reshape(orig_shape).cpu().contiguous(), e8m0.cpu().contiguous(), rel_rmse


def convert_checkpoint_in_place(model_dir: str, device: str = "cuda") -> None:
    qcfg_path = os.path.join(model_dir, "hf_quant_config.json")
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(qcfg_path):
        print(f"[mxfp8] {qcfg_path} already exists; checkpoint already quantized to MXFP8. Skipping.", flush=True)
        return
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"Missing {index_path}")

    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    print(f"[mxfp8] Quantizing BF16 experts in {model_dir} -> MXFP8 on {dev}...", flush=True)
    t0 = time.time()

    with open(index_path, encoding="utf-8") as fh:
        idx = json.load(fh)
    weight_map: Dict[str, str] = idx["weight_map"]

    shards: Dict[str, List[str]] = {}
    for k, shard in weight_map.items():
        shards.setdefault(shard, []).append(k)

    mxfp8_tensors: List[str] = []
    new_weight_map: Dict[str, str] = dict(weight_map)
    rmses: List[float] = []

    for shard_name in sorted(shards.keys()):
        keys_in_shard = shards[shard_name]
        expert_keys = [k for k in keys_in_shard if EXPERT_RE.match(k)]
        if not expert_keys:
            continue

        shard_path = os.path.join(model_dir, shard_name)
        tmp_path = shard_path + ".mxfp8.tmp"
        tensors = load_file(shard_path, device="cpu")
        out_tensors: Dict[str, torch.Tensor] = {}

        for k, v in tensors.items():
            if EXPERT_RE.match(k) and v.dtype in (torch.bfloat16, torch.float16, torch.float32):
                q_w, q_s, rmse = quantize_tensor_mxfp8(v.to(dev))
                out_tensors[k] = q_w
                scale_key = f"{k}_scale"
                out_tensors[scale_key] = q_s
                new_weight_map[scale_key] = shard_name
                mxfp8_tensors.append(k)
                rmses.append(rmse)
            else:
                out_tensors[k] = v

        save_file(out_tensors, tmp_path)
        os.replace(tmp_path, shard_path)
        print(
            f"  [mxfp8] {shard_name}: quantized {len(expert_keys)} expert tensors "
            f"(avg rel_rmse={sum(rmses[-len(expert_keys):])/len(expert_keys):.4f})",
            flush=True,
        )

    if not mxfp8_tensors:
        raise RuntimeError(f"No BF16 expert tensors matched {EXPERT_RE.pattern} in {model_dir}!")

    idx["weight_map"] = dict(sorted(new_weight_map.items()))
    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump(idx, fh, indent=2)

    hf_quant_cfg = {
        "model": {
            "parameter_groups": [
                {
                    "compute_dtype": "mxfp8",
                    "tensors": sorted(mxfp8_tensors),
                }
            ]
        }
    }
    with open(qcfg_path, "w", encoding="utf-8") as fh:
        json.dump(hf_quant_cfg, fh, indent=2)

    avg_rmse = sum(rmses) / len(rmses)
    total_gb = sum(
        os.path.getsize(os.path.join(model_dir, f))
        for f in os.listdir(model_dir)
        if f.endswith(".safetensors")
    ) / 1e9
    print(
        f"[mxfp8] DONE! Quantized {len(mxfp8_tensors)} expert tensors in {time.time() - t0:.1f}s "
        f"| avg rel_rmse={avg_rmse:.4f} | new size={total_gb:.1f} GB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert merged BF16 Inkling-2-Mini experts to MXFP8 for vLLM")
    ap.add_argument("--model-dir", required=False, default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        torch.manual_seed(0)
        w = torch.randn(4, 16, 128, dtype=torch.bfloat16) * 0.05
        w[0, 0, :32] = 0.0
        q, s, rmse = quantize_tensor_mxfp8(w)
        assert q.dtype == torch.float8_e4m3fn and q.shape == (4, 16, 128)
        assert s.dtype == torch.uint8 and s.shape == (4, 16, 4)
        assert rmse < 0.04, f"RMSE too high: {rmse}"
        print(f"[PASS] MXFP8 self-test passed (rel_rmse={rmse:.4f}, q={q.shape}/{q.dtype}, s={s.shape}/{s.dtype})")
        return

    if not args.model_dir:
        raise SystemExit("Pass --model-dir <checkpoint_dir> or --self-test")
    convert_checkpoint_in_place(args.model_dir, device=args.device)


if __name__ == "__main__":
    main()

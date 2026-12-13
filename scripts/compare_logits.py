#!/usr/bin/env python3
"""Compare engine logits against Hugging Face (prefill + KV-cache decode)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def metrics(name: str, actual: np.ndarray, ref: np.ndarray) -> None:
    assert actual.shape == ref.shape, (name, actual.shape, ref.shape)
    assert np.isfinite(actual).all(), name
    assert np.isfinite(ref).all(), name

    diff = actual - ref
    print(f"\n=== {name} {actual.shape} ===")
    print(f"Max abs error: {np.abs(diff).max():.6e}")
    print(f"MAE:           {np.abs(diff).mean():.6e}")
    print(f"RMSE:          {np.sqrt(np.mean(diff**2)):.6e}")

    a = actual.reshape(-1, actual.shape[-1])
    r = ref.reshape(-1, ref.shape[-1])
    cos = np.sum(a * r, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(r, axis=-1))
    print(f"Cosine (min/mean/max): {cos.min():.8f} / {cos.mean():.8f} / {cos.max():.8f}")

    a_arg = a.argmax(axis=-1)
    r_arg = r.argmax(axis=-1)
    print(f"Argmax match rate: {(a_arg == r_arg).mean():.4f}")
    print(f"Actual argmax:   {a_arg.tolist()}")
    print(f"Reference argmax:{r_arg.tolist()}")

    top_ok = 0
    for i in range(a.shape[0]):
        a10 = set(np.argsort(-a[i])[:10].tolist())
        r10 = set(np.argsort(-r[i])[:10].tolist())
        top_ok += len(a10 & r10)
    print(f"Top-10 overlap / (10*S): {top_ok / (10 * a.shape[0]):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Mistral-7B-v0.3")
    parser.add_argument("--prefill", type=Path, required=True)
    parser.add_argument("--decode", type=Path, required=True)
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False

    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=dtype,
            attn_implementation="eager",
        )
        .cuda()
        .eval()
    )

    with torch.inference_mode():
        prefill = model(
            input_ids=torch.tensor([[1, 100, 200, 300]], device="cuda"),
            position_ids=torch.tensor([[0, 1, 2, 3]], device="cuda"),
            use_cache=True,
        )
        decode = model(
            input_ids=torch.tensor([[400]], device="cuda"),
            position_ids=torch.tensor([[4]], device="cuda"),
            past_key_values=prefill.past_key_values,
            use_cache=True,
        )

        ref_prefill = prefill.logits.float().cpu().numpy().astype(np.float64)
        ref_decode = decode.logits.float().cpu().numpy().astype(np.float64)

    ours_prefill = (
        np.fromfile(args.prefill, dtype=np.float32).reshape(ref_prefill.shape).astype(np.float64)
    )
    ours_decode = (
        np.fromfile(args.decode, dtype=np.float32).reshape(ref_decode.shape).astype(np.float64)
    )

    metrics("prefill", ours_prefill, ref_prefill)
    metrics("decode", ours_decode, ref_decode)


if __name__ == "__main__":
    main()

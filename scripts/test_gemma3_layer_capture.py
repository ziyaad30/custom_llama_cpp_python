#!/usr/bin/env python3
"""Test 052: verify Gemma3 embedding + all 48 decoder block outputs."""

from __future__ import annotations

import argparse
import ctypes
import sys
import time

import numpy as np
from llama_cpp import Llama
from llama_cpp import llama_cpp as binding


TEST_NUMBER = "052"
EXPECTED_LAYERS = 49
EXPECTED_HIDDEN = 3840


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to Gemma3 12B GGUF")
    parser.add_argument("--gpu-layers", type=int, default=15)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument(
        "--prompt",
        default="A small red fox walks through a snowy forest.",
    )
    args = parser.parse_args()

    print(f"[LTX-2 TEST {TEST_NUMBER}] Gemma3 49-state capture")
    print(f"MODEL: {args.model}")
    print(f"GPU LAYERS: {args.gpu_layers} | CONTEXT: {args.context} | BATCH: {args.batch}")

    start = time.perf_counter()
    llm = Llama(
        model_path=args.model,
        n_gpu_layers=args.gpu_layers,
        n_ctx=args.context,
        n_batch=args.batch,
        logits_all=True,
        use_mmap=True,
        verbose=False,
    )
    load_seconds = time.perf_counter() - start

    tokens = llm.tokenize(args.prompt.encode("utf-8"), add_bos=True)
    start = time.perf_counter()
    llm.eval(tokens)
    prefill_seconds = time.perf_counter() - start

    if not hasattr(binding, "llama_get_gemma3_layer_outputs"):
        print("CAPTURE API: MISSING")
        print("RESULT: FAIL — this Python package does not expose the Gemma3 capture API.")
        return 1

    n_layers = ctypes.c_int32()
    n_tokens = ctypes.c_int32()
    n_embd = ctypes.c_int32()
    ptr = binding.llama_get_gemma3_layer_outputs(
        llm._ctx.ctx,
        ctypes.byref(n_layers),
        ctypes.byref(n_tokens),
        ctypes.byref(n_embd),
    )

    if not ptr:
        print("CAPTURE: NULL")
        print("RESULT: FAIL")
        return 1

    total = n_layers.value * n_tokens.value * n_embd.value
    flat = np.ctypeslib.as_array(ptr, shape=(total,))
    # Native memory is token-major [tokens, layers, hidden].
    states = flat.reshape(n_tokens.value, n_layers.value, n_embd.value)

    finite = bool(np.isfinite(states).all())
    token_match = n_tokens.value == len(tokens)
    layer_match = n_layers.value == EXPECTED_LAYERS
    hidden_match = n_embd.value == EXPECTED_HIDDEN

    layer_rms = np.sqrt(np.mean(np.square(states.astype(np.float64)), axis=(0, 2)))
    adjacent_rms = np.sqrt(
        np.mean(np.square((states[:, 1:, :] - states[:, :-1, :]).astype(np.float64)), axis=(0, 2))
    )
    distinct_adjacent = int(np.count_nonzero(adjacent_rms > 1e-7))

    print(f"LOAD: {load_seconds:.3f} sec | PREFILL: {prefill_seconds:.3f} sec")
    print(f"PROMPT TOKENS: {len(tokens)}")
    print(f"CAPTURE SHAPE [tokens, layers, hidden]: ({n_tokens.value}, {n_layers.value}, {n_embd.value})")
    print(f"EXPECTED: ({len(tokens)}, {EXPECTED_LAYERS}, {EXPECTED_HIDDEN})")
    print(f"FINITE: {finite} | TOKEN COUNT MATCH: {token_match}")
    print(f"LAYER COUNT MATCH: {layer_match} | HIDDEN SIZE MATCH: {hidden_match}")
    print(f"ADJACENT LAYERS DIFFER: {distinct_adjacent}/48")
    print(f"LAYER RMS RANGE: {layer_rms.min():.6g} .. {layer_rms.max():.6g}")

    passed = (
        finite
        and token_match
        and layer_match
        and hidden_match
        and distinct_adjacent >= 47
    )
    print(f"RESULT: {'PASS' if passed else 'FAIL'}")
    print("NOTE: capture buffer remains owned by llama_context; do not retain it after another eval.")
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[TEST ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)

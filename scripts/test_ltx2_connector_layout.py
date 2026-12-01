#!/usr/bin/env python3
"""Test 054: validate the distilled LTX-2 V1 video/audio connector tensor layout.

Reads only the safetensors header; it does not load the multi-GB connector weights.
This establishes exact checkpoint names, shapes and dtypes before implementing the
connector forward pass.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

TEST_NUMBER = "054"
PREFIXES = {
    "video": "model.diffusion_model.video_embeddings_connector.",
    "audio": "model.diffusion_model.audio_embeddings_connector.",
}
HIDDEN = 3840
INNER = 3840
FFN = 15360
REGISTERS = 128


def expected_tensors() -> dict[str, tuple[int, ...]]:
    expected: dict[str, tuple[int, ...]] = {}
    for modality, prefix in PREFIXES.items():
        expected[prefix + "learnable_registers"] = (REGISTERS, INNER)
        for block in range(2):
            base = prefix + f"transformer_1d_blocks.{block}."
            attn = base + "attn1."
            for proj in ("to_q", "to_k", "to_v", "to_out.0"):
                expected[attn + proj + ".weight"] = (INNER, HIDDEN)
                expected[attn + proj + ".bias"] = (INNER,)
            for norm in ("q_norm", "k_norm"):
                expected[attn + norm + ".weight"] = (INNER,)
            ff = base + "ff."
            expected[ff + "net.0.proj.weight"] = (FFN, HIDDEN)
            expected[ff + "net.0.proj.bias"] = (FFN,)
            expected[ff + "net.2.weight"] = (HIDDEN, FFN)
            expected[ff + "net.2.bias"] = (HIDDEN,)
    return expected


def read_header(path: Path) -> dict:
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise RuntimeError("File is too small to be a safetensors file")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len <= 0 or header_len > 100_000_000:
            raise RuntimeError(f"Invalid safetensors header length: {header_len}")
        raw = f.read(header_len)
        if len(raw) != header_len:
            raise RuntimeError("Truncated safetensors header")
    return json.loads(raw)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--connector", required=True)
    parser.add_argument("--log", default="test_054_connector_layout.log")
    args = parser.parse_args()

    started = time.perf_counter()
    path = Path(args.connector)
    if not path.is_file():
        raise FileNotFoundError(path)
    header = read_header(path)
    tensor_entries = {k: v for k, v in header.items() if k != "__metadata__"}
    expected = expected_tensors()

    errors: list[str] = []
    missing = sorted(set(expected) - set(tensor_entries))
    unexpected = sorted(
        k for k in tensor_entries
        if k.startswith(tuple(PREFIXES.values())) and k not in expected
    )
    if missing:
        errors.append("Missing expected connector tensors: " + ", ".join(missing))
    if unexpected:
        errors.append("Unexpected connector tensors: " + ", ".join(unexpected))

    dtype_counts: dict[str, int] = {}
    modality_counts = {"video": 0, "audio": 0}
    for key, shape in expected.items():
        entry = tensor_entries.get(key)
        if entry is None:
            continue
        actual_shape = tuple(entry.get("shape", ()))
        dtype = entry.get("dtype", "UNKNOWN")
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
        modality = "video" if key.startswith(PREFIXES["video"]) else "audio"
        modality_counts[modality] += 1
        if actual_shape != shape:
            errors.append(f"{key}: expected {shape}, found {actual_shape}")
        if dtype != "BF16":
            errors.append(f"{key}: expected BF16, found {dtype}")

    aggregate_key = "text_embedding_projection.aggregate_embed.weight"
    aggregate = tensor_entries.get(aggregate_key)
    if aggregate is None:
        errors.append(f"Missing {aggregate_key}")
    else:
        aggregate_shape = tuple(aggregate.get("shape", ()))
        if aggregate_shape != (HIDDEN, HIDDEN * 49):
            errors.append(f"Aggregate shape expected {(HIDDEN, HIDDEN * 49)}, found {aggregate_shape}")
        if aggregate.get("dtype") != "BF16":
            errors.append(f"Aggregate dtype expected BF16, found {aggregate.get('dtype')}")

    lines = [
        f"[LTX-2 TEST {TEST_NUMBER}] Distilled connector tensor-layout validation",
        f"CONNECTOR: {path}",
        f"FILE SIZE: {path.stat().st_size:,} bytes",
        f"HEADER TENSORS: {len(tensor_entries)}",
        f"EXPECTED CONNECTOR TENSORS: {len(expected)} (29 video + 29 audio)",
        f"VIDEO TENSORS: {modality_counts['video']}",
        f"AUDIO TENSORS: {modality_counts['audio']}",
        f"DTYPE COUNTS: {dtype_counts}",
        f"VIDEO: 30 heads x 128 = {INNER} inner | 2 blocks | {REGISTERS} registers",
        f"AUDIO: 30 heads x 128 = {INNER} inner | 2 blocks | {REGISTERS} registers",
        f"FFN: {HIDDEN} -> {FFN} -> {HIDDEN}",
        f"AGGREGATE: {tuple(aggregate.get('shape', ())) if aggregate else 'MISSING'}",
        "WEIGHT READ: header only; no multi-GB tensor allocation",
    ]
    lines.extend("ERROR: " + e for e in errors)
    passed = not errors and modality_counts == {"video": 29, "audio": 29}
    lines.append(f"RESULT: {'PASS' if passed else 'FAIL'}")
    lines.append(f"TOTAL TIME: {time.perf_counter() - started:.3f} sec")

    log_path = Path(args.log)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[LTX-2 TEST {TEST_NUMBER}] {'PASS' if passed else 'FAIL'}")
    print(f"CONNECTORS: video={modality_counts['video']} audio={modality_counts['audio']} tensors")
    print(f"DTYPES: {dtype_counts} | 2 blocks each | 3840 hidden | FFN 15360")
    print(f"LOG: {log_path.resolve()}")
    if errors:
        print(f"FIRST ERROR: {errors[0]}", file=sys.stderr)
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[LTX-2 TEST {TEST_NUMBER}] FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)

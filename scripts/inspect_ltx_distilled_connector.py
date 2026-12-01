#!/usr/bin/env python3
"""LTX-2 Test 053: inspect the distilled embeddings-connector safetensors header.

This is a metadata-only inventory. It does not load tensor payloads or allocate
the connector weights in RAM.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

from safetensors import safe_open


TEST_NUMBER = "053"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to LTX-2 distilled embeddings connector safetensors")
    args = parser.parse_args()

    path = os.path.abspath(args.checkpoint)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    print(f"[LTX-2 TEST {TEST_NUMBER}] Distilled connector checkpoint inventory")
    print(f"FILE: {path}")
    print(f"SIZE: {os.path.getsize(path):,} bytes")

    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        keys = sorted(handle.keys())
        dtype_counts: Counter[str] = Counter()
        prefix_counts: Counter[str] = Counter()
        rows: list[tuple[str, tuple[int, ...], str]] = []

        for key in keys:
            tensor_slice = handle.get_slice(key)
            shape = tuple(int(x) for x in tensor_slice.get_shape())
            dtype = str(tensor_slice.get_dtype())
            dtype_counts[dtype] += 1
            prefix = key.split(".", 1)[0]
            prefix_counts[prefix] += 1
            rows.append((key, shape, dtype))

    print(f"TENSOR COUNT: {len(rows)}")
    print(f"METADATA: {metadata if metadata else 'none'}")
    print("DTYPE COUNTS:")
    for dtype, count in sorted(dtype_counts.items()):
        print(f"  {dtype}: {count}")
    print("TOP-LEVEL PREFIX COUNTS:")
    for prefix, count in sorted(prefix_counts.items()):
        print(f"  {prefix}: {count}")

    print("TENSORS:")
    for key, shape, dtype in rows:
        print(f"  {key} | shape={shape} | dtype={dtype}")

    aggregate = [row for row in rows if "aggregate_embed" in row[0]]
    video = [row for row in rows if "video_embeddings_connector" in row[0]]
    audio = [row for row in rows if "audio_embeddings_connector" in row[0]]
    legacy = [row for row in rows if "embeddings_connector" in row[0] and not video and not audio]

    print("COMPONENT SUMMARY:")
    print(f"  AGGREGATE EMBED TENSORS: {len(aggregate)}")
    print(f"  VIDEO CONNECTOR TENSORS: {len(video)}")
    print(f"  AUDIO CONNECTOR TENSORS: {len(audio)}")
    print(f"  OTHER CONNECTOR-NAMED TENSORS: {len(legacy)}")
    print("RESULT: INVENTORY COMPLETE")
    print("NOTE: tensor names/shapes are reported as stored; no architecture is inferred from the filename.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[TEST ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)

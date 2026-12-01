#!/usr/bin/env python3
"""LTX-2 Test 053: inspect a safetensors header without loading tensor payloads."""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from collections import Counter


TEST_NUMBER = "053"


def read_header(path: str) -> dict:
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("File is too small to contain a safetensors header.")
        header_size = struct.unpack("<Q", prefix)[0]
        file_size = os.path.getsize(path)
        if header_size <= 0 or header_size > file_size - 8:
            raise ValueError(f"Invalid safetensors header length: {header_size}")
        raw = handle.read(header_size)
        if len(raw) != header_size:
            raise ValueError("Truncated safetensors header.")
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Safetensors header must be a JSON object.")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to distilled connector safetensors")
    args = parser.parse_args()

    path = os.path.abspath(args.checkpoint)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    header = read_header(path)
    metadata = header.pop("__metadata__", {})
    rows = []
    dtype_counts: Counter[str] = Counter()
    prefix_counts: Counter[str] = Counter()

    for key, item in sorted(header.items()):
        shape = tuple(int(x) for x in item["shape"])
        dtype = str(item["dtype"])
        offsets = tuple(int(x) for x in item["data_offsets"])
        dtype_counts[dtype] += 1
        prefix_counts[key.split(".", 1)[0]] += 1
        rows.append((key, shape, dtype, offsets))

    print(f"[LTX-2 TEST {TEST_NUMBER}] Distilled connector checkpoint inventory")
    print(f"FILE: {path}")
    print(f"SIZE: {os.path.getsize(path):,} bytes")
    print(f"TENSOR COUNT: {len(rows)}")
    print(f"METADATA: {metadata if metadata else 'none'}")
    print("DTYPE COUNTS:")
    for dtype, count in sorted(dtype_counts.items()):
        print(f"  {dtype}: {count}")
    print("TOP-LEVEL PREFIX COUNTS:")
    for prefix, count in sorted(prefix_counts.items()):
        print(f"  {prefix}: {count}")
    print("TENSORS:")
    for key, shape, dtype, offsets in rows:
        print(f"  {key} | shape={shape} | dtype={dtype} | bytes={offsets[1] - offsets[0]}")

    aggregate = [row for row in rows if "aggregate_embed" in row[0]]
    video = [row for row in rows if "video_embeddings_connector" in row[0]]
    audio = [row for row in rows if "audio_embeddings_connector" in row[0]]
    other_connector = [
        row for row in rows
        if "embeddings_connector" in row[0]
        and "video_embeddings_connector" not in row[0]
        and "audio_embeddings_connector" not in row[0]
    ]
    print("COMPONENT SUMMARY:")
    print(f"  AGGREGATE EMBED TENSORS: {len(aggregate)}")
    print(f"  VIDEO CONNECTOR TENSORS: {len(video)}")
    print(f"  AUDIO CONNECTOR TENSORS: {len(audio)}")
    print(f"  OTHER CONNECTOR-NAMED TENSORS: {len(other_connector)}")
    print("RESULT: INVENTORY COMPLETE")
    print("NOTE: Names and shapes are reported as stored; no architecture is inferred from the filename.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[TEST ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)

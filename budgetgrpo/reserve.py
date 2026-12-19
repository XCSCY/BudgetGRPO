"""Identify the unused portion of SFT validation without evaluating any model."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random

from .sft_pilot import read_sft


def partition(train, dev):
    # Replay both draws from menu_sft. Sampling dev from a fresh RNG would
    # silently include demonstration tasks used during checkpoint selection.
    rng = Random(42)
    rng.sample(train, 64)
    previous = rng.sample(dev, 32)
    excluded = {r["task_id"] for r in train + previous}
    remaining = [r for r in dev if r["task_id"] not in excluded]
    if len(excluded) != len(train) + 32 or len(remaining) != len(dev) - 32:
        raise ValueError("Overlapping SFT tasks")

    def instruction(row):
        user = next(m["content"] for m in row["messages"] if m["role"] == "user")
        return "".join(user.split()).casefold()

    seen = {instruction(r) for r in train + previous}
    ids = []
    for row in remaining:
        key = instruction(row)
        if not key or key in seen:
            raise ValueError("Empty or duplicate SFT request")
        seen.add(key)
        ids.append(row["task_id"])
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate task in reserve")
    return ids


def manifest(upstream):
    # read_sft verifies the source hashes and disjointness from all GRPO and
    # Final-200 IDs. Publish the order fingerprint only, never demonstrations.
    ids = partition(read_sft(upstream), read_sft(upstream, "validation"))
    payload = json.dumps(ids, separators=(",", ":")).encode()
    return dict(
        source="sft/validation",
        excluded_menu_dev=32,
        tasks=len(ids),
        ordered_ids_sha256=hashlib.sha256(payload).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    print(json.dumps(manifest(parser.parse_args().upstream), indent=2))

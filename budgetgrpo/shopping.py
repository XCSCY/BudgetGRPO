"""Read-only interoperability with a separately installed shopping-grpo checkout."""

import hashlib
import json
from pathlib import Path

from .core import Outcome

# Pin only digests, never ship tasks or derive training features from held-out data.
DIGESTS = {
    "grpo/train": "4e6d441e1a432223741b2968d1622d1e77ab855a7d8fe9275cd7df2bbf5565bf",
    "grpo/validation": "11e0e15ec9fe6911c7c5b8e8525ad06a0b020367e58461e6ab1baa3cdbe73d61",
    "evaluation/tasks": "d99112a20ef47534c27a32e4b38229bf048dcc6b06fef2e3e919aac3093662f5",
}


def splits(root):
    result = {}
    seen = set()
    for name, expected in DIGESTS.items():
        data = (Path(root) / "data" / (name + ".jsonl")).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected upstream split: {name}")
        ids = [json.loads(line)["task_id"] for line in data.splitlines()]
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError(f"Duplicate or overlapping tasks: {name}")
        seen.update(ids)
        result[name] = ids
    return result


def outcome(row, tokens):
    end = row.get("terminal_result") or {}
    detail = end.get("reward_detail") or {}
    valid = (
        row.get("status") == "done"
        and row.get("done") is True
        and end.get("done") is True
        and end.get("over") is True
        and detail.get("reward_valid") is True
        and detail.get("reward_version") == "shopsimulator-reward-v3"
        and not row.get("error")
        and not row.get("release_error")
    )
    strict = (
        valid
        and detail.get("reward_type") == "gold_purchase"
        and detail.get("termination_reason") == "gold_purchase"
        and detail.get("purchase_success") is True
    )
    return Outcome(float(end["reward"]) if valid else 0.0, tokens, strict, valid)


def evaluate_file(path, ids):
    values = dict.fromkeys(ids, False)
    observed = set()
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            task = int(row["task_id"])
            if task not in values or task in observed:
                raise ValueError(f"Unexpected or duplicate task {task}")
            observed.add(task)
            values[task] = outcome(row, 0).success
    if not observed:
        raise ValueError("Empty trajectory file")
    return values, len(values) - len(observed)


def terminal_labels(row):
    # Scores alone can be ambiguous. Keep the original labels without page content.
    detail = (row.get("terminal_result") or {}).get("reward_detail") or {}
    return {key: detail.get(key) for key in ("reward_type", "termination_reason")}


def collect(task, client, base_url, max_steps, *, terminal=None, **options):
    from shopping_grpo.evaluation.rollout import collect_for_task

    row = collect_for_task(
        {"task_id": task}, client, base_url=base_url, max_steps=max_steps, **options
    )
    if row.get("error") or row.get("release_error"):
        error = row.get("error") or row["release_error"]
        raise RuntimeError(f"Rollout failed on task {task}: {error['type']} {error['message']}")
    if terminal is not None:
        terminal.update(terminal_labels(row))
    return outcome(row, client.generated_tokens)

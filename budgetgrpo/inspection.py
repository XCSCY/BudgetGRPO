"""Paired greedy validation of the inspect-first rule on one fixed adapter."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .experiment import comparison, save
from .shopping import collect, splits


def summarize(pairs):
    left, right = zip(*pairs, strict=True)
    counts = {}
    for name, rows in (("baseline", left), ("inspect_first", right)):
        counts[name] = dict(
            terminals=Counter(row["reward_type"] if row["valid"] else "invalid" for row in rows),
            stopped_on_list=sum(row["list_stop"] for row in rows),
            successes=sum(row["success"] for row in rows),
        )
    return dict(arms=counts, paired=comparison(left, right))


def main():
    import torch
    from transformers import AutoTokenizer

    from .menu import MenuPolicy
    from .menu_sft import load_policy

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "adapter", "search", "upstream", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--env-url", default="http://127.0.0.1:5700")
    args = parser.parse_args()
    tasks = splits(args.upstream)["grpo/validation"]
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = load_policy(args.model, args.adapter).requires_grad_(False)
    search = load_policy(args.model, args.search).requires_grad_(False)
    pairs = []
    with torch.no_grad():
        for i, task in enumerate(tasks, 1):
            pair, queries = [], set()
            for inspect in (False, True):
                policy = MenuPolicy(
                    model,
                    tokenizer,
                    2048,
                    8,
                    greedy=True,
                    search_model=search,
                    inspect_first=inspect,
                )
                terminal = {}
                result = collect(task, policy, args.env_url, 8, terminal=terminal)
                queries.add(policy.query)
                pair.append(
                    dict(
                        task=task,
                        list_stop=policy.actions == ["search_products", "finish_without_purchase"],
                        **terminal,
                        **asdict(result),
                    )
                )
            if len(queries) != 1 or not next(iter(queries)):
                raise ValueError("Frozen search mismatch")
            pairs.append(pair)
            save(args.output / "pairs.json", pairs)
            if i % 5 == 0:
                print(f"{i}/{len(tasks)} pairs complete", flush=True)
    save(args.output / "summary.json", summarize(pairs))


if __name__ == "__main__":
    main()

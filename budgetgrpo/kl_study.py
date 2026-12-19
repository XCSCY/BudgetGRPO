"""Compare paired KL runs from saved records, without exporting task data."""

import argparse
from collections import Counter
from pathlib import Path

from .experiment import comparison, save
from .report import read, summarize
from .stability import ARMS, audit_labels, expected


def check_pair(control, regularized):
    settings = read(control / "settings.json")
    if not settings.get("share_menus") or not settings.get("stratified_study"):
        raise ValueError("Both arms must share menu replay and use paired sampling")
    if settings.get("kl_beta", 0) != 0:
        raise ValueError("Expected an unregularized control")
    other = read(regularized / "settings.json")
    beta = other.get("kl_beta", 0)
    if not 0 < beta < float("inf") or other != dict(settings, kl_beta=beta):
        raise ValueError("Only the positive KL coefficient may vary")
    for name in ("warmup.json", "sft.json"):
        if read(control / name) != read(regularized / name):
            raise ValueError(f"Unmatched starting records in {name}")


def transitions(before, after):
    # Include unchanged and invalid outcomes so row and column totals can be audited.
    if not before or before.keys() != after.keys():
        raise ValueError("Expected identical nonempty validation splits")
    return {
        label: Counter(after[t] for t in before if before[t] == label)
        for label in sorted(set(before.values()))
    }


def paired_metrics(left, right):
    valid = {r["task"] for r in left if r["valid"]} & {r["task"] for r in right if r["valid"]}
    result = comparison(left, right)
    # The main comparison keeps failures. This sensitivity check asks how
    # much the gap changes if both runs must have a valid terminal event.
    result["both_valid"] = (
        comparison(*([r for r in rows if r["task"] in valid] for rows in (left, right)))
        if valid
        else None
    )
    return result


def compare(control, regularized, upstream):
    check_pair(control, regularized)
    runs, outcomes = {}, []
    for name, folder in (("control", control), ("regularized", regularized)):
        report = summarize(folder, upstream)
        records = read(folder / "terminals.json")
        counts = audit_labels(records, expected(folder))
        labels = {}
        for arm in ARMS:
            labels[arm] = {
                r["task"]: r["reward_type"] if r["valid"] else "invalid"
                for r in records
                if r["phase"] == "validation" and r["arm"] == arm
            }
            report["arms"][arm]["training"].pop("by_round")
        outcomes.append(labels)
        report["validation_counts"] = {arm: counts[f"{arm}/validation"] for arm in ("sft", *ARMS)}
        runs[name] = report

    paired = {}
    for arm in ARMS:
        left, right = (read(folder / arm / "validation.json") for folder in (control, regularized))
        first = [read(folder / arm / "training.json")[0] for folder in (control, regularized)]
        paired[arm] = dict(
            paired_metrics(left, right),
            transitions=transitions(outcomes[0][arm], outcomes[1][arm]),
            first_round=dict(
                matched_rollout_stats=all(
                    first[0][k] == first[1][k] for k in ("plan", "rewards", "distinct_paths")
                ),
                gradient_norms=[row["grad_norms"] for row in first],
                regularized_kl=first[1]["kl_to_sft"],
            ),
        )
    return dict(runs=runs, regularized_vs_control=paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "regularized", "upstream", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    save(args.output, compare(args.control, args.regularized, args.upstream))

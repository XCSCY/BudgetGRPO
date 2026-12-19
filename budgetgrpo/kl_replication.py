"""Recompute the KL replication separately from the exploratory seed."""

import argparse
from pathlib import Path

from .experiment import save
from .kl_study import compare
from .report import read
from .shopping import splits
from .stability import ARMS, SEEDS, contrast

REPLICATION = (42, 44)


def contrasts(ids, records, seeds):
    # One task is the sampling unit, even when several seeds see that task.
    results = {}
    for arm in ARMS:
        before = [records[s]["control"][arm] for s in seeds]
        after = [records[s]["regularized"][arm] for s in seeds]
        baseline = [records[s]["sft"] for s in seeds]
        results[arm] = dict(
            vs_control=contrast(ids, before, after),
            vs_sft=contrast(ids, baseline, after),
        )
    return dict(seeds=list(seeds), arms=results)


def aggregate(folders, upstream):
    ids = splits(upstream)["grpo/validation"]
    records, rows = {}, []
    reference = {}
    for seed in SEEDS:
        folder = folders[seed]
        study = compare(folder / "control", folder / "regularized", upstream)
        runs = study["runs"]
        settings = runs["control"]["settings"].copy()
        if (
            settings.pop("seed") != seed
            or settings["lr"] != 5e-5
            or settings["rounds"] != 24
            or settings["batch"] != 6
            or settings.get("inspect_first", False)
            or runs["regularized"]["settings"]["kl_beta"] != 0.1
            or any(r["pool_size"] != 100 or r["warmup_rollouts"] != 400 for r in runs.values())
        ):
            raise ValueError("Unexpected replication design")
        baseline = read(folder / "control/sft.json")
        common = dict(
            settings=settings,
            kl_beta=runs["regularized"]["settings"]["kl_beta"],
            sft=runs["control"]["validation_counts"]["sft"],
        )
        if not reference:
            reference = common
        elif common != reference or baseline != records[SEEDS[0]]["sft"]:
            raise ValueError("Configuration or SFT validation differs across seeds")
        records[seed] = dict(sft=baseline)
        row = dict(seed=seed, paired=study["regularized_vs_control"])
        for name, run in runs.items():
            records[seed][name] = {}
            row[name] = {}
            for arm in ARMS:
                records[seed][name][arm] = read(folder / name / arm / "validation.json")
                details = run["arms"][arm]
                train = details["training"]
                row[name][arm] = dict(
                    validation=details["validation_vs_sft"],
                    terminals=run["validation_counts"][arm],
                    informative=train["informative"],
                    groups=train["groups"],
                    steps=train["optimizer_steps"],
                    seconds=train["seconds"],
                    mean_kl=train.get("mean_kl_to_sft"),
                )
        rows.append(row)
    return dict(
        **reference,
        tasks=len(ids),
        runs=rows,
        replication=contrasts(ids, records, REPLICATION),
        all_seeds=contrasts(ids, records, SEEDS),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for seed in SEEDS:
        parser.add_argument(f"--seed-{seed}", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    folders = {s: getattr(args, f"seed_{s}") for s in SEEDS}
    save(args.output, aggregate(folders, args.upstream))

"""Freeze a paired shopping evaluation and verify its local artifacts."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from .experiment import comparison, save
from .report import read, reward_changes
from .sft_pilot import read_sft
from .shopping import DIGESTS, splits
from .study import bootstrap

SEEDS = (42, 43, 44)
ARMS = ("budgetgrpo", "stratified")
KEYS = tuple(f"seed-{seed}/{arm}" for seed in SEEDS for arm in ARMS)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            result.update(chunk)
    return result.hexdigest()


def adapter_hashes(folder):
    config = read(folder / "adapter_config.json")
    # PEFT embeds the local base model path. Hash the actual base files separately.
    config.pop("base_model_name_or_path", None)
    return {
        "config": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "weights": digest(folder / "adapter_model.safetensors"),
    }


def freeze(model, search, run, upstream):
    from importlib.metadata import version

    train = {x["task_id"] for x in read_sft(upstream)}
    if train.intersection(x["task_id"] for x in read_sft(upstream, "validation")):
        raise ValueError("SFT splits overlap")
    base = {
        p.name: digest(p)
        for p in sorted(model.iterdir())
        if p.suffix in (".json", ".jinja", ".safetensors", ".txt")
    }
    if not any(k.endswith(".safetensors") for k in base):
        raise ValueError("Missing local model weights")
    adapters = {k: adapter_hashes(run / k / "adapter") for k in KEYS}
    if len({v["config"] for v in adapters.values()}) != 1:
        raise ValueError("Downstream adapters require identical configurations")
    search_hashes = adapter_hashes(search)
    for seed in SEEDS:
        folder = run / f"seed-{seed}"
        settings = read(folder / "settings.json")
        if (
            settings["seed"] != seed
            or settings["search_adapter_sha256"] != search_hashes["weights"]
        ):
            raise ValueError("Inconsistent seed or search weights")
        checks = read(folder / "weight-checks.json")
        for arm in ARMS:
            if adapters[f"seed-{seed}/{arm}"]["weights"] != checks[arm]["sha256"]:
                raise ValueError("Adapter differs from the training record")
    return dict(
        seeds=list(SEEDS),
        arms=list(ARMS),
        max_steps=8,
        context=2048,
        greedy=True,
        device="cpu",
        dtype="bfloat16",
        threads=6,
        split_sha256=DIGESTS,
        base=base,
        search=search_hashes,
        adapters=adapters,
        packages={pkg: version(pkg) for pkg in ("torch", "peft", "transformers")},
        code={
            p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))
        },
    )


def summarize(ids, rows):
    if not ids or len(ids) != len(set(ids)) or set(rows) != set(KEYS):
        raise ValueError("Expected all frozen runs and a unique task list")
    indexed = {}
    for key, items in rows.items():
        if sorted(r["task"] for r in items) != sorted(ids):
            raise ValueError("Incomplete, duplicate or unexpected tasks")
        indexed[key] = {r["task"]: r["success"] for r in items}
    runs = []
    for seed in SEEDS:
        left, right = (rows[f"seed-{seed}/{arm}"] for arm in ARMS)
        changes = reward_changes(left, right)
        paired = comparison(left, right)
        runs.append(
            dict(
                seed=seed,
                original=comparison(left, left),
                stratified=paired,
                reward_changes=changes,
            )
        )
    # Resample tasks, keeping every seed's observation of a task together.
    deltas = [
        fmean(
            int(indexed[f"seed-{s}/stratified"][i]) - int(indexed[f"seed-{s}/budgetgrpo"][i])
            for s in SEEDS
        )
        for i in ids
    ]
    return dict(
        tasks=len(ids),
        runs=runs,
        success_rate={
            arm: fmean(sum(indexed[f"seed-{s}/{arm}"].values()) / len(ids) for s in SEEDS)
            for arm in ARMS
        },
        delta=fmean(deltas),
        task_bootstrap_ci95=bootstrap(deltas),
    )


def weight_switcher(model, run):
    import torch
    from safetensors.torch import load_file

    # Prefix reuse is safe only when all earlier adapter tensors are identical.
    params = {
        k.replace(".default.weight", ".weight"): p
        for k, p in model.model.named_parameters()
        if ".lora_" in k
    }
    mutable = {k for k, p in params.items() if p.requires_grad}
    if len(mutable) != 4 or not all(".layers.23." in k for k in mutable):
        raise ValueError("Expected exactly four last-block LoRA matrices")
    bank = {}
    for key in KEYS:
        weights = load_file(run / key / "adapter/adapter_model.safetensors")
        if weights.keys() != params.keys():
            raise ValueError("Adapter layout mismatch")
        for name, tensor in weights.items():
            if not torch.isfinite(tensor).all() or tensor.shape != params[name].shape:
                raise ValueError("Invalid adapter tensor")
            if name not in mutable and not torch.equal(tensor, params[name]):
                raise ValueError("Frozen prefix differs between checkpoints")
        bank[key] = {name: weights[name] for name in mutable}
    model.requires_grad_(False)

    def select(key):
        for name, tensor in bank[key].items():
            params[name].copy_(tensor)

    return select


def replay(args, spec):
    import torch
    from transformers import AutoTokenizer

    from .menu import MenuPolicy
    from .menu_sft import load_policy
    from .shopping import collect

    if args.output is None:
        raise ValueError("Use a new --output directory")
    ids = splits(args.upstream)[args.split]
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(spec["threads"])
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    search = load_policy(args.model, args.search).requires_grad_(False)
    model = load_policy(args.model, args.run / KEYS[0] / "adapter")
    select = weight_switcher(model, args.run)
    results = {key: [] for key in KEYS}
    save(args.output / "plan.json", {"split": args.split, "manifest": digest(args.manifest)})
    with torch.no_grad():
        for index, task in enumerate(ids, 1):
            queries = set()
            for key in KEYS:
                select(key)
                policy = MenuPolicy(
                    model,
                    tokenizer,
                    spec["context"],
                    spec["max_steps"],
                    greedy=spec["greedy"],
                    search_model=search,
                )
                outcome = collect(task, policy, args.env_url, spec["max_steps"])
                queries.add(policy.query)
                results[key].append(dict(task=task, **asdict(outcome)))
            if len(queries) != 1 or not next(iter(queries)):
                raise ValueError("Frozen search mismatch")
            save(args.output / "outcomes.json", results)
            if index % 10 == 0:
                print(f"{index}/{len(ids)} tasks complete", flush=True)
    if args.split == "grpo/validation":
        for key, items in results.items():
            if items != read(args.run / key / "validation.json"):
                raise ValueError(f"Validation replay mismatch for {key}")
    report = summarize(ids, results)
    report.update(split=args.split, manifest_sha256=digest(args.manifest))
    save(args.output / "summary.json", report)
    print("All paired runs complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "verify", "validation", "replay"))
    parser.add_argument(
        "--split", choices=("grpo/validation", "evaluation/tasks"), default="grpo/validation"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--env-url", default="http://127.0.0.1:5700")
    for name in ("model", "search", "run", "upstream", "manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    spec = freeze(args.model, args.search, args.run, args.upstream)
    if args.action == "freeze":
        if args.manifest.exists():
            raise FileExistsError(args.manifest)
        save(args.manifest, spec)
    elif spec != read(args.manifest):
        raise ValueError("Frozen evaluation inputs have changed")
    if args.action == "replay":
        replay(args, spec)
    elif args.action == "validation":
        rows = {k: read(args.run / k / "validation.json") for k in KEYS}
        print(json.dumps(summarize(splits(args.upstream)["grpo/validation"], rows), indent=2))
    else:
        print("Manifest SHA-256", digest(args.manifest))


if __name__ == "__main__":
    main()

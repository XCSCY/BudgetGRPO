"""Freeze and score the 168 reserved SFT tasks with six stratified policies and SFT."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .acceptance import SEEDS, adapter_hashes, digest
from .experiment import comparison, save
from .report import read
from .reserve import partition
from .sft_pilot import read_sft
from .shopping import collect
from .stability import contrast

ARMS = ("control", "regularized")
KEYS = ("sft", *(f"{s}-{arm}" for s in SEEDS for arm in ARMS))
PACKAGES = {"torch": "2.8.0+cu128", "transformers": "5.16.1", "peft": "0.22.0"}


def fingerprint(ids):
    if len(ids) != 168 or len(set(ids)) != 168 or any(type(i) is not int for i in ids):
        raise ValueError("Expected exactly 168 distinct integer IDs")
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def paths(args):
    result = {"sft": args.sft}
    for seed in SEEDS:
        for arm in ARMS:
            run = getattr(args, f"seed_{seed}") / arm
            result[f"{seed}-{arm}"] = run / "stratified/adapter"
    return result


def freeze(args, ids):
    ordered = fingerprint(ids)
    if ordered != read(args.reserve)["ordered_ids_sha256"]:
        raise ValueError("Reserved task order changed")
    adapters = {key: adapter_hashes(path) for key, path in paths(args).items()}
    search = adapter_hashes(args.search)
    if len({a["weights"] for a in adapters.values()}) != len(KEYS):
        raise ValueError("Repeated checkpoint")
    for seed in SEEDS:
        for arm, beta in zip(ARMS, (0, 0.1), strict=True):
            folder = getattr(args, f"seed_{seed}") / arm
            settings = read(folder / "settings.json")
            expected = read(folder / "weight-checks.json")["stratified"]["sha256"]
            if (
                settings["seed"] != seed
                or settings.get("kl_beta", 0) != beta
                or settings["lr"] != 5e-5
                or not settings["share_menus"]
                or settings["adapter_sha256"] != adapters["sft"]["weights"]
                or settings["search_adapter_sha256"] != search["weights"]
                or adapters[f"{seed}-{arm}"]["weights"] != expected
            ):
                raise ValueError("Checkpoint does not match the paired KL study")
    base = {
        p.name: digest(p)
        for p in sorted(args.model.iterdir())
        if p.suffix in (".json", ".jinja", ".safetensors", ".txt")
    }
    if not any(k.endswith(".safetensors") for k in base):
        raise ValueError("Missing base model")
    return dict(
        tasks=len(ids),
        ordered_ids_sha256=ordered,
        seeds=list(SEEDS),
        order=list(KEYS),
        adapters=adapters,
        search=search,
        base=base,
        packages=PACKAGES,
        greedy=True,
        device="cuda",
        threads=6,
        dtype="bfloat16",
        context=2048,
        max_steps=8,
        code={
            p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))
        },
    )


def summarize(ids, rows):
    if not ids or len(ids) != len(set(ids)) or set(rows) != set(KEYS):
        raise ValueError("Incomplete comparison")
    counts = {}
    queries = {}
    for key, records in rows.items():
        if [r["task"] for r in records] != ids:
            raise ValueError("Missing, repeated or out-of-order task")
        labels = Counter()
        for r in records:
            query = r["query_sha256"]
            if not query or queries.setdefault(r["task"], query) != query:
                raise ValueError("Inconsistent frozen search")
            label = r["reward_type"] if r["valid"] else "invalid"
            if not label or (label == "gold_purchase") != r["success"]:
                raise ValueError("Terminal label disagrees with strict success")
            labels[label] += 1
        counts[key] = labels
    control, regularized = ([rows[f"{s}-{arm}"] for s in SEEDS] for arm in ARMS)
    baseline = [rows["sft"]] * len(SEEDS)
    return dict(
        tasks=len(ids),
        interactions=len(ids) * len(KEYS),
        terminals=counts,
        paired=[
            dict(seed=s, **comparison(a, b))
            for s, a, b in zip(SEEDS, control, regularized, strict=True)
        ],
        regularized_vs_control=contrast(ids, control, regularized),
        regularized_vs_sft=contrast(ids, baseline, regularized),
        control_vs_sft=contrast(ids, baseline, control),
    )


def replay(args, ids, spec):
    from importlib.metadata import version

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .menu import MenuPolicy
    from .menu_sft import load_policy

    if any(version(k) != v for k, v in spec["packages"].items()):
        raise ValueError("Unexpected inference runtime")
    torch.set_num_threads(spec["threads"])
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    search = load_policy(args.model, args.search).requires_grad_(False)
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    for key, folder in paths(args).items():
        # Rebuild the full model for each six-block adapter. A cached hidden
        # prefix from another policy would make the paired results invalid.
        base = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
        ).to(spec["device"])
        model = PeftModel.from_pretrained(base, folder, local_files_only=True, is_trainable=True)
        model.eval().requires_grad_(False)
        results[key] = []
        with torch.no_grad():
            for task in ids:
                policy = MenuPolicy(
                    model,
                    tokenizer,
                    spec["context"],
                    spec["max_steps"],
                    greedy=spec["greedy"],
                    search_model=search,
                )
                terminal = {}
                outcome = collect(task, policy, args.env_url, spec["max_steps"], terminal=terminal)
                if not policy.query:
                    raise ValueError("Missing frozen search")
                query = hashlib.sha256(policy.query.encode()).hexdigest()
                results[key].append(
                    dict(task=task, query_sha256=query, **terminal, **asdict(outcome))
                )
                save(args.output / f"{key}.json", results[key])
        del policy, model, base
        print("Completed", key, flush=True)
    report = summarize(ids, results)
    report["manifest_sha256"] = digest(args.manifest)
    save(args.output / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "verify", "replay"))
    for name in (
        "model",
        "search",
        "sft",
        "manifest",
        "reserve",
        "ids",
        "seed-42",
        "seed-43",
        "seed-44",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--env-url", default="http://127.0.0.1:5700")
    args = parser.parse_args()
    if args.action == "freeze":
        if not args.upstream or args.manifest.exists() or args.ids.exists():
            parser.error("Freeze requires upstream and fresh manifest and private ID paths")
        ids = partition(read_sft(args.upstream), read_sft(args.upstream, "validation"))
        spec = freeze(args, ids)
        save(args.ids, ids)
        save(args.manifest, spec)
        return
    ids, spec = read(args.ids), read(args.manifest)
    if freeze(args, ids) != spec:
        raise ValueError("Frozen inputs changed")
    if args.action == "replay":
        if not args.output:
            parser.error("Replay requires a new output directory")
        replay(args, ids, spec)


if __name__ == "__main__":
    main()

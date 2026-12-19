"""Paired, equal-rollout pilot on a local ShopSimulator instance."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path
from random import Random
from statistics import fmean

from .core import MODES, Metrics, Scheduler
from .shopping import collect, splits
from .study import paired


def stream_seed(seed, phase, task, attempt):
    # Keep the common random stream intact when arms visit tasks in different orders.
    key = f"{seed}:{phase}:{task}:{attempt}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def experiment_modes(settings):
    if settings.get("stratified_study"):
        return ("budgetgrpo", "stratified")
    return MODES


def stratified_draws(seed, task, start, size, depth):
    """Randomize strata independently at each decision, before any rollout ends."""
    if min(size, depth) < 1:
        raise ValueError("Expected positive group size and depth")
    rows = [[] for _ in range(size)]
    for step in range(depth):
        rng = Random(stream_seed(seed, f"stratum-{step}", task, start))
        values = [(i + rng.random()) / size for i in range(size)]
        rng.shuffle(values)
        for row, value in zip(rows, values, strict=True):
            row.append(min(value, 1.0 - 2**-53))
    return rows


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    temp.replace(path)


def evaluate(tasks, rollout):
    rows = []
    for task in tasks:
        result = rollout("validation", task, 0)
        rows.append({"task": task, **asdict(result)})
    return rows


def comparison(reference, rows):
    def flags(items):
        mapped = {r["task"]: r["success"] for r in items}
        if len(mapped) != len(items):
            raise ValueError("Duplicate evaluation task")
        return mapped

    valid = [r for r in rows if r["valid"]]
    return dict(
        paired(flags(reference), flags(rows)),
        successes=sum(r["success"] for r in rows),
        valid=len(valid),
        mean_valid_reward=fmean(r["reward"] for r in valid) if valid else None,
    )


def pilot_round(scheduler, batch, rollout, update_fn, *, draw_group=None, track_paths=False):
    plan = scheduler.plan(batch)
    groups, traces = {}, {}
    metrics = Metrics()
    for task, n in plan.items():
        start = scheduler.tasks[task].count
        if draw_group is None:
            pairs = [rollout("train", task, start + j) for j in range(n)]
        else:
            draws = draw_group(task, start, n)
            pairs = [rollout("train", task, start + j, draws[j]) for j in range(n)]
        groups[task], traces[task] = zip(*pairs, strict=True)
        metrics.add(groups[task])
    signals = scheduler.record(plan, groups)
    norms = []
    steps = update_fn(traces, signals, grad_norms=norms)
    row = dict(
        metrics.report(),
        plan=plan,
        optimizer_steps=steps,
        grad_norms=norms,
        rewards={i: [r.reward if r.valid else None for r in g] for i, g in groups.items()},
    )
    if track_paths:
        # Under frozen search, the same task and menu choices determine the same path.
        row["distinct_paths"] = {
            task: len({tuple(turn.index for turn in path) for path in paths})
            for task, paths in traces.items()
        }
    return row


def check_design(args, available):
    if not 2 <= args.batch <= args.pool_size <= available or args.rounds < 1:
        raise ValueError("Require 2 <= batch <= pool size <= training split and positive rounds")
    if args.seeds is not None and len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Expected distinct seeds")
    if not 0 < args.lr < float("inf"):
        raise ValueError("Learning rate must be positive and finite")
    if not 0 <= args.kl_beta < float("inf"):
        raise ValueError("KL coefficient must be finite and nonnegative")
    if args.stratified_study and args.search_adapter is None:
        raise ValueError("The paired sampling study requires a frozen search adapter")


def run(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ids = splits(args.upstream)
    check_design(args, len(ids["grpo/train"]))
    if not args.model.is_dir() or not args.adapter.is_dir():
        raise ValueError("Local model and SFT adapter required")
    if args.device == "cpu" and not args.last_block:
        raise ValueError("CPU pilot requires --last-block")
    if args.device == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("The pilot requires a BF16 CUDA GPU")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    seeds = args.seeds or [args.seed]
    torch.manual_seed(seeds[0])
    settings = dict(
        rounds=args.rounds,
        batch=args.batch,
        warmup_per_task=4,
        context=2048,
        max_steps=8,
        lr=args.lr,
        torch=torch.__version__,
        device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        adapter_sha256=hashlib.sha256(
            (args.adapter / "adapter_model.safetensors").read_bytes()
        ).hexdigest(),
    )
    if args.stratified_study:
        settings["stratified_study"] = True
    if args.kl_beta:
        settings["kl_beta"] = args.kl_beta
    if args.kl_beta or args.share_menus:
        settings["share_menus"] = True
    if args.inspect_first:
        settings["inspect_first"] = True
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    search_model = None
    if args.search_adapter is not None:
        from .menu_sft import load_policy

        # Keep search on CPU and outside both the optimizer and the replay graph.
        search_model = load_policy(args.model, args.search_adapter).requires_grad_(False)
        settings["search_adapter_sha256"] = hashlib.sha256(
            (args.search_adapter / "adapter_model.safetensors").read_bytes()
        ).hexdigest()
    base = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(args.device)
    model = PeftModel.from_pretrained(base, args.adapter, local_files_only=True, is_trainable=True)
    model.eval()
    adapter = model
    if args.last_block:
        from .prefix import FrozenPrefix, verify_replay

        model = FrozenPrefix(adapter, capacity=768 if args.seeds else 384)
        probe = tokenizer("Choose the next action.", return_tensors="pt").input_ids.to(model.device)
        settings["replay_check"] = verify_replay(model, probe)
        if args.device == "cpu":
            settings["threads"] = torch.get_num_threads()
            settings["replay_check"]["candidate_diff"] = model.verify_candidates(probe)
        print("replay check", settings["replay_check"], flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    settings.update(last_block=args.last_block, trainable=sum(p.numel() for p in params))
    original = [p.detach().clone() for p in params]

    def restore():
        # Reset before warmup too, so later seeds never inherit earlier updates.
        with torch.no_grad():
            for p, start in zip(params, original, strict=True):
                p.copy_(start)
                p.grad = None

    for seed in seeds:
        torch.manual_seed(seed)
        restore()
        directory = out
        if args.seeds:
            directory = out / f"seed-{seed}"
            directory.mkdir()
        pool = Random(seed).sample(ids["grpo/train"], args.pool_size)
        config = dict(settings, seed=seed, train_pool=pool)
        print("seed", seed, flush=True)
        run_seed(
            directory,
            config,
            ids["grpo/validation"],
            args.env_url,
            model,
            adapter,
            tokenizer,
            params,
            original,
            restore,
            search_model,
            record_terminals=args.record_terminals,
        )


def run_seed(
    out,
    settings,
    validation,
    env_url,
    model,
    adapter,
    tokenizer,
    params,
    original,
    restore,
    search_model=None,
    *,
    record_terminals=False,
):
    import torch

    from .menu import MenuPolicy
    from .policy import update

    save(out / "settings.json", settings)
    pool = settings["train_pool"]
    queries = {}
    search_count = 0
    terminals = []
    mode = "sft"

    def rollout(phase, task, attempt, draws=None):
        nonlocal search_count
        generator = torch.Generator(device=model.device).manual_seed(
            stream_seed(settings["seed"], phase, task, attempt)
        )
        policy = MenuPolicy(
            model,
            tokenizer,
            settings["context"],
            settings["max_steps"],
            greedy=phase == "validation",
            generator=generator,
            search_model=search_model,
            draws=draws,
            inspect_first=settings.get("inspect_first", False),
        )
        terminal = {} if record_terminals else None
        result = collect(task, policy, env_url, settings["max_steps"], terminal=terminal)
        if terminal is not None:
            terminals.append(
                dict(
                    arm=mode, phase=phase, task=task, attempt=attempt, **terminal, **asdict(result)
                )
            )
        if search_model is not None:
            if not policy.query or queries.setdefault(task, policy.query) != policy.query:
                raise RuntimeError("Frozen search changed or omitted a query")
            search_count += 1
        return (result, policy.turns) if phase == "train" else result

    warm = {}
    for task in pool:
        warm[task] = [rollout("warmup", task, i) for i in range(settings["warmup_per_task"])]
        print("warmup", task, [r.reward if r.valid else None for r in warm[task]], flush=True)
    save(out / "warmup.json", {i: [asdict(r) for r in g] for i, g in warm.items()})
    summary = {}
    reference = evaluate(validation, rollout)
    save(out / "sft.json", reference)
    summary["sft"] = comparison(reference, reference)
    print("sft", summary["sft"], flush=True)

    for mode in experiment_modes(settings):
        restore()
        optimizer = torch.optim.AdamW(params, lr=settings["lr"])
        stratified = mode == "stratified"
        scheduler = Scheduler(pool, "budgetgrpo" if stratified else mode, settings["seed"])
        draw_group = partial(stratified_draws, settings["seed"], depth=settings["max_steps"])
        for task in pool:
            scheduler.tasks[task].observe(warm[task])
        directory = out / mode
        directory.mkdir()
        logs = []
        cuda = model.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        for index in range(settings["rounds"]):
            start = time.monotonic()
            kl_values = []
            row = pilot_round(
                scheduler,
                settings["batch"],
                rollout,
                partial(
                    update,
                    model,
                    optimizer,
                    kl_beta=settings.get("kl_beta", 0.0),
                    reference=original,
                    kl_values=kl_values,
                    share_menus=settings.get("share_menus", False),
                ),
                draw_group=draw_group if stratified else None,
                track_paths=settings.get("stratified_study", False),
            )
            if settings.get("kl_beta"):
                row["kl_to_sft"] = kl_values
            if cuda:
                torch.cuda.synchronize()
            row.update(
                round=index,
                seconds=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated() if cuda else None,
            )
            logs.append(row)
            save(directory / "training.json", logs)
            print(
                mode,
                index,
                row["plan"],
                row["informative"],
                row["grad_norms"],
                row["seconds"],
                flush=True,
            )
        delta = (
            sum(
                (p.detach() - init).double().square().sum().item()
                for p, init in zip(params, original, strict=True)
            )
            ** 0.5
        )
        adapter.save_pretrained(directory / "adapter")
        results = evaluate(validation, rollout)
        save(directory / "validation.json", results)
        summary[mode] = dict(
            comparison(reference, results),
            delta_l2=delta,
            **{
                k: sum(r[k] for r in logs)
                for k in (
                    "groups",
                    "rollouts",
                    "informative",
                    "constant",
                    "invalid",
                    "optimizer_steps",
                    "tokens",
                    "seconds",
                )
            },
        )
        save(out / "summary.json", summary)
        if record_terminals:
            save(out / "terminals.json", terminals)
        print(mode, summary[mode], flush=True)
    if search_model is not None:
        save(out / "search.json", dict(queries=search_count, tasks=len(queries)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "model", "adapter", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--env-url", default="http://127.0.0.1:5700")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument(
        "--share-menus", action="store_true", help="Share identical menu replays as in KL runs"
    )
    parser.add_argument(
        "--kl-beta", type=float, default=0.0, help="KL weight to the initial menu policy"
    )
    parser.add_argument(
        "--inspect-first", action="store_true", help="Inspect a visible product before stopping"
    )
    parser.add_argument(
        "--record-terminals", action="store_true", help="Save private outcome labels"
    )
    parser.add_argument(
        "--stratified-study",
        action="store_true",
        help="Compare independent and stratified BudgetGRPO rollouts",
    )
    parser.add_argument("--search-adapter", type=Path, help="Freeze greedy Qwen3.5 search on CPU")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=42)
    seeds.add_argument("--seeds", type=int, nargs="+", help="Run each seed in its own directory")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--pool-size", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--last-block",
        action="store_true",
        help="Qwen3.5 only: train last-block LoRA and cache frozen activations",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()

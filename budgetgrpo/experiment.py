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


def pilot_round(scheduler, batch, rollout, update_fn):
    plan = scheduler.plan(batch)
    groups, traces = {}, {}
    metrics = Metrics()
    for task, n in plan.items():
        pairs = [rollout("train", task, scheduler.tasks[task].count + j) for j in range(n)]
        groups[task], traces[task] = zip(*pairs, strict=True)
        metrics.add(groups[task])
    signals = scheduler.record(plan, groups)
    norms = []
    steps = update_fn(traces, signals, grad_norms=norms)
    return dict(
        metrics.report(),
        plan=plan,
        optimizer_steps=steps,
        grad_norms=norms,
        rewards={i: [r.reward if r.valid else None for r in g] for i, g in groups.items()},
    )


def run(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .menu import MenuPolicy
    from .policy import update

    ids = splits(args.upstream)
    if not 2 <= args.pool_size <= len(ids["grpo/train"]) or args.rounds < 1:
        raise ValueError("Invalid pilot size")
    if not args.model.is_dir() or not args.adapter.is_dir():
        raise ValueError("Local model and SFT adapter required")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The pilot requires a BF16 CUDA GPU")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    pool = Random(args.seed).sample(ids["grpo/train"], args.pool_size)
    validation = ids["grpo/validation"]
    settings = dict(
        seed=args.seed,
        train_pool=pool,
        rounds=args.rounds,
        batch=2,
        warmup_per_task=4,
        context=2048,
        max_steps=8,
        lr=1e-6,
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        adapter_sha256=hashlib.sha256(
            (args.adapter / "adapter_model.safetensors").read_bytes()
        ).hexdigest(),
    )
    save(out / "settings.json", settings)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to("cuda")
    model = PeftModel.from_pretrained(base, args.adapter, local_files_only=True, is_trainable=True)
    model.eval()
    adapter = model
    if args.last_block:
        from .prefix import FrozenPrefix, verify_replay

        model = FrozenPrefix(adapter)
        probe = tokenizer("Choose the next action.", return_tensors="pt").input_ids.to(model.device)
        settings["replay_check"] = verify_replay(model, probe)
        print("replay check", settings["replay_check"], flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    settings.update(last_block=args.last_block, trainable=sum(p.numel() for p in params))
    save(out / "settings.json", settings)
    original = [p.detach().clone() for p in params]

    def rollout(phase, task, attempt):
        generator = torch.Generator(device=model.device).manual_seed(
            stream_seed(args.seed, phase, task, attempt)
        )
        policy = MenuPolicy(
            model,
            tokenizer,
            settings["context"],
            settings["max_steps"],
            greedy=phase == "validation",
            generator=generator,
        )
        result = collect(task, policy, args.env_url, settings["max_steps"])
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

    for mode in MODES:
        with torch.no_grad():
            for p, start in zip(params, original, strict=True):
                p.copy_(start)
        optimizer = torch.optim.AdamW(params, lr=settings["lr"])
        scheduler = Scheduler(pool, mode, args.seed)
        for task in pool:
            scheduler.tasks[task].observe(warm[task])
        directory = out / mode
        directory.mkdir()
        logs = []
        torch.cuda.reset_peak_memory_stats()
        for index in range(args.rounds):
            start = time.monotonic()
            row = pilot_round(
                scheduler,
                settings["batch"],
                rollout,
                partial(update, model, optimizer),
            )
            torch.cuda.synchronize()
            row.update(
                round=index,
                seconds=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated(),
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
        print(mode, summary[mode], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "model", "adapter", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--env-url", default="http://127.0.0.1:5700")
    parser.add_argument("--seed", type=int, default=42)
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

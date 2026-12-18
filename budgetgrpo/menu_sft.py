"""CPU last-block imitation training on menu decisions, followed by paired shopping runs."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import fmean

import torch
import torch.nn.functional as F

from .experiment import comparison, evaluate, save
from .menu import MenuPolicy, encode_menu, menu
from .prefix import FrozenPrefix, verify_replay
from .report import read, reward_changes
from .sft_pilot import read_sft
from .shopping import collect, splits


@dataclass
class Example:
    prompt: torch.Tensor
    candidates: torch.Tensor
    target: int
    action: str


def decisions(messages):
    request = next(m["content"] for m in messages if m["role"] == "user")
    calls = [(i, t["function"]) for i, m in enumerate(messages) for t in m.get("tool_calls", [])]
    opened = [i for i, call in calls if call["name"] == "open_product"]
    if not opened or calls[-1][1]["name"] != "buy_now":
        return
    for i, call in calls:
        # Previous product visits may be detours. Successful demonstrations also
        # contain no negative buy examples, so omit buy/stop supervision.
        if i < opened[-1] or call["name"] not in ("open_product", "select_option"):
            continue
        page = messages[i - 1]
        if page["role"] != "tool":
            raise ValueError("Expected a page before the teacher action")
        context, choices = menu(request, page["content"], 8)
        matches = [
            j
            for j, choice in enumerate(choices)
            if choice.name == call["name"] and choice.arguments == json.loads(call["arguments"])
        ]
        if len(matches) == 1 and len(choices) > 1:
            yield request, context, choices, matches[0]


def dataset(rows, tokenizer):
    examples = []
    covered = 0
    for row in rows:
        size = len(examples)
        for request, context, choices, target in decisions(row["messages"]):
            ids, codes = encode_menu(tokenizer, request, context, choices, 2048)
            examples.append(Example(ids, torch.tensor(codes), target, choices[target].name))
        covered += int(len(examples) > size)
    if not examples:
        raise ValueError("No representable decisions")
    return examples, dict(
        sampled_tasks=len(rows),
        covered_tasks=covered,
        decisions=len(examples),
        counts=dict(Counter(x.action for x in examples)),
    )


def objective(model, item):
    logits = model.candidate_logits(item.prompt, item.candidates).float()
    return F.cross_entropy(logits, torch.tensor(item.target)), logits


@torch.no_grad()
def score(model, examples):
    losses, correct = [], Counter()
    for item in examples:
        loss, logits = objective(model, item)
        losses.append(loss.item())
        correct[item.action] += int(logits.argmax().item() == item.target)
    return dict(
        mean_loss=fmean(losses),
        correct=sum(correct.values()),
        correct_by_action=dict(correct),
        first_choice_correct=sum(x.target == 0 for x in examples),
    )


def train_epoch(model, examples, optimizer, params, batch):
    losses, steps = [], 0
    for start in range(0, len(examples), batch):
        group = examples[start : start + batch]
        optimizer.zero_grad(set_to_none=True)
        for item in group:
            loss, _ = objective(model, item)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite imitation loss")
            (loss / len(group)).backward()
            losses.append(loss.item())
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        steps += 1
    return dict(steps=steps, mean_loss=fmean(losses))


def shop(model, tokenizer, ids, url, search_model=None):
    actions = Counter()

    def rollout(phase, task, attempt):
        policy = MenuPolicy(model, tokenizer, 2048, 8, greedy=True, search_model=search_model)
        result = collect(task, policy, url, 8)
        actions.update(policy.actions)
        return result

    return evaluate(ids, rollout), dict(actions)


def load_policy(model_path, adapter_path):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    )
    adapter = PeftModel.from_pretrained(
        base, adapter_path, is_trainable=True, local_files_only=True
    )
    adapter.eval()
    return FrozenPrefix(adapter, capacity=768)


def search_control(args, tokenizer):
    run_dir = args.search_control
    report = read(run_dir / "report.json")
    digest = hashlib.sha256((args.adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    if digest != report["settings"]["adapter_sha256"]:
        raise ValueError("Search adapter differs from the original baseline")
    ids = splits(args.upstream)["grpo/validation"]
    previous = {name: read(run_dir / f"{name}.json") for name in ("before", "after")}
    for name, rows in previous.items():
        if [row["task"] for row in rows] != ids:
            raise ValueError("Unexpected validation split")
        if any(report[name][k] != v for k, v in comparison(previous["before"], rows).items()):
            raise ValueError("Reference results do not match the report")
    search = load_policy(args.model, args.adapter)
    tuned = load_policy(args.model, run_dir / "adapter")
    results, actions = shop(tuned, tokenizer, ids, args.env_url, search_model=search)
    save(args.output / "validation.json", results)
    summary = {
        f"vs_{name}": dict(comparison(rows, results), reward_changes=reward_changes(rows, results))
        for name, rows in previous.items()
    }
    summary.update(actions=actions, exploratory=True)
    save(args.output / "report.json", summary)
    print(summary, flush=True)


def run(args):
    from transformers import AutoTokenizer

    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if args.search_control:
        return search_control(args, tokenizer)
    train_rows = read_sft(args.upstream)
    dev_rows = read_sft(args.upstream, "validation")
    if {r["task_id"] for r in train_rows} & {r["task_id"] for r in dev_rows}:
        raise ValueError("Overlapping demonstrations")
    config = dict(
        seed=42,
        epochs=2,
        batch=4,
        lr=5e-4,
        threads=torch.get_num_threads(),
        adapter_sha256=hashlib.sha256(
            (args.adapter / "adapter_model.safetensors").read_bytes()
        ).hexdigest(),
    )
    rng = Random(config["seed"])
    torch.manual_seed(config["seed"])
    train, train_stats = dataset(rng.sample(train_rows, 64), tokenizer)
    dev, dev_stats = dataset(rng.sample(dev_rows, 32), tokenizer)
    print("examples", train_stats, dev_stats, flush=True)
    model = load_policy(args.model, args.adapter)
    probe = tokenizer("Choose the next action.", return_tensors="pt").input_ids
    config["replay_check"] = verify_replay(model, probe)
    config["replay_check"]["candidate_diff"] = model.verify_candidates(probe)
    params = [p for p in model.parameters() if p.requires_grad]
    config["trainable"] = sum(p.numel() for p in params)
    initial = [p.detach().clone() for p in params]
    optimizer = torch.optim.AdamW(params, lr=config["lr"])
    report = dict(
        settings=config, train=train_stats, dev=dev_stats, initial_dev=score(model, dev), epochs=[]
    )
    print("initial", report["initial_dev"], flush=True)
    save(root / "progress.json", report)
    best_loss = float("inf")
    for epoch in range(1, config["epochs"] + 1):
        rng.shuffle(train)
        metrics = train_epoch(model, train, optimizer, params, config["batch"])
        held_out = score(model, dev)
        if held_out["mean_loss"] < best_loss:
            best_loss = held_out["mean_loss"]
            best = [p.detach().clone() for p in params]
            report["selected_epoch"] = epoch
        report["epochs"].append(dict(epoch=epoch, train=metrics, dev=held_out))
        save(root / "progress.json", report)
        print("epoch", epoch, metrics, held_out, flush=True)
    # Freeze checkpoint selection before collecting any shopping validation outcomes.
    validation = splits(args.upstream)["grpo/validation"]
    results = {}
    for name, weights in (("before", initial), ("after", best)):
        with torch.no_grad():
            for param, value in zip(params, weights, strict=True):
                param.copy_(value)
        if name == "after":
            model.model.save_pretrained(root / "adapter")
        results[name], actions = shop(model, tokenizer, validation, args.env_url)
        save(root / f"{name}.json", results[name])
        report[name] = dict(comparison(results["before"], results[name]), actions=actions)
        print(name, report[name], flush=True)
    report["reward_changes"] = reward_changes(results["before"], results["after"])
    save(root / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "model", "adapter", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--env-url", default="http://127.0.0.1:5700")
    parser.add_argument(
        "--search-control", type=Path, help="Evaluate a completed run with baseline search"
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()

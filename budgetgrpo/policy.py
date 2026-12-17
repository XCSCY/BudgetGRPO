"""Single-device, on-policy reference loop. No dependency on private veRL internals."""

import json
import re
from dataclasses import dataclass

import torch

from .core import Metrics
from .shopping import collect


def assistant(text, index):
    """Normalize a single Qwen XML or JSON function call for the environment."""
    match = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
    fallback = {"role": "assistant", "content": text}
    if not match:
        return fallback
    payload = match[1]
    xml = re.fullmatch(r"<function=(\w+)>(.*?)</function>", payload, re.S)
    if xml:
        name = xml[1]
        args = {
            k: v.strip() for k, v in re.findall(r"<parameter=(\w+)>(.*?)</parameter>", xml[2], re.S)
        }
    else:
        try:
            call = json.loads(payload)
        except json.JSONDecodeError:
            return fallback
        if not isinstance(call, dict):
            return fallback
        name, args = call.get("name"), call.get("arguments", {})
    if not isinstance(name, str) or not isinstance(args, dict):
        return fallback
    return {
        "role": "assistant",
        "content": text[: match.start()].strip(),
        "tool_calls": [
            {
                "id": f"turn_{index}",
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        ],
    }


@dataclass
class Turn:
    ids: torch.Tensor
    start: int
    old: torch.Tensor

    def log_probs(self, model):
        # Causal logits at j-1 score token j. Prompt and tool outputs have no loss.
        logits = model(input_ids=self.ids, use_cache=False).logits[:, self.start - 1 : -1].float()
        target = self.ids[:, self.start :]
        return torch.log_softmax(logits, -1).gather(-1, target.unsqueeze(-1)).squeeze(-1)


class LocalPolicy:
    def __init__(self, model, tokenizer, context, turn_limit):
        self.model = model
        self.tokenizer = tokenizer
        self.context = context
        self.turn_limit = turn_limit
        self.turns = []
        self.generated_tokens = 0

    @torch.no_grad()
    def complete(self, messages, tools):
        from transformers import GenerationConfig

        ids = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=False,
        )
        ids = ids.to(self.model.device)
        start = ids.shape[-1]
        limit = min(self.turn_limit, self.context - start)
        if limit <= 0:
            return {"role": "assistant", "content": ""}
        eos = self.model.generation_config.eos_token_id
        # No top-k or temperature distortion: sampled and replayed probabilities must agree.
        config = GenerationConfig(
            do_sample=True,
            top_k=0,
            top_p=1.0,
            temperature=1.0,
            max_new_tokens=limit,
            eos_token_id=eos,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        result = self.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config
        )
        emitted = result[0, start:]
        self.generated_tokens += emitted.numel()
        turn = Turn(result, start, torch.empty(0))
        turn.old = turn.log_probs(self.model)
        self.turns.append(turn)
        return assistant(self.tokenizer.decode(emitted, skip_special_tokens=False), len(self.turns))


def update(model, optimizer, traces, signals, epochs=2, clip=0.2):
    active = [i for i, s in signals.items() if s is not None]
    if not active:
        return 0
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        for i in active:
            for turns, adv in zip(traces[i], signals[i], strict=True):
                length = sum(t.old.numel() for t in turns)
                if not length:
                    raise ValueError("Cannot update from an empty action trace")
                # Equal weight per group and per rollout, independent of n and trajectory length.
                denominator = len(active) * len(signals[i]) * length
                for turn in turns:
                    ratio = torch.exp(turn.log_probs(model) - turn.old.detach())
                    surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
                    (-surrogate.sum() / denominator).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return epochs


def run_round(scheduler, batch, make_client, base_url, max_steps, optimizer, model, **options):
    plan = scheduler.plan(batch)
    groups, traces, stats = {}, {}, Metrics()
    for task, size in plan.items():
        groups[task], traces[task] = [], []
        for _ in range(size):
            client = make_client()
            result = collect(task, client, base_url, max_steps, **options)
            groups[task].append(result)
            traces[task].append(client.turns)
        stats.add(groups[task])
    signals = scheduler.record(plan, groups)
    steps = update(model, optimizer, traces, signals)
    return dict(stats.report(), optimizer_steps=steps, plan=plan)


def train(args, task_ids):
    import time
    from random import Random

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .core import Scheduler

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The reference LoRA profile requires a BF16 CUDA device")
    if args.output.exists() or not args.model.is_dir():
        raise ValueError("Use a local model directory and a new output directory")
    torch.manual_seed(args.seed)
    if not args.batch <= args.pool_size <= len(task_ids):
        raise ValueError("Require batch <= pool-size <= training split size")
    # Share a task pool across ablations, independent of each scheduler's random stream.
    pool = Random(f"pool:{args.seed}").sample(task_ids, args.pool_size)
    scheduler = Scheduler(pool, args.mode, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    model = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=16,
            lora_dropout=0,
            target_modules=["q_proj", "v_proj"],
        ),
    )
    # Disable dropout during both generation and differentiable replay.
    model.eval()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-6)
    args.output.mkdir(parents=True)
    (args.output / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2), encoding="utf-8"
    )
    steps = 0
    with (args.output / "rounds.jsonl").open("x", encoding="utf-8") as log:
        for index in range(args.rounds):
            start = time.monotonic()
            row = run_round(
                scheduler,
                args.batch,
                lambda: LocalPolicy(model, tokenizer, args.context, args.turn_tokens),
                args.env_url,
                args.max_steps,
                optimizer,
                model,
            )
            torch.cuda.synchronize()
            row.update(
                round=index,
                seconds=time.monotonic() - start,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            )
            row["groups_per_device_hour"] = 3600 * row["informative"] / row["seconds"]
            steps += row["optimizer_steps"]
            print(json.dumps(row), file=log, flush=True)
            print(json.dumps(row), flush=True)
    if not steps:
        raise RuntimeError(
            "No informative groups. Inspect rounds.jsonl before increasing the budget."
        )
    model.save_pretrained(args.output / "adapter")

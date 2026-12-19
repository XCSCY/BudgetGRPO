"""Single-device, on-policy reference loop. No dependency on private veRL internals."""

import inspect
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
        target = self.ids[:, self.start :]
        # Avoid materializing vocabulary logits for a long shopping history on small GPUs.
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        kwargs = {}
        if "logits_to_keep" in inspect.signature(base.forward).parameters:
            kwargs["logits_to_keep"] = target.shape[1] + 1
        output = model(input_ids=self.ids, use_cache=False, **kwargs)
        logits = output.logits[:, -target.shape[1] - 1 : -1].float()
        return torch.log_softmax(logits, -1).gather(-1, target.unsqueeze(-1)).squeeze(-1)


class LocalPolicy:
    def __init__(self, model, tokenizer, context, turn_limit):
        self.model = model
        self.tokenizer = tokenizer
        self.context = context
        self.turn_limit = turn_limit
        self.turns = []
        self.generated_tokens = 0

    def _encode(self, messages, tools):
        return self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=False,
        )

    def prompt_ids(self, messages, tools):
        ids = self._encode(messages, tools)
        budget = self.context - self.turn_limit
        if ids.shape[-1] <= budget or budget < 1 or not messages or messages[-1]["role"] != "tool":
            return ids
        from shopping_grpo.environment.context import ContextBudgetError, compact_chat_messages

        # Drop old call/response pairs only. Keep the original turn tensors for replay.
        try:
            shortened, _ = compact_chat_messages(
                messages, tools, lambda m, t: self._encode(m, t).shape[-1], budget
            )
        except ContextBudgetError:
            # The newest observation alone can exceed the reserved input budget.
            return ids
        return self._encode(shortened, tools)

    @torch.no_grad()
    def complete(self, messages, tools):
        from transformers import GenerationConfig

        ids = self.prompt_ids(messages, tools).to(self.model.device)
        start = ids.shape[-1]
        limit = min(self.turn_limit, self.context - start)
        if limit <= 0:
            return {"role": "assistant", "content": ""}
        eos = self.model.generation_config.eos_token_id
        # Some Qwen checkpoints use different IDs for end-of-text and end-of-message.
        chat_eos = getattr(self.tokenizer, "eos_token_id", None)
        if chat_eos is not None:
            stops = eos if isinstance(eos, list) else [eos]
            eos = list(dict.fromkeys(i for i in [*stops, chat_eos] if i is not None))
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


@torch.no_grad()
def reference_distributions(model, turns, reference):
    """Score fixed menus with the starting adapter, before building a replay graph."""
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or reference is None or len(params) != len(reference):
        raise ValueError("KL requires a snapshot of the initial trainable parameters")
    if any(p.shape != r.shape for p, r in zip(params, reference, strict=True)):
        raise ValueError("Reference shape mismatch")
    # Only the LoRA parameters change. Reuse the frozen base and restore even
    # if a reference forward raises. No live autograd graph spans the swap.
    current = [p.detach().clone() for p in params]
    try:
        for p, initial in zip(params, reference, strict=True):
            p.copy_(initial)
        return [turn.distribution(model) for turn in turns]
    finally:
        for p, saved in zip(params, current, strict=True):
            p.copy_(saved)


def group_menus(entries):
    groups = {}
    for turn, adv, denominator in entries:
        key = (
            tuple(turn.prompt[0].tolist()),
            tuple(turn.candidates.tolist()),
            turn.temperature,
            turn.exploration,
        )
        groups.setdefault(key, []).append((turn, adv, denominator))
    return list(groups.values())


def surrogate_loss(logp, turn, adv, clip):
    ratio = torch.exp(logp - turn.old.detach())
    return -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).sum()


def replay_menu(model, entries, clip, beta, target):
    # Accumulate action gradients on identical menus before the BF16 backward.
    # Otherwise opposite advantages can round away a small reference penalty.
    probs = entries[0][0].distribution(model)
    logp = probs.clamp_min(torch.finfo(probs.dtype).tiny).log()
    policy = sum(
        surrogate_loss(logp[t.index].reshape(1), t, adv, clip) / denominator
        for t, adv, denominator in entries
    )
    if target is None:
        policy.backward()
        return None
    # Normalize in double precision to resolve small divergences of near-equal menus.
    p, q = probs.double(), target.double()
    p, q = p / p.sum(), q / q.sum()
    tiny = torch.finfo(p.dtype).tiny
    kl = (p * (p.clamp_min(tiny).log() - q.clamp_min(tiny).log())).sum()
    penalty = kl * sum(1 / denominator for _, _, denominator in entries)
    (policy + beta * penalty).backward()
    return penalty.detach()


def update(
    model,
    optimizer,
    traces,
    signals,
    epochs=2,
    clip=0.2,
    grad_norms=None,
    *,
    kl_beta=0.0,
    reference=None,
    kl_values=None,
    share_menus=False,
):
    if not 0 <= kl_beta < float("inf"):
        raise ValueError("KL coefficient must be finite and nonnegative")
    active = [i for i, s in signals.items() if s is not None]
    if not active:
        return 0
    entries = []
    for i in active:
        for turns, adv in zip(traces[i], signals[i], strict=True):
            length = sum(t.old.numel() for t in turns)
            if not length:
                raise ValueError("Cannot update from an empty action trace")
            # Equal weight per group and per rollout, independent of n and trajectory length.
            denominator = len(active) * len(signals[i]) * length
            entries.extend((t, adv, denominator) for t in turns)
    if kl_beta or share_menus:
        groups = group_menus(entries)
        targets = (
            reference_distributions(model, (g[0][0] for g in groups), reference)
            if kl_beta
            else [None] * len(groups)
        )
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        if kl_beta or share_menus:
            penalties = [
                replay_menu(model, g, clip, kl_beta, ref)
                for g, ref in zip(groups, targets, strict=True)
            ]
            if kl_beta and kl_values is not None:
                kl_values.append(torch.stack(penalties).sum().item())
        else:
            for turn, adv, denominator in entries:
                loss = surrogate_loss(turn.log_probs(model), turn, adv, clip)
                (loss / denominator).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if grad_norms is not None:
            grad_norms.append(norm.item())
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
    grad_norms = []
    steps = update(model, optimizer, traces, signals, grad_norms=grad_norms)
    return dict(
        stats.report(),
        optimizer_steps=steps,
        plan=plan,
        grad_norms=grad_norms,
        rewards={i: [r.reward if r.valid else None for r in g] for i, g in groups.items()},
        advantages=signals,
    )


def train(args, task_ids):
    import time
    from random import Random

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .core import Scheduler
    from .menu import MenuPolicy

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
    if args.adapter is not None:
        if not args.adapter.is_dir():
            raise ValueError("Expected a local adapter directory")
        model = PeftModel.from_pretrained(
            base, args.adapter, is_trainable=True, local_files_only=True
        )
    else:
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

    def make_client():
        if args.policy == "menu":
            return MenuPolicy(model, tokenizer, args.context, args.max_steps)
        return LocalPolicy(model, tokenizer, args.context, args.turn_tokens)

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
                make_client,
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

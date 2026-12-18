"""A two-example LoRA smoke test, restricted to the audited SFT training file."""

import argparse
import hashlib
import json
import time
from pathlib import Path


def read_sft(upstream, split="train"):
    from budgetgrpo.shopping import splits

    digests = {
        "train": "8c3a6ff0033f6ea672af609891e747d60652ddc17e8d3c8eacb19e9d96dd9477",
        "validation": "9525cc2fb04a1d8d38ae2db959397da908dde3fea766f580fdcf77d1239533cc",
    }
    forbidden = set().union(*splits(upstream).values())
    expected = digests[split]
    data = (upstream / f"data/sft/{split}.jsonl").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected SFT file")
    rows = [json.loads(line) for line in data.splitlines()]
    ids = {r["task_id"] for r in rows}
    if len(ids) != len(rows) or ids & forbidden:
        raise ValueError("SFT split overlaps GRPO or evaluation IDs")
    return rows


def examples(tokenizer, upstream):
    from shopping_grpo.training.sft.dataset import build_supervised_example

    rows = read_sft(upstream)
    # Short intact demonstrations bound laptop cost without cutting off the final action.
    selected = []
    for row in sorted(rows, key=lambda x: len(str(x["messages"]))):
        item = build_supervised_example(row["messages"], row["tools"], tokenizer, max_length=4608)
        if item:
            selected.append((row["task_id"], item))
        if len(selected) == 2:
            return selected
    raise RuntimeError("Not enough complete training examples")


def main():
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(17)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires CUDA and BF16")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    samples = examples(tokenizer, args.upstream)
    base, loading = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if loading.get("missing_keys") or loading.get("mismatched_keys"):
        raise RuntimeError(str(loading)[:1200])
    model = get_peft_model(
        base.to("cuda"),
        LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.0,
        ),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    report = {
        "model": type(base).__name__,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "trainable": sum(p.numel() for p in params),
        "steps": [],
    }
    for task, item in samples:
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        ids = torch.tensor([item["input_ids"]], device="cuda")
        labels = torch.tensor(item["labels"], device="cuda")
        actions = (labels != -100).nonzero(as_tuple=True)[0]
        assert actions.numel() and actions.min().item() > 0
        # Only project positions that predict an assistant token into the large vocabulary.
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=actions - 1).logits[0]
        loss = F.cross_entropy(logits.float(), labels[actions])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if norm.item() == 0 or not torch.isfinite(loss):
            raise RuntimeError("Expected a nonzero, finite learning signal")
        optimizer.step()
        torch.cuda.synchronize()
        row = dict(
            task=task,
            tokens=ids.numel(),
            supervised=actions.numel(),
            loss=loss.item(),
            grad_norm=norm.item(),
            seconds=time.monotonic() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 1024**3,
        )
        print(json.dumps(row), flush=True)
        report["steps"].append(row)
        del logits, loss
    args.output.mkdir(parents=True)
    model.save_pretrained(args.output / "adapter")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

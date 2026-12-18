"""Command-line front end, with optional GPU dependencies imported on demand."""

import argparse
import json
from pathlib import Path

from .core import MODES
from .shopping import evaluate_file, splits
from .study import paired, study


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main():
    parser = argparse.ArgumentParser(prog="budgetgrpo")
    sub = parser.add_subparsers(dest="action", required=True)
    sim = sub.add_parser("simulate", help="paired CPU scheduler ablations on synthetic streams")
    sim.add_argument("--seeds", type=positive, default=20)
    sim.add_argument("--rounds", type=positive, default=60)
    sim.add_argument("--batch", type=positive, default=8)
    sim.add_argument("--save", type=Path)
    audit = sub.add_parser("audit", help="check the frozen upstream split files")
    compare = sub.add_parser("compare", help="paired test of two upstream trajectory files")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    compare.add_argument(
        "--split", choices=["grpo/validation", "evaluation/tasks"], default="grpo/validation"
    )
    train = sub.add_parser("train", help="experimental local LoRA training on ShopSimulator")
    for command in (audit, compare, train):
        command.add_argument("--upstream", required=True, type=Path)
    train.add_argument("--model", type=Path, required=True)
    train.add_argument("--adapter", type=Path, help="continue from a local SFT LoRA directory")
    train.add_argument("--policy", choices=["free", "menu"], default="free")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--mode", choices=MODES, default="budgetgrpo")
    train.add_argument("--env-url", default="http://127.0.0.1:5700")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--batch", type=positive, default=2)
    train.add_argument(
        "--pool-size",
        type=positive,
        default=1000,
        help="seeded subset of the audited training split",
    )
    train.add_argument("--rounds", type=positive, default=2)
    train.add_argument("--max-steps", type=positive, default=35)
    train.add_argument("--context", type=positive, default=8192)
    train.add_argument("--turn-tokens", type=positive, default=256)
    args = parser.parse_args()
    if args.action == "simulate":
        report = study(args.seeds, args.rounds, args.batch)
        if args.save:
            with args.save.open("x", encoding="utf-8") as out:
                json.dump(report, out, indent=2)
                out.write("\n")
        report.pop("runs")
    else:
        ids = splits(args.upstream)
        if args.action == "audit":
            report = {name: len(values) for name, values in ids.items()}
        elif args.action == "compare":
            before, missing_a = evaluate_file(args.before, ids[args.split])
            after, missing_b = evaluate_file(args.after, ids[args.split])
            report = dict(
                paired(before, after),
                split=args.split,
                missing_before=missing_a,
                missing_after=missing_b,
                success_before=sum(before.values()) / len(before),
                success_after=sum(after.values()) / len(after),
            )
        else:
            from .policy import train as run_training

            run_training(args, ids["grpo/train"])
            return
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

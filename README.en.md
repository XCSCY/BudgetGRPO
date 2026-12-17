# BudgetGRPO

[中文](README.md) · [Method](docs/method.md) · [Experiment records](synthetic.json) · [GPU pilot](docs/run.md)

How many attempts should a shopping agent spend on each task? BudgetGRPO selects tasks from prior feedback and distributes a fixed number of rollout slots across them. It includes a standard-library simulator, a single-device PyTorch reference trainer and a separate ShopSimulator adapter.

## Reproduce the CPU experiment

```bash
python -m budgetgrpo simulate --seeds 20 --rounds 60 --batch 8
python -m unittest discover -s tests -v
```

Use Python 3.10 or newer from the repository root. The simulator requires no third-party packages. Optional tests skip when their dependencies are unavailable.

| Strategy | Informative groups | Groups per million simulated output tokens |
|---|---:|---:|
| Uniform, four attempts | 36.42% | 111.10 |
| Adaptive selection | 46.06% | 141.99 |
| Adaptive allocation | 38.64% | 118.16 |
| Both | 47.20% | 148.49 |

These are **synthetic, stationary-policy** measurements over 20 paired seeds and 1,920 attempts per arm per seed. The paired difference between the combined and fixed arms was +37.39 groups per million simulated output tokens, with a bootstrap 95% interval of [33.20, 41.93]. An informative group has valid feedback for every attempt and a nonconstant reward. Real shopping accuracy, GPU costs and training gains remain unmeasured.

## Integration

The reference trainer uses independent variable-size groups and replays only generated action tokens for the loss. It relies on a separate installation of [shopping-grpo-longhorizon](https://github.com/YYHDBL/shopping-grpo-longhorizon/tree/4ed73020e1d7d07eb93e7375a4606b0901d3cded) and its [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator) integration. No upstream sources, shopping data or weights are bundled. Check permissions for the external assets before use.

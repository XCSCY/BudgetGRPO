# BudgetGRPO

[中文](README.md) · [One-page brief (Chinese)](docs/BudgetGRPO.pdf) · [Offline dashboard (Chinese, download and open locally)](docs/overview.html) · [Method](docs/method.md) · [Training guide](docs/run.md) · [Cloud experiment](docs/cloud-scale.md) · [Held-out study](docs/results.md)

How many times should a shopping agent try each task? BudgetGRPO selects tasks from reward history and generation cost, then allocates 2–8 attempts per task within a fixed rollout budget. A group provides a relative learning signal when all rewards are valid and at least two differ.

The project uses the [Shopping-GRPO task interface](https://github.com/YYHDBL/shopping-grpo-longhorizon/tree/4ed73020e1d7d07eb93e7375a4606b0901d3cded) and ShopSimulator. This repository implements adaptive scheduling, task-weighted policy updates and paired evaluation for Qwen3.5-2B.

## What changed on ShopSimulator?

**Stratified sampling produced more informative groups across all three seeds. Purchase success varied by seed.** Both arms used the same scheduler and frozen search policy.

| Experiment | Independent | Stratified | Difference |
|---|---:|---:|---:|
| Six blocks · 5e-5 informative groups | 334/432 | 366/432 | +32 |
| Six blocks · 5e-5 training time | 4,428 s | 4,861 s | +9.8% |
| Six blocks · 5e-5 validation success | 50.67% | 55.33% | +4.67 pp |
| Six blocks · 1e-5 informative groups | 345/432 | 364/432 | +19 |
| Six blocks · 1e-5 validation success | 54.00% | 54.00% | 0 pp |
| Earlier last-block study · 200 held-out tasks | 57.67% | 57.67% | 0 pp |

**Lower learning rate.** Independent sampling recovered from 18/50 to 27/50 on seed 43. Of 19 likely early stops at the higher rate, five became correct purchases and five became wrong purchases. Both arms averaged 54%, matching the starting policy on the same 50 validation tasks. [Study](docs/lr-study.md) · [Paired results](docs/lr-comparison.json)

**Six-block LoRA validation at 5e-5.** Qwen3.5-2B used 1,728 training rollouts per arm on one RTX 4090. Both arms produced about 271 informative groups per hour. Stratification gained 1.33 percentage points over the 54.00% SFT baseline, with a task-paired 95% interval of −5.33 to +8.00 points.

| Successes out of 50 | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| SFT | 27 | 27 | 27 |
| Independent | 29 | 18 | 29 |
| Stratified | 29 | 27 | 27 |

The independent arm regressed on seed 43. Excluding that seed reverses the comparison to −2 points. We retain all seeds in the main estimate and keep stratification optional. [Per-seed results](docs/cloud-scale.json) · [Paired estimates and timing](docs/cloud-scale-audit.json)

**Earlier held-out study.** Six different last-block adapters were frozen under a [paired protocol](docs/evaluation.md). Each arm succeeded in 346 of 600 evaluations on Final-200 Clean. The paired 95% interval for the difference was −1.17 to +1.17 points. The six-block models did not use this split. [Held-out results](docs/heldout-review.json) · [Held-out dashboard](docs/results.html)

## How sensitive are the results to the baseline?

On [168 supplementary tasks](docs/supplement.md), stratified sampling with KL scored 75.79%, compared with 72.42% without KL and 75.00% for SFT. Seed 43 gained 23 successes while seeds 42 and 44 lost two and four. The task-paired 95% interval against SFT was −2.38 to +4.17 percentage points. These tasks were selected for successful teacher demonstrations and are reported separately from the original held-out study.

The [exploratory KL study](docs/decision-study.md) found five additional stratified successes on seed 43. In the [replication](docs/kl-replication.md), seed 42 tied and seed 44 gained two successes. Across these two seeds, stratified success rose from 54% to 56% with a paired 95% interval of −2 to +6 percentage points. Training time increased by 9.6%. KL remains off by default.

## Implementation

The [scheduler](budgetgrpo/core.py) commits to a budget before rollout. The [PyTorch update](budgetgrpo/policy.py) weights tasks equally and scores generated actions. The [shopping integration](budgetgrpo/shopping.py) checks split identities, and the [paired analysis](budgetgrpo/study.py) resamples whole tasks.

Earlier experiments cover [menu supervision](docs/menu-sft.md), [frozen search](docs/staged-grpo.md), [stratification](docs/stratified.md) and the [single-seed GPU pilot](docs/cloud-pilot.md).

## Reproduce the synthetic CPU experiment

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

These are **synthetic, stationary-policy** measurements over 20 paired seeds and 1,920 attempts per arm per seed. The paired difference between the combined and fixed arms was +37.39 groups per million simulated output tokens, with a bootstrap 95% interval of [33.20, 41.93]. An informative group has valid feedback for every attempt and a nonconstant reward. This simulation measures the availability of training signals only.

## Integration

The reference trainer uses independent variable-size groups and replays only generated action tokens for the loss. It relies on a separate installation of [shopping-grpo-longhorizon](https://github.com/YYHDBL/shopping-grpo-longhorizon/tree/4ed73020e1d7d07eb93e7375a4606b0901d3cded) and its [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator) integration. No upstream sources, shopping data or weights are bundled. Check permissions for the external assets before use.

# BudgetGRPO

[中文](README.md) · [Method](docs/method.md) · [Synthetic results](synthetic.json) · [GPU pilot](docs/pilot.md) · [Multi-seed results](docs/multiseed-results.json)

How many attempts should a shopping agent spend on each task? BudgetGRPO selects tasks from prior feedback and distributes a fixed number of rollout slots across them. It includes a standard-library simulator, a single-device PyTorch reference trainer and a separate ShopSimulator adapter.

## Stratified sampling within a task

For each decision, we split the unit interval into equal strata and randomly assign one draw from each stratum to a rollout. Task selection and budget rules stay the same. Each arm used 288 training rollouts over three seeds.

| Sampling | Groups with one unique path | Informative groups | Successes by seed | Mean success rate |
|---|---:|---:|---|---:|
| Independent | 10/72 | 55/72 | 26, 26, 27 | 52.67% |
| Stratified | 5/72 | 58/72 | 26, 28, 28 | 54.67% |

The stratified arm solved one additional task per run on average. All runs used the same 50 validation tasks. Each seed's paired 95% interval for the success rate difference includes zero. Stratification remains optional. See the [experiment](docs/stratified.md) and [paired results](docs/stratified-results.json).

## GRPO with frozen search

The original model selects a search query greedily. A tuned adapter handles subsequent actions and receives all GRPO gradients. Three seeds and four arms used 1,152 training rollouts plus 144 shared warmup rollouts. Each run used the same 50 validation tasks.

| Policy | Successes by seed (42, 43, 44) | Mean success rate | Mean reward |
|---|---|---:|---:|
| Before GRPO | 26, 26, 26 | 52.00% | 0.4167 |
| Fixed | 28, 25, 27 | 53.33% | 0.4305 |
| Adaptive selection | 26, 26, 27 | 52.67% | 0.4145 |
| Adaptive allocation | 28, 25, 27 | 53.33% | 0.4305 |
| BudgetGRPO | 26, 26, 27 | 52.67% | 0.4078 |

**The combined strategy showed no clear advantage over fixed sampling.** It avoided invalid groups but produced more constant-reward groups, leaving 55 informative groups versus 59 for fixed sampling. See the [experiment design](docs/staged-grpo.md) and [paired results](docs/staged-grpo-results.json).

## Menu supervision and search control

After training on 64 additional demonstrations, the selected adapter matched 59/68 held-out menu actions, up from 52/68. Full-task success fell by one task. We observed different search queries on 22 tasks and added an exploratory run that used the original adapter for search only.

| Policy | Strict successes | Rate | Mean reward |
|---|---:|---:|---:|
| Original SFT | 22/50 | 44% | 0.3251 |
| Tuned throughout | 21/50 | 42% | 0.2843 |
| Original search, tuned downstream actions | 26/50 | 52% | 0.4167 |

**The 52% result is exploratory.** Against the original SFT policy, seven tasks improved and three regressed. The paired 95% bootstrap interval spans −4 to +20 percentage points. This follow-up reused the same validation tasks. See the [training results](docs/menu-sft-results.json) and [search comparison](docs/search-control-results.json).

## Earlier single-model experiments with Qwen3.5-2B on ShopSimulator

**BudgetGRPO produced two more informative groups than fixed sampling. Strict purchase success stayed at 44%.** Across three seeds, the four arms used 1,152 training rollouts on CPU and 144 shared warmup rollouts. Each run updated last-block LoRA weights from the same two-example SFT adapter. The policy selected from visible menu actions and used greedy decoding for validation.

| Arm | Rollouts | Informative groups | Informative rate | Uneven rounds | Successes per run |
|---|---:|---:|---:|---:|---:|
| fixed | 288 | 63/72 | 87.50% | 0/12 | 22/50 |
| sampling | 288 | 65/72 | 90.28% | 0/12 | 22/50 |
| allocation | 288 | 64/72 | 88.89% | 2/12 | 22/50 |
| budgetgrpo | 288 | 65/72 | 90.28% | 1/12 | 22/50 |

Adaptive selection alone matched the combined strategy's informative group count. All 12 runs changed weights, yet every validation task kept its original reward. The [multi-seed study](docs/multiseed.md) used the same 50 validation tasks throughout. The 200-task test set was held out.

The earlier [single-GPU pilot](docs/pilot.md) used a six-task training pool on an RTX 5070 Ti Laptop GPU. Every arm allocated four attempts per task. Mean reward fell from 0.317119 to 0.307181. We compare each experiment with its own device-specific baseline.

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

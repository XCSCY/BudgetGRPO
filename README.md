# BudgetGRPO

**固定每轮轨迹总数，让购物 Agent 把更多尝试用在有学习信号的任务上。**

[English](README.en.md) · [实验设计与公式](docs/method.md) · [单卡复现](docs/pilot.md) · [实测汇总](docs/pilot-results.json) · [20 个种子的模拟结果](synthetic.json)

GRPO 需要同一道题的多个回答产生奖励差异。当一组轨迹全部得到相同奖励时，组内标准化无法提供相对偏好。BudgetGRPO 在生成前用历史反馈选题，再分配每道题的尝试次数。

## Qwen3.5-2B 在 ShopSimulator 上的四组对照

**本次训练完成了参数更新，未观察到购物成功率提升。** 单张 RTX 5070 Ti Laptop GPU 上，四组从同一个两条示范训练出的 SFT 适配器出发，各采样 24 条训练轨迹，只更新最后一层的 LoRA。模型从页面可见的候选动作中选择，验证时取概率最大的选项。

| 策略 | 训练覆盖题数 | 有效组 | 优化步数 | 验证集严格成功 | 平均奖励 |
|---|---:|---:|---:|---:|---:|
| SFT 起点 | — | — | — | 22/50 | 0.317119 |
| fixed | 4 | 5/6 | 6 | 22/50 | 0.307181 |
| sampling | 3 | 5/6 | 6 | 22/50 | 0.307181 |
| allocation | 4 | 5/6 | 6 | 22/50 | 0.307181 |
| budgetgrpo | 3 | 5/6 | 6 | 22/50 | 0.307181 |

50 题的成功与失败逐题一致，四组均有同一道题的奖励下降。动态分配在每轮都给两题各 4 次机会，最终只有两种不同的权重。单个种子、6 题训练池的结果尚无法回答动态分配能否改善泛化。详见[逐轮数据](docs/pilot-results.json)和[实验分析](docs/pilot.md)。未运行 200 题盲测。

## 30 秒复现 CPU 合成实验

Python 3.10+，在仓库根目录运行。模拟器无需模型、密钥或商品数据。

```bash
python -m budgetgrpo simulate --seeds 20 --rounds 60 --batch 8
python -m unittest discover -s tests -v
```

每个种子下，四组实验共享相同的任务随机流。每组 60 轮，每轮 8 道题、32 条轨迹，共 1,920 条轨迹。每个任务的单次成功概率固定，模型不会学习。有效组要求整组反馈有效，且存在超过容差的奖励差异。

| 策略 | 选题 | 每题轨迹数 | 有效组占比 | 每百万模拟生成 token 的有效组 |
|---|---|---:|---:|---:|
| fixed | 均匀 | 4 | 36.42% | 111.10 |
| sampling | 自适应 | 4 | 46.06% | 141.99 |
| allocation | 均匀 | 2–8 | 38.64% | 118.16 |
| **budgetgrpo** | **自适应** | **2–8** | **47.20%** | **148.49** |

组合策略相对固定基线平均增加 **37.39 个有效组 / 百万模拟生成 token**，按种子配对的 bootstrap 95% 区间为 **[33.20, 41.93]**。本场景的大部分增益来自选题。不同策略选中的题目不同，采样成功率不能用于衡量模型的泛化能力。

## 一轮如何工作

```mermaid
flowchart LR
    A[历史奖励与生成长度] --> B[无放回选 B 道题]
    B --> C[每题先分 2 次]
    C --> D[逐对分配剩余 2B 次]
    D --> E[冻结计划并采集轨迹]
    E --> F{整组有效且奖励有差异}
    F -->|是| G[组内优势与动作 token 更新]
    F -->|否| H[记录无效原因]
    E --> A
```

- [调度器](budgetgrpo/core.py)结合奖励分布、历史成功率和生成成本，每轮严格分配 4B 条轨迹。随机探索概率默认为 15%。
- [策略更新](budgetgrpo/policy.py)按任务等权，组内按轨迹等权，轨迹内按生成 token 等权。多次尝试不会直接放大一道题的损失权重。
- [购物适配器](budgetgrpo/shopping.py)检查训练、验证、盲测文件哈希与交集。只有完整、有效的 Reward v3 金标购买才计入严格成功。
- [配对评估](budgetgrpo/study.py)按任务对齐两份结果，报告改善、回退、成功率差、置信区间和双侧精确 McNemar 检验。缺失题保留在分母中。

## 连接实际环境

```bash
python -m budgetgrpo audit --upstream /path/to/shopping-grpo-longhorizon
python -m budgetgrpo compare before.jsonl after.jsonl --upstream /path/to/shopping-grpo-longhorizon
python -m budgetgrpo train --help
```

默认对比使用 50 道验证题。请先阅读[训练与评估指南](docs/run.md)，确认本地模型、环境服务与数据使用权限。直接运行模拟器不会启动训练。

## 来源与边界

独立实现的调度、策略更新与对照实验，接口参考 [YYHDBL/shopping-grpo-longhorizon @ 4ed7302](https://github.com/YYHDBL/shopping-grpo-longhorizon/tree/4ed73020e1d7d07eb93e7375a4606b0901d3cded)，购物环境来自 [ShopAgent-Team/ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator)。感谢上游作者。此仓库不分发上游代码、商品数据、提示词、模型权重或历史成绩。使用外部依赖时请确认各自的许可条件。

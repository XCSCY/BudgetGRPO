# BudgetGRPO

**购物 Agent 在同一题上该尝试几次？** BudgetGRPO 根据历史奖励与生成成本选择任务，在固定的轨迹总数下为每题分配 2–8 次尝试。项目用 Qwen3.5-2B 和 ShopSimulator 分别检验训练信号是否增加、购物成功率是否提高。

[English](README.en.md) · [算法与公式](docs/method.md) · [训练指南](docs/run.md) · [云端对照](docs/cloud-scale.md) · [盲测报告](docs/results.md)

## 主要结果

**分层采样增加了有效训练组，购物成功率的提升仍不稳定。** 有效组要求同一任务的反馈全部有效且奖励存在差异，这样 GRPO 才能计算相对偏好。

| 实验 | 独立采样 | 分层采样 | 变化 |
|---|---:|---:|---:|
| 六层 LoRA · 5e-5 有效组 | 334/432 | 366/432 | +32 组 |
| 六层 LoRA · 5e-5 训练耗时 | 4,428 秒 | 4,861 秒 | +9.8% |
| 六层 LoRA · 5e-5 验证成功率 | 50.67% | 55.33% | +4.67 个百分点 |
| 六层 LoRA · 1e-5 有效组 | 345/432 | 364/432 | +19 组 |
| 六层 LoRA · 1e-5 验证成功率 | 54.00% | 54.00% | 0 个百分点 |
| 早期末层 LoRA · 200 题盲测成功率 | 57.67% | 57.67% | 0 个百分点 |

**168 题补充评测**　固定三对分层采样模型后，加入 KL 的平均成功率从 72.42% 提高到 75.79%。种子 43 多成功 23 题，42 和 44 分别少成功 2 题和 4 题。相对 SFT 的 75.00%，差值的配对 95% 区间为 −2.38 至 +4.17 个百分点。这批题经过教师成功筛选，与早期盲测分开报告。[冻结方案与完整结果](docs/supplement.md)

**50 题 KL 复现实验**　分层采样加入 KL 后，探索种子 43 多成功 5 题。随后种子 42 持平，44 多成功 2 题。两个新种子的平均成功率从 54% 到 56%，差值的配对 95% 区间为 −2 至 +6 个百分点，训练耗时增加约 9.6%。保留默认系数 0。[复现结果与逐题分析](docs/kl-replication.md)

**降低学习率后**　独立采样在种子 43 上从 18/50 回升到 27/50。之前疑似过早放弃的 19 题中，5 题买对、5 题错购。两组平均成功率都与 SFT 起点持平。[学习率对照与失败分析](docs/lr-study.md)

**六层 LoRA 验证（5e-5）**　在单张 RTX 4090 上，两组各用 1,728 条训练轨迹。分层采样在三个种子上分别多得到 15、11、6 个有效组，每小时两组均约 271 个。相对 54.00% 的 SFT 起点，分层采样多 1.33 个百分点，按题配对的 95% 区间为 −5.33 至 +8.00 个百分点。

| 固定的 50 道验证题 | 种子 42 | 种子 43 | 种子 44 |
|---|---:|---:|---:|
| SFT 起点 | 27 | 27 | 27 |
| 独立采样 | 29 | 18 | 29 |
| 分层采样 | 29 | 27 | 27 |

独立采样在种子 43 上退步，拉大了两组差距。只看另外两个种子时，分层采样反而低 2 个百分点。主结果保留全部种子，分层采样仍为可选项。[运行与敏感性分析](docs/cloud-scale.md) · [逐种子数据](docs/cloud-scale.json) · [配对区间与耗时](docs/cloud-scale-audit.json)

**早期末层 LoRA 盲测**　另一批六份模型在[冻结协议](docs/evaluation.md)后完成 Final-200 Clean 一次性评测。两组均成功 346/600 次，差值的 95% 区间为 −1.17 至 +1.17 个百分点。六层模型仅参加了验证，未再使用盲测集。[盲测数据](docs/heldout-review.json) · [离线交互看板](docs/results.html)（下载后用浏览器打开）

## 从这里开始

在仓库根目录使用 Python 3.10+。合成实验只需标准库，未安装可选依赖时，相关测试会跳过。

```bash
python -m budgetgrpo simulate --seeds 20 --rounds 60 --batch 8
python -m unittest discover -s tests -v
```

运行第一条命令可以对照[合成实验汇总](synthetic.json)。第二条命令会检查调度预算、策略行为和已发布的结果汇总。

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

## 实验索引

| 研究问题 | 实验记录 |
|---|---|
| 减少过早放弃后买对了吗？ | [50 题配对回放、KL 对照结果与补充评测清单](docs/decision-study.md) |
| 调度规则如何影响采样？ | [单卡试跑](docs/pilot.md) · [四种策略消融](docs/multiseed.md) |
| 微调后搜索词为什么会改变？ | [菜单监督微调](docs/menu-sft.md) · [冻结搜索](docs/staged-grpo.md) |
| 怎样减少完全重复的动作路径？ | [分层采样](docs/stratified.md) · [早期验证复核](docs/validation-review.json) |
| 扩大更新范围后表现如何？ | [六层试跑](docs/cloud-pilot.md) · [三种子对照](docs/cloud-scale.md) |

## 来源与边界

独立实现的调度、策略更新与对照实验，接口参考 [YYHDBL/shopping-grpo-longhorizon @ 4ed7302](https://github.com/YYHDBL/shopping-grpo-longhorizon/tree/4ed73020e1d7d07eb93e7375a4606b0901d3cded)，购物环境来自 [ShopAgent-Team/ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator)。感谢上游作者。此仓库不分发上游代码、商品数据、提示词、模型权重或历史成绩。使用外部依赖时请确认各自的许可条件。

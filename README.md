# BudgetGRPO

**购物智能体在同一道题上该试几次？** 同组轨迹的奖励完全相同时，GRPO 学不到哪条路径更好。BudgetGRPO 用历史奖励和生成成本选题，在总轨迹数固定的前提下，为每题分配 2–8 次尝试。

[一页项目介绍](docs/BudgetGRPO.pdf) · [离线交互看板](docs/overview.html)（点 Download raw file 后用浏览器打开） · [算法与公式](docs/method.md) · [训练指南](docs/run.md) · [English](README.en.md)

## 项目实现

项目沿用 [Shopping-GRPO](https://github.com/YYHDBL/shopping-grpo-longhorizon/tree/4ed73020e1d7d07eb93e7375a4606b0901d3cded) 的任务接口，接入 ShopSimulator 购物环境。这个仓库实现了三部分。

- **预算调度**　[调度器](budgetgrpo/core.py)按追加两条轨迹的预期收益分配预算。例如一轮选 6 题，24 条轨迹可以分成 `4、2、6、4、4、4`。
- **策略训练**　冻结搜索模型，对商品动作做分层采样，用 [PyTorch 按任务等权更新](budgetgrpo/policy.py) Qwen3.5-2B 的 LoRA 参数。可选 KL 约束限制策略偏移。
- **配对评估**　[按题对齐结果](budgetgrpo/study.py)，分别统计新买对和不再买对的题数。固定种子，按整题重采样计算区间，避免把重复评测计为独立题目。

## 实验结论

**相同轨迹预算下，分层采样增加了有效训练组。每小时产出基本持平，购物成功率的变化依赖种子和对照组。** 有效组要求所有反馈有效且奖励有差异。严格成功要求终局有效且买到目标商品。

| 问题 | 对照结果 | 如何解读 |
|---|---|---|
| [同样的轨迹数能得到更多有效组吗？](docs/cloud-scale.md) | 独立采样 334/432，分层采样 366/432 | 单卡 RTX 4090，每组 1,728 条轨迹。耗时增加 9.8%，两组每小时均约 271 个有效组 |
| [早期模型盲测有提升吗？](docs/results.md) | 独立与分层均为 346/600（57.67%） | 末层 LoRA，200 题 × 3 个种子。差值的 95% 区间为 −1.17 至 +1.17 个百分点 |
| [KL 的效果能复现吗？](docs/kl-replication.md) | 50 题验证，不加 KL 54%，加 KL 56% | 六层 LoRA，两个复现种子分别持平、净增 2 题 |
| [换成 SFT 起点作对照呢？](docs/supplement.md) | 168 题补充评测，不加 KL 72.42%，加 KL 75.79%，SFT 75.00% | 加 KL 相对 SFT 高 0.79 个百分点，95% 区间为 −2.38 至 +4.17 个百分点 |

168 题经过教师成功筛选。加 KL 相对不加 KL 的净增题数在种子 42、43、44 上分别为 **−2、+23、−4**，收益集中在种子 43。现有证据不足以支持稳定超越 SFT，分层采样和 KL 仍为可选项。不同题集的成功率不能直接相减。

<details>
<summary>展开查看学习率、逐种子结果和早期盲测协议</summary>

| 采样实验 | 独立采样 | 分层采样 | 变化 |
|---|---:|---:|---:|
| 六层 LoRA · 5e-5 有效组 | 334/432 | 366/432 | +32 组 |
| 六层 LoRA · 5e-5 训练耗时 | 4,428 秒 | 4,861 秒 | +9.8% |
| 六层 LoRA · 5e-5 验证成功率 | 50.67% | 55.33% | +4.67 个百分点 |
| 六层 LoRA · 1e-5 有效组 | 345/432 | 364/432 | +19 组 |
| 六层 LoRA · 1e-5 验证成功率 | 54.00% | 54.00% | 0 个百分点 |
| 早期末层 LoRA · 200 题盲测成功率 | 57.67% | 57.67% | 0 个百分点 |

**降低学习率后**　独立采样在种子 43 上从 18/50 回升到 27/50。之前疑似过早放弃的 19 题中，5 题买对、5 题错购。两组平均成功率都与 SFT 起点持平。[学习率对照与失败分析](docs/lr-study.md)

**六层 LoRA 验证（5e-5）**　在单张 RTX 4090 上，两组各用 1,728 条训练轨迹。分层采样在三个种子上分别多得到 15、11、6 个有效组，每小时两组均约 271 个。相对 54.00% 的 SFT 起点，分层采样多 1.33 个百分点，按题配对的 95% 区间为 −5.33 至 +8.00 个百分点。

| 固定的 50 道验证题 | 种子 42 | 种子 43 | 种子 44 |
|---|---:|---:|---:|
| SFT 起点 | 27 | 27 | 27 |
| 独立采样 | 29 | 18 | 29 |
| 分层采样 | 29 | 27 | 27 |

独立采样在种子 43 上退步，拉大了两组差距。只看另外两个种子时，分层采样反而低 2 个百分点。主结果保留全部种子，分层采样仍为可选项。[运行与敏感性分析](docs/cloud-scale.md) · [逐种子数据](docs/cloud-scale.json) · [配对区间与耗时](docs/cloud-scale-audit.json)

**早期末层 LoRA 盲测**　另一批六份模型在[冻结协议](docs/evaluation.md)后完成 Final-200 Clean 一次性评测。两组均成功 346/600 次，差值的 95% 区间为 −1.17 至 +1.17 个百分点。后续六层模型未使用该盲测集。[盲测数据](docs/heldout-review.json) · [离线交互看板](docs/results.html)（下载后用浏览器打开）

</details>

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

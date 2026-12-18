# 六层 LoRA 训练扩大到三个种子

**分层采样在三个种子上都增加了有效训练组，但只在一个种子上比独立采样多完成了购物任务。** 相对起点，分层采样的平均成功率从 54.00% 到 55.33%，平均奖励从 0.4358 到 0.4317。重复使用的 50 道验证题还不足以确认泛化收益。

[逐种子汇总](cloud-scale.json) · [配对分析和资源统计](cloud-scale-audit.json) · [小规模试跑](cloud-pilot.md) · [早期末层模型的 200 题盲测](results.md)

## 成功率差距来自哪里

| 训练种子 | 微调起点 | 独立采样 | 分层采样 | 分层相对独立的胜 / 负 | 分层减独立 |
|---|---:|---:|---:|---:|---:|
| 42 | 27/50 | 29/50 | 29/50 | 0 / 0 | 0 个百分点 |
| 43 | 27/50 | 18/50 | 27/50 | 10 / 1 | +18 个百分点 |
| 44 | 27/50 | 29/50 | 27/50 | 2 / 4 | −4 个百分点 |
| 平均成功率 | 54.00% | 50.67% | 55.33% | | +4.67 个百分点 |

每行在相同任务上配对。分层成功、独立失败记为胜，反过来记为负。种子 43 上，独立采样相对起点新成功 4 题、丢掉 13 题，分层采样则新成功 3 题、丢掉 3 题。该种子的组间差距来自独立采样的净回退。三个种子中每次都重新抽取训练池，现有实验无法单独确定训练池、采样随机性和参数更新各自的影响。

| 配对比较 | 平均严格成功率差 | 按题重采样的 95% 区间 |
|---|---:|---:|
| 分层减独立 | +4.67 个百分点 | 0.00 至 +9.33 个百分点 |
| 分层减起点 | +1.33 个百分点 | −5.33 至 +8.00 个百分点 |
| 独立减起点 | −3.33 个百分点 | −10.67 至 +3.33 个百分点 |

同一道题在三个种子下重复出现。按原始验证集顺序，先对每题取三个种子的成功标记差值均值，再用 [bootstrap](../budgetgrpo/study.py) 按题有放回抽样 2,000 次，随机种子 2026。区间只描述这三个固定种子下的题目抽样波动。三个区间均含零。此前 57.67% 的盲测结果属于另一批模型，未将本轮模型送入该评测集。

## 固定轨迹数与固定时间的区别

| 三个种子合计 | 独立采样 | 分层采样 |
|---|---:|---:|
| 训练轨迹 | 1,728 | 1,728 |
| 有效训练组 | 334/432（77.31%） | 366/432（84.72%） |
| 奖励恒定组 | 91 | 62 |
| 含无效反馈的组 | 7 | 4 |
| 动作路径完全相同的组 | 47 | 38 |
| 非均分轮次 | 33/72 | 30/72 |
| 优化器更新 | 144 | 144 |
| 训练轮次累计耗时 | 4,428 秒 | 4,861 秒 |
| 每小时有效组数 | 271.5 | 271.1 |
| PyTorch 峰值分配显存 | 8.87 GiB | 8.87 GiB |
| 验证集平均有效奖励 | 0.3889 | 0.4317 |

奖励有差异且反馈全部有效的组可提供相对偏好。前三类互斥，路径重复是另一个统计维度。按种子顺序，分层采样多得到 15、11、6 个有效组，共增加 9.6%。同时训练耗时增加 9.8%。用有效组数除以训练轮次累计时间，两种策略的吞吐量接近。计时排除环境准备、模型加载、共享预采样和验证。每次先跑独立采样再跑分层采样，未随机化顺序，不能把全部时间差归因于采样算法。

## 实验与复核

在与[云端试跑](cloud-pilot.md)相同的 RTX 4090 环境上，使用 Qwen3.5-2B、BF16、2,048 上下文、最多 8 步。CPU 运行冻结的贪心搜索策略。每份下游模型从同一菜单 SFT 适配器重新开始，更新第 3、7、11、15、19、23 层的 Q、V 投影 LoRA，共 417,792 个可训练参数。相较试跑，池大小从 12 增至 100，轮数从 2 增至 24，学习率从 1e-5 调到 5e-5，多项设置同时改变。

每个种子从 1,000 个训练任务中抽取 100 个，三个池合并去重后有 270 个任务。两组共享每题 4 次预采样与首轮计划，随后根据各自反馈分配每轮 6 题、24 条轨迹的预算。每个种子分别用起点和两个最终模型贪心验证。每次交互都独立重置模拟器。

- 完整运行包括 1,200 次共享预采样、3,456 次训练和 450 次验证，共 5,106 次交互。每个种子核验 1,702 次搜索及 150 个不同任务。
- 种子 43 首次预采样时，一条跨行搜索词使模拟器停留在首页。复现后仅把发送的查询参数合并成一行，候选文字和顺序保持不变。种子 42 用[原代码](https://github.com/XCSCY/BudgetGRPO/tree/10315e9acd08b9fc8cef28091acf3a60131f5487)，未触发跨行查询，保留核验后的结果。种子 43 从预采样开始重跑，和 44 都用[修复版](https://github.com/XCSCY/BudgetGRPO/tree/6f03a951e598a4bc91c903d25b97586d22e24aba)。中断前约 220 次交互与 3 次诊断未计入完整运行，未用中断数据训练。
- 六份适配器分别核验 SHA-256、张量形状和有限性。相对起点，每份都有 24 个 LoRA 矩阵改变。三次起点验证记录逐题一致。用本地记录重新生成的汇总与云端文件逐字节相同。公开文件仅含汇总统计、配置和摘要。

## 如何复现

按[分层实验](stratified.md)准备模型、两个起始适配器及本地 ShopSimulator。在修复版仓库根目录运行以下命令，每个种子使用新进程。若要逐版本复核，请用上文指定的历史版本单独运行种子 42。不同硬件或软件版本可能产生不同轨迹。

```bash
set -e
export UPSTREAM
export PYTHONPATH="$UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
mkdir -p outputs/cloud-scale
for seed in 42 43 44; do
  python -m budgetgrpo.experiment --upstream "$UPSTREAM" --model "$MODEL" \
    --search-adapter outputs/sft/adapter --adapter outputs/menu-sft-64/adapter \
    --output "outputs/cloud-scale/seed-$seed" --device cuda --stratified-study \
    --seed "$seed" --pool-size 100 --batch 6 --rounds 24 --lr 0.00005
done
python -m budgetgrpo.report --upstream "$UPSTREAM" --run outputs/cloud-scale \
  --seeds 42 43 44 --output outputs/cloud-scale.json
```

运行以下代码从本地验证记录复算两个训练组的配对差值和区间。只读取验证记录，无需再次调用模型。

```python
import os
from pathlib import Path
from budgetgrpo.acceptance import summarize
from budgetgrpo.report import read
from budgetgrpo.shopping import splits

ids = splits(Path(os.environ["UPSTREAM"]))["grpo/validation"]
run = Path("outputs/cloud-scale")
rows = {
    f"seed-{seed}/{arm}": read(run / f"seed-{seed}" / arm / "validation.json")
    for seed in (42, 43, 44)
    for arm in ("budgetgrpo", "stratified")
}
result = summarize(ids, rows)
print(result["success_rate"], result["delta"], result["task_bootstrap_ci95"])
```

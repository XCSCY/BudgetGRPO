# 冻结模型后的配对评测协议

在查看 200 道保留题的模型表现前，固定[评测代码](../budgetgrpo/acceptance.py)、[模型与数据清单](evaluation-lock.json)和以下分析方法。问题是，在相同训练预算和固定搜索模型下，组内分层采样训练出的策略能否提高购物严格成功率。对照为独立采样版 BudgetGRPO。两组训练设置见[分层实验](stratified.md)。

## 先验证，再评测

1. 核验 Qwen3.5-2B、本地分词器、固定搜索适配器、两组各三个下游适配器、包版本及项目 Python 源码。检查 SFT 和 GRPO 训练与验证文件、保留题的摘要及任务 ID 交集。清单不覆盖操作系统和外部模拟器的全部运行状态。
2. 用相同推理程序回放 50 道验证题。六份记录须与训练后保存的验证记录逐题一致，包括成功标记、有效性、奖励和生成计数。验证题已多次用于分析，只用于核对流程。
3. 在获得授权后，对 200 道保留题执行一次完整评测。每题按种子 42、43、44 的顺序分别运行独立采样组和分层组，共 1,200 次独立重置的交互。保留全部种子，禁止按结果挑选模型、修改阈值、调参或重复选优。

推理使用 CPU、6 线程、BF16、2,048 上下文和最多 8 步。两组都按页面候选贪心决策，分层采样只用于训练。每题检查六次搜索词一致。先核验所有非末层 LoRA 权重相同，再切换最后一层的四个矩阵。评测期间关闭梯度。

## 主指标与统计单位

以完整有效的 Reward v3 金标购买为成功。未完成或无效的终局计失败，分母保留全部任务。连接或释放失败、缺题、重复题、权重不一致都会中止评测，不发布部分结果。

对每题先计算三个种子下的成功标记之差（分层减独立），取三者均值，再跨题平均。以题为单位有放回抽样 2,000 次，固定随机种子 2026，报告百分位 95% 区间。每次抽中一道题时同时保留该题六次观测。区间描述这三个固定种子下的题目抽样不确定性，未覆盖重新训练的全部波动。

逐种子列出成功数、由失败变成功及相反方向的题数、双侧精确 McNemar 检验。有效奖励均值仅为辅助指标。主区间包含零时，不宣称成功率有明确提升。结论仅覆盖本实验的候选动作、模型、模拟器及任务分布。

## 本地核验

原始清单固定了 Python 源文件的 SHA-256。复核历史盲测时，请使用[冻结时的代码](https://github.com/XCSCY/BudgetGRPO/tree/fcabfc935de2f5e2b0b73d24f4b063cd2731afaa)。后续云端训练修正了 `menu.py` 中跨行搜索词的发送格式，当前版本无法通过旧清单的源码核验。请保留原清单，无需重新推理 200 道保留题。

仓库只发布摘要。原始权重和逐题记录留在本地。新训练产生的文件可能有不同哈希，需独立保存自己的清单。先按[训练步骤](stratified.md)生成每个种子的 `settings.json`、各组的 `adapter/` 和 `validation.json`。在训练结束时，另行核验并记录各组的权重摘要。以下命令仅适用于新训练，不覆盖旧凭据。

```bash
python - <<'PY'
import json
from pathlib import Path
from budgetgrpo.acceptance import ARMS, SEEDS, digest

for seed in SEEDS:
    folder = Path("outputs/stratified-pair") / f"seed-{seed}"
    hashes = {arm: {"sha256": digest(folder / arm / "adapter/adapter_model.safetensors")}
              for arm in ARMS}
    with (folder / "weight-checks.json").open("x", encoding="utf-8") as f:
        json.dump(hashes, f, indent=2)
PY
```

以下 Bash 示例在仓库根目录执行。使用原始本地文件时，将清单路径设为 `docs/evaluation-lock.json` 并跳过 `freeze`。核验原始清单时请保留 LF 换行，文件 SHA-256 为 `ab4e1d7cd3d086e54f8f4475976ace9da3db7c433f76cb2879f7d7cbc81d7b54`。

```bash
export PYTHONPATH="$UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
args=(--model "$MODEL" --search outputs/sft/adapter --run outputs/stratified-pair
      --upstream "$UPSTREAM" --manifest outputs/my-lock.json)
python -m budgetgrpo.acceptance freeze "${args[@]}"
python -m budgetgrpo.acceptance verify "${args[@]}"
python -m budgetgrpo.acceptance validation "${args[@]}"
python -m budgetgrpo.acceptance replay "${args[@]}" --output outputs/validation-replay
```

`validation` 仅读取现有记录。`replay` 需要运行本地 ShopSimulator，默认使用验证集，要求全新的输出目录。只有显式指定 `--split evaluation/tasks` 才会推理保留题。每次回放在本地保存计划、逐题记录与最终汇总。公开结果仅使用 `summary.json`，其中包含清单摘要。

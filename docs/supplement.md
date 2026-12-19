# 168 题补充评测

本次评测检验[复现实验](kl-replication.md)中的分层采样模型能否在另一批购物任务上保持优势。评测前固定[模型与程序清单](supplement-lock.json)及[有序任务摘要](reserve.json)。结果包含所有预定模型，保留失败和退步，不据此调参或挑选种子。

## 样本来源

按原抽样顺序从 SFT 验证集排除菜单微调时已抽取的 32 题。其余 168 题与训练集、GRPO 验证集、Final-200 的任务编号没有交集。上游筛选了教师成功的轨迹，样本有选择偏差，也可能共享商品与相似指令。运行时只向模拟器传入任务编号，策略接收用户请求和公开页面。评测与 Final-200 分开报告，两个集合上的绝对分数不宜直接比较。

## 固定比较

- 主指标为分层采样下 KL 系数 0.1 相对 0 的严格成功率差。保留 42、43、44 三个种子，每对使用相同的任务顺序。另将两组与同一份菜单 SFT 起点配对。SFT 只运行一次，合计 7 × 168 = 1,176 次交互。
- 使用六层 LoRA、冻结搜索、贪心选择、最多 8 步、上下文上限 2,048。每份策略重新加载基座及适配器。每题独立重置，跨模型校验搜索词摘要。无效终局按失败计，只有有效的目标商品购买才算成功。
- 每题先对三个固定种子的成功标记差求平均，再按整题有放回抽样 2,000 次，报告 95% 区间和各种子的新增与丢失。只有主比较区间下界大于零才报告这批题上的正向证据，结论不外推到其他种子。逐种子双侧精确 McNemar 检验用作描述。
- 清单校验失败、任务缺失、重复、顺序不符或搜索词变化均中止汇总。逐题记录与权重留在本地。

## 复算方法

使用[三种子实验](kl-replication.md)保存的控制组与 KL 组目录，另准备原始基座、冻结搜索和菜单 SFT 适配器。以下 Bash 命令从上游数据中生成私有编号文件，核对已发布的清单。重新训练的权重摘要可能不同，此时需要单独建立清单。

```bash
mkdir -p outputs
args=(--model "$MODEL" --search outputs/sft/adapter --sft outputs/menu-sft-64/adapter
      --seed-42 outputs/seed-42 --seed-43 outputs/seed-43 --seed-44 outputs/seed-44
      --reserve docs/reserve.json --ids outputs/private-ids.json)
python -m budgetgrpo.supplement freeze "${args[@]}" --upstream "$UPSTREAM" \
  --manifest outputs/local-lock.json
python -m budgetgrpo.supplement verify "${args[@]}" --manifest docs/supplement-lock.json
```

按[训练指南](run.md)启动本地模拟器，在清单指定的 GPU 环境中执行一次评测。

```bash
export PYTHONPATH="$UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
python -m budgetgrpo.supplement replay "${args[@]}" --manifest docs/supplement-lock.json \
  --output outputs/supplement
```

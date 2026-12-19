# 过早放弃发生在哪一步？

[学习率对照](lr-study.md)发现，过早放弃减少时，错购也可能增加。这里先用同一份权重测试一个范围很窄的规则，再单独设计训练对照。

## 先看详情的配对回放

使用学习率 5e-5、种子 43 的六层独立采样适配器，按同一顺序对 50 道验证题各做两次独立重置。两次均冻结搜索，逐题检查查询词相同，贪心选择动作。第二次在有可打开商品和剩余步数时屏蔽列表页的放弃选项。编码的提示词和商品顺序不变，详情页仍允许放弃，购买始终留给策略判断。

| 结果 | 原规则 | 先看详情 |
|---|---:|---:|
| 列表页直接放弃 | 2 | 0 |
| 全流程过早放弃 | 17 | 16 |
| 金标购买 | 19 | 20 |
| 部分匹配的替代品 | 12 | 12 |
| 错购 | 2 | 2 |

两组有 49 题成功标记相同，另 1 题从失败变成功。差值为 +2 个百分点，按题配对 95% 区间为 0 至 +6 个百分点。列表页直接放弃是过早放弃的子集。原规则下 17 次过早放弃中有 15 次已经打开商品，这条规则能影响的范围有限，默认关闭。

这次用 CPU、BF16、4 线程回放。与历史云端验证相比，原规则有 1 题成功标记、3 题奖励、2 题决策计数不同。各项差异可能来自相同任务。设备和运行环境有变化，具体原因未隔离。只比较本次 CPU 内的配对结果，不能把云端 18/50 到 CPU 20/50 全部归因于规则。[公开汇总](inspection-results.json)

按[云端实验](cloud-scale.md)准备好相同权重和模拟器后，在仓库根目录运行。原始逐题记录留在本地。

```bash
export PYTHONPATH="$UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python -m budgetgrpo.inspection --upstream "$UPSTREAM" --model "$MODEL" \
  --adapter outputs/cloud-scale/seed-43/budgetgrpo/adapter \
  --search outputs/sft/adapter --output outputs/inspect-43
```

## KL 对照方案

对每个有学习信号的任务组，沿用原有任务、轨迹和动作权重，在每次决策的损失里加入下式。$p$ 是当前策略，$q$ 是同一种子开始训练前的菜单 SFT 策略。两者使用相同的可见候选、温度和均匀探索比例。

$$
\beta \sum_{a\in A(s)} p(a\mid s)\log\frac{p(a\mid s)}{q(a\mid s)}
$$

- 参照策略与 PPO 比率分母承担不同作用。比率分母取采样时所选动作的旧概率。KL 使用固定的初始适配器对所有可选动作的概率。冻结搜索和只有一个合法选项的步骤不进入损失。
- 每轮反向传播前，在无梯度模式下临时加载初始 LoRA 矩阵，为本轮菜单评分，再恢复当前矩阵。两个优化器步复用同一份参照概率。逐步记录加权 KL 的均值与最大值，单位为 nat。
- 仅当提示词编号、候选编号及顺序、温度和探索率完全相同时共享一次菜单前向计算。先对不同动作的损失加权求和，再反向传播，以减少 BF16 下相反优势抵消时对小梯度的舍入。共享不改变每条轨迹的损失权重。默认训练沿用原回放路径。

已用小模型对照解析梯度，并用真实 Qwen3.5-2B 在人工菜单上做零学习率检查，验证参照概率、梯度和 24 个矩阵恢复。此检查不能说明 KL 改善购物结果。

第一轮仅诊断已知退步的种子 43。控制组和实验组都启用共享回放、关闭先看详情。只改变 KL 系数，从 0 调至 0.1。采用同一 100 题池、400 次预采样、24 轮、每轮 6 题的计划，分别测试独立和分层采样。核验起点与预采样一致，保留成功、退步、过早放弃和错购数。该种子已用于发现问题，结果仅适合排查原因。

```bash
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
for beta in 0 0.1; do
  python -m budgetgrpo.experiment --upstream "$UPSTREAM" --model "$MODEL" \
    --search-adapter outputs/sft/adapter --adapter outputs/menu-sft-64/adapter \
    --device cuda --seed 43 --pool-size 100 --batch 6 --rounds 24 --lr 0.00005 \
    --stratified-study --record-terminals --share-menus --kl-beta "$beta" \
    --output "outputs/kl-$beta"
done
```

## 补充评测候选集

复现[菜单微调](menu-sft.md)时的抽样顺序，从上游 SFT 验证集中排除已抽取的 32 题，保留剩余 168 题的原始顺序。核验其 ID 与 SFT 训练、GRPO 训练、GRPO 验证和 Final-200 Clean 均无重叠。同时核对 SFT 范围内去空白、统一大小写后的需求文本。相似指令、相同商品和预训练重叠仍有可能。

运行 `python -m budgetgrpo.reserve --upstream "$UPSTREAM"` 可复算[清单摘要](reserve.json)。这一步只做数据检查，不调用模型。暂不使用这批题做选模或调参。未来评测须先冻结模型和比较方案，模拟器只接收任务 ID。上游 SFT 样本经过教师成功轨迹筛选，存在选择偏差，需单独报告，不能替代 Final-200 Clean。

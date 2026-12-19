# 六层 LoRA 的学习率对照

在[上轮云端实验](cloud-scale.md)中，独立采样在种子 43 上从 27 题退到 18 题。ShopSimulator 的 Reward v3 默认将过早放弃记为 −0.35。在同一批 50 题上，起点有 3 次得到该分数，独立采样有 19 次，分层采样有 6 次。上轮日志只保存分数，这些次数用于定位问题。

## 方案

只调整学习率，从 5e-5 降到 1e-5。比较每种策略在两次训练中的变化，再比较新学习率下的两种策略。保持 Qwen3.5-2B、搜索和菜单适配器、六层 LoRA、训练池生成规则、轮数及轨迹预算不变。保留全部种子 42、43、44。上轮种子 42 沿用搜索格式修复前的实现，未触发跨行查询。本轮统一使用修复版。

1. 逐种子核对配置、训练池、400 条共享预采样、起点的 50 条验证记录。每组各训练 24 轮，每轮 6 题、24 条轨迹。后续选题受各自历史反馈影响。
2. 评价指标为 50 题严格成功率。报告所有种子和最差种子的成功数。对每题先取三个种子的平均差，再按题重采样 2,000 次，随机种子 2026，报告 95% 区间。比较对象包括两种学习率下的同一策略、新学习率下的两种策略和各自的 SFT 起点。
3. 同时核对过早放弃、错误购买和金标购买。新实验直接记录环境终局标签，另外核对标签与旧实验使用的分数标记是否一致。过早放弃减少但严格成功数未提高时，不能将其视为购物成功率提升。

本轮复用同一批开发题，针对上次观察设计。结果只适合诊断训练稳定性。没有对 200 题盲测集做新增推理。

## 复现

按照[原实验的准备步骤](cloud-scale.md)安装依赖并准备目录。从仓库根目录运行，输出目录应当为空或尚未创建。新增的 `--record-terminals` 按种子保存 `terminals.json`，包含任务编号和逐次结果，请留在本地。不会将终局标签输入调度器或优化器。

```bash
set -e
export PYTHONPATH="$UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
for seed in 42 43 44; do
  python -m budgetgrpo.experiment --upstream "$UPSTREAM" --model "$MODEL" \
    --search-adapter outputs/sft/adapter --adapter outputs/menu-sft-64/adapter \
    --output "outputs/lr-study/seed-$seed" --device cuda --stratified-study \
    --seed "$seed" --pool-size 100 --batch 6 --rounds 24 --lr 0.00001 --record-terminals
done
python -m budgetgrpo.report --upstream "$UPSTREAM" --run outputs/lr-study \
  --seeds 42 43 44 --output outputs/lr-study.json
```

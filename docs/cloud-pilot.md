# 六层 LoRA 云端试跑

**两种策略的权重都更新了，50 道验证题的结果没有变化。** 本轮检查在单卡上扩大 LoRA 更新范围后的训练流程与开销。只使用种子 42，未重新推理此前的 200 道盲测题。[可复核的汇总](cloud-pilot.json)由逐题记录和逐轮日志重新计算，与云端原始汇总一致。

| 指标 | 独立采样 | 分层采样 |
|---|---:|---:|
| 训练轨迹 | 48 | 48 |
| 动作完全重复的组 | 3/12 | 0/12 |
| 奖励恒定的组 | 5/12 | 2/12 |
| 含无效反馈的组 | 0/12 | 0/12 |
| 有效组 | 7/12 | 10/12 |
| 优化器更新次数 | 4 | 4 |
| 训练两轮耗时 | 88.20 秒 | 121.50 秒 |
| PyTorch 峰值分配显存 | 8.24 GiB | 6.46 GiB |
| 适配器参数变化 L2 范数 | 0.02035 | 0.02018 |
| 严格成功数 | 27/50 | 27/50 |
| 平均有效奖励 | 0.435792 | 0.435792 |

## 如何解释

起点模型也成功 27 题。比对三个版本在相同 50 题上的记录，成功标记、奖励、终局有效性和决策计数全都相同。日志未记录每一步候选的完整概率，无法据此判断概率分布是否变化。配对差值在这批题上全为零，重采样区间退化为零，不能据此推断新任务上两种策略等效。

每组有信号时才会执行相应的梯度计算。分层采样这次多得到 3 个有效组，训练也多用 33.29 秒。单次观测不足以比较长期效率。两组预采样相同，之后各自依据历史反馈分配预算。两组均覆盖了池中 8 道不同的训练题。显存按各组训练期间 PyTorch 的峰值分配量统计，不含 CPU 搜索模型及其他进程。

## 运行与复核

使用 [10315e9](https://github.com/XCSCY/BudgetGRPO/tree/10315e9acd08b9fc8cef28091acf3a60131f5487) 的训练代码、Qwen3.5-2B、单张 NVIDIA GeForce RTX 4090、Python 3.12.3、PyTorch 2.8.0+cu128、Transformers 5.16.1、PEFT 0.22.0 和 Accelerate 1.16.0。按[分层实验](stratified.md)准备模型、搜索适配器、菜单适配器和本地模拟器。两种策略均从菜单适配器重新开始。省略 `--last-block` 后，六个注意力层的 q_proj 和 v_proj 都能更新。

```bash
export PYTHONPATH="$UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
python -m budgetgrpo.experiment --upstream "$UPSTREAM" --model "$MODEL" \
  --search-adapter outputs/sft/adapter --adapter outputs/menu-sft-64/adapter \
  --output outputs/cloud-pilot --device cuda --stratified-study \
  --seed 42 --pool-size 12 --batch 6 --rounds 2 --lr 0.00001
python -m budgetgrpo.report --upstream "$UPSTREAM" --run outputs/cloud-pilot \
  --output outputs/cloud-pilot.json
```

共享预采样 48 次，两组共训练 96 次，起点和两个训练结果各做 50 次贪心验证，合计 294 次购物交互。端到端运行约 401 秒，包含模型加载、预采样、训练、验证与生成报告，不包含租用实例、安装环境与文件传输。对两个最终适配器逐张量检查，第 3、7、11、15、19、23 层各有四个 LoRA 矩阵改变，均无非有限值。这里的层号从零开始。

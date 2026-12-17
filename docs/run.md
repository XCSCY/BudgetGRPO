# 单卡试跑与验证

## 准备

以下为实验性参考配置，尚未在真实 GPU 和 ShopSimulator 服务上联合验证。需要一台支持 BF16 的 NVIDIA GPU、能输出工具调用的本地 SFT 模型、外部购物环境以及相应数据的使用权限。建议先在 CPU 验证，再决定是否租卡。

在 Python 3.10+ 的独立环境中执行。示例使用 Linux shell。UPSTREAM 指向本地已有的 [4ed7302 版上游项目](https://github.com/YYHDBL/shopping-grpo-longhorizon/tree/4ed73020e1d7d07eb93e7375a4606b0901d3cded)。请按其说明单独启动 ShopSimulator v2.1，确认服务地址与模型目录。

```bash
export UPSTREAM=/path/to/shopping-grpo-longhorizon
export MODEL=/path/to/merged-sft-model
export PYTHONPATH="$UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}"
python -m budgetgrpo audit --upstream "$UPSTREAM"
python -m pip install -e '.[dev,train]'
ruff check .
python -m unittest discover -s tests -v
```

audit 仅校验三个任务 ID 清单的哈希、唯一性与互斥性。预期数量依次为 1000、50 和 200。它无法证明外部 SFT 模型或预训练语料没有见过评测题。训练只读取 GRPO 训练清单选题。请另行确认模型来源。

## 最小试跑

下面的 train 命令会实际执行模型生成与梯度更新。使用可解析 Qwen XML 或 JSON 工具调用的模型和聊天模板，模型需支持 AutoModelForCausalLM、q_proj 和 v_proj。LoRA rank 8，alpha 16，学习率 1e-6。只加载本地权重。

```bash
python -m budgetgrpo train --upstream "$UPSTREAM" --model "$MODEL" \
  --output outputs/pilot --mode budgetgrpo --seed 0 --pool-size 8 \
  --rounds 2 --batch 2 --max-steps 35 --turn-tokens 256 --context 8192
```

两轮共 16 条轨迹，最多生成 16 × 8192 个 token，实际长度还受上下文与步数限制。试跑用于检查环境和显存，冷启动阶段不能据此判断调度收益。训练按轨迹串行执行，完整历史会占用上下文。降低上下文可能增加无效组。此实现没有分布式训练或断点恢复。

每次使用新目录。config.json 记录参数，rounds.jsonl 记录任务计划、有效组与无效组、生成成本、优化步数、时间和峰值分配显存。存在有效更新时 adapter/ 保存 PEFT 权重。所有组均无效或奖励相同时，命令退出并保留诊断日志。先检查模型工具格式、环境版本、终局字段和上下文长度，再决定是否提高预算。

## 对照设计

固定起始模型和参数，同一 seed 使用相同训练子集，分别指定 fixed、sampling、allocation、budgetgrpo 四种模式和独立输出目录。用小于总选题次数的训练池使任务重复出现。报告实际生成 token、有效组、更新次数、总耗时和峰值显存。相同轨迹数允许比较采样行为，成本比较还需按实际耗时或生成 token 对齐。单卡有效组吞吐量为总有效组数乘以 3600 再除以总秒数。

用相同上游评测流程分别加载相应适配器，保持解码、模型、工具、步数和环境版本一致。compare 读取未经归一化的 collect_for_task JSONL，每题至多一条，保留完整 terminal_result。默认只比较验证集。

```bash
python -m budgetgrpo compare before.jsonl after.jsonl --upstream "$UPSTREAM"
```

先核对缺失数。缺失项计失败，重复或集合外的题会报错。用验证集选配置，冻结方案后才对已有的盲测结果使用 --split evaluation/tasks。对固定题集报告严格成功率、改善与回退数量、双侧精确 McNemar 检验及按任务配对的 bootstrap 区间。训练期间的 sampled_success 只描述采样分布。

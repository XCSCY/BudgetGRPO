# 单卡试跑与验证

## 准备

已在单张 RTX 5070 Ti Laptop GPU 上用菜单策略完成[四组训练与验证](pilot.md)。下文介绍通用训练入口，需要支持 BF16 的 NVIDIA GPU、本地模型、外部购物环境以及相应数据的使用权限。自由生成模式还要求模型能输出工具调用。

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

两轮共 16 条轨迹。默认 `--policy free` 生成工具调用文本。每轮生成前按聊天模板计数，尽量为下一次动作保留 `--turn-tokens` 个 token。超长时按完整的工具调用与回复成对移除最旧历史，保留初始提示与最新观察。单次输入和输出合计受 `--context` 限制，多次动作的累计生成量可以超过它。最新观察本身过长时仍可能截断。此实现没有分布式训练或断点恢复。

## 在显存受限的机器上检查更新

可用 `--adapter /path/to/sft/adapter` 从已有 SFT LoRA 继续训练。此时 `--model` 指向与适配器对应的原始基础模型，避免重复应用同一套权重。每次使用新的输出目录。

可选的 `--policy menu` 适合先验证组内奖励、反向传播和权重保存。模型使用当前公开页面和用户需求选择一个字母，程序将其映射到工具调用。搜索词取自需求首句或全文，候选范围为当前页前 6 个可见商品、每个规格轴最多 25 个可选值，以及购买或放弃。该模式不提供自由改写搜索词、翻页或浏览子页。需要支持 `logits_to_keep` 的模型和字母可编码成单 token 的分词器。

采样和回放均使用相同的候选分布，温度 1.5，混入 15% 均匀探索概率。只有一个合法选项时直接执行，不计算该步梯度。此模式的生成 token 只统计自主决策字母，不宜与自由生成模式直接比较每百万 token 有效组数。两种模式均沿用原环境的奖励和无效组过滤。可在 `rounds.jsonl` 中核对 `rewards`、`advantages`、裁剪前的 `grad_norms` 和 `optimizer_steps`。

每次使用新目录。config.json 记录参数，rounds.jsonl 记录任务计划、有效组与无效组、生成成本、优化步数、时间和峰值分配显存。存在有效更新时 adapter/ 保存 PEFT 权重。所有组均无效或奖励相同时，命令退出并保留诊断日志。先检查模型工具格式、环境版本、终局字段和上下文长度，再决定是否提高预算。

## 对照设计

固定起始模型和参数，同一 seed 使用相同训练子集，分别指定 fixed、sampling、allocation、budgetgrpo 四种模式和独立输出目录。用小于总选题次数的训练池使任务重复出现。报告实际生成 token、有效组、更新次数、总耗时和峰值显存。相同轨迹数允许比较采样行为，成本比较还需按实际耗时或生成 token 对齐。单卡有效组吞吐量为总有效组数乘以 3600 再除以总秒数。

用相同上游评测流程分别加载相应适配器，保持解码、模型、工具、步数和环境版本一致。compare 读取未经归一化的 collect_for_task JSONL，每题至多一条，保留完整 terminal_result。默认只比较验证集。

```bash
python -m budgetgrpo compare before.jsonl after.jsonl --upstream "$UPSTREAM"
```

先核对缺失数。缺失项计失败，重复或集合外的题会报错。用验证集选配置，冻结方案后才对已有的盲测结果使用 --split evaluation/tasks。对固定题集报告严格成功率、改善与回退数量、双侧精确 McNemar 检验及按任务配对的 bootstrap 区间。训练期间的 sampled_success 只描述采样分布。

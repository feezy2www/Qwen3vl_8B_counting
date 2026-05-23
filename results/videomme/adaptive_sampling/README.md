# Adaptive Sampling Experiments

## 目标

围绕 Video-MME short/medium counting 中 Base 与 LoRA v1 都答错的样本，测试动态抽帧是否能提供训练之外的修复能力。

当前主策略：

- 候选抽帧：128
- 输出帧数：64
- 像素预算：65536
- 策略：`coverage_motion`
  - 一部分均匀覆盖全视频
  - 一部分选择相邻帧差异最大的 motion peak
  - 对 motion peak 前后补上下文帧

## Top50 both_wrong 结果

样本来源：

- `outputs/videomme/lora_counting_case_lists/both_wrong.json`
- 前 50 条
- 这些样本满足：Base 原视频错，LoRA v1 原视频也错

### Coverage + Motion + Context

输出目录：

- Adaptive 视频：`data/Video-MME-counting/adaptive_sampling/both_wrong_top50_motion64`
- Base 结果：`outputs/videomme/adaptive_sampling/qwen3vl_base_adaptive_both_wrong_top50.jsonl`
- LoRA v1 结果：`outputs/videomme/adaptive_sampling/qwen3vl_lora_v1_adaptive_both_wrong_top50.jsonl`

| 设置 | 修复数 | Acc |
| --- | ---: | ---: |
| Base + adaptive motion64 | 10/50 | 20.00% |
| LoRA v1 + adaptive motion64 | 7/50 | 14.00% |
| 两者并集 | 12/50 | 24.00% |
| 两者交集 | 5/50 | 10.00% |

互补情况：

- Base only fixed：`018-2`, `028-3`, `074-1`, `166-1`, `274-2`
- LoRA only fixed：`123-3`, `246-3`
- Both fixed：`118-1`, `157-3`, `163-1`, `167-3`, `218-2`

初步结论：

1. top5 的 `3/5` 偏乐观，top50 后更真实，Base + adaptive 可以修复 `10/50`。
2. LoRA v1 + adaptive 反而弱于 Base + adaptive，说明 LoRA 学到的偏好和动态抽帧输入之间可能存在分布不匹配。
3. Base 与 LoRA 的 fixed case 不完全重叠，两者有一定互补性。
4. 下一步必须做策略对照，判断收益来自动态选帧本身，还是来自重新编码/高分辨率/提示词变化。

## 正在运行

`uniform_64` 对照：

- tmux：`qwen3vl_uniform_top50`
- Adaptive 视频：`data/Video-MME-counting/adaptive_sampling/both_wrong_top50_uniform64`
- Base 结果：`outputs/videomme/adaptive_sampling/qwen3vl_base_uniform64_both_wrong_top50.jsonl`

目的：

- 对比 `uniform_64` 与 `coverage_motion_64`
- 确认 motion-aware 选择是否真正优于均匀抽帧

## Top50 策略对照结果

结果文件：

- 汇总：`outputs/videomme/adaptive_sampling/top50_all_strategy_summary.json`
- v2 汇总：`outputs/videomme/adaptive_sampling/top50_strategy_summary_v2.json`

| 设置 | 修复数 | Acc |
| --- | ---: | ---: |
| Base + uniform64 | 11/50 | 22.00% |
| Base + motion_only64 | 10/50 | 20.00% |
| Base + coverage_motion64 | 10/50 | 20.00% |
| Base + block_topk64 | 12/50 | 24.00% |
| Base + segment_motion64 | 13/50 | 26.00% |
| LoRA v1 + uniform64 | 4/50 | 8.00% |
| LoRA v1 + coverage_motion64 | 7/50 | 14.00% |
| LoRA v1 + block_topk64 | 6/50 | 12.00% |
| Base 全策略并集 | 18/50 | 36.00% |
| 全部可用策略并集 | 20/50 | 40.00% |

### 关键观察

1. 单个抽帧策略都不够稳定：`uniform64` 反而略高于当前 `coverage_motion64`。
2. `motion_only64` 与 `coverage_motion64` 都是 `10/50`，说明简单帧差 motion 分数还不足以稳定优于均匀抽帧。
3. 不同策略修复的 case 不完全相同，Base 三策略并集达到 `17/50`，明显高于任何单策略。
4. 加入 LoRA v1 后，全部策略并集达到 `20/50`，说明训练分支和抽帧分支有互补性。
5. LoRA v1 在 adaptive/uniform 重采样输入上单独表现偏弱，可能存在 SFT 后对输入分布更敏感的问题。
6. `block_topk64` 使用局部区域的高运动块均值，比全图平均帧差更稳，单策略达到 `12/50`。
7. `segment_motion64` 把视频切成时间段，每段选局部运动最强帧，当前是最好的单策略：`13/50`。
8. 但 Base 全策略并集只有 `18/50`，加入 LoRA 后 oracle 为 `20/50`，说明候选策略池存在互补，真正瓶颈已经变成“如何选择该信哪一路”。

## Router / Verifier 结果

已经尝试的选择器：

| 选择器 | 修复数 | Acc | 结论 |
| --- | ---: | ---: | --- |
| typed router | 10/50 | 20.00% | 手写题型规则不够 |
| learned type router | 12/50 | 24.00% | 用 top50 类型统计生成 strategy map，略有提升 |
| learned type router + block_topk | 12/50 | 24.00% | 题型级路由仍然吃不到 oracle 空间 |
| weighted vote | 8/50 | 16.00% | hard case 上错误答案也会形成一致性 |
| block_topk anchor + weighted override | 10/50 | 20.00% | 简单 override 会破坏 anchor 原本修复的 case |

关键判断：

- 多策略 voting 不是可靠 agent；它会把多个错误策略的共同偏见放大。
- 下一阶段要做样本级 selector/verifier，而不是只按问题类型选策略。
- selector 的输入应包括：多策略答案、答案分布、题型、选项数字/实体、抽帧元数据、模型响应文本，输出是选择哪一路答案或触发二次高分辨率复核。

### 下一步判断

当前最有价值的方向不是继续押某一个 motion 规则，而是做：

- query-aware strategy routing：根据问题选择 `uniform`、`motion_only` 或 `coverage_motion`
- answer confidence / consistency verifier：只在多策略一致或证据充足时采纳修正
- 更强的 motion/semantic score：从简单像素差升级到目标/区域/语义变化分数

短期优先级：

1. 先扩到 top100，验证 `segment_motion64` 是否仍然是 best single。
2. 对 full short+medium counting 跑 `segment_motion64`，报告 fixed/broken，而不是只看 both_wrong。
3. 设计样本级 selector/verifier：先用可解释规则，再升级成轻量分类器。
4. LoRA epoch2 需要单独复测，判断继续训练是否收益递减或破坏增多。

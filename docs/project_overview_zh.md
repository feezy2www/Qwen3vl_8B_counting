# Qwen3-VL 视频理解微调与诊断项目

面向多模态视频理解场景，本项目基于 LLaMA-Factory 打通了 Qwen3-VL-8B 的视频 SFT / DPO / 评测闭环，并围绕 Video-MME counting 子任务做了错误诊断、数据构造、LoRA 微调和 evidence-based 推理实验。

## 项目定位

**目标**：提升 Qwen3-VL 在视频问答中对计数、属性约束、事件次数和时间证据的处理能力。

**核心问题**：

- 视频 QA 中的计数题经常不是简单物体识别，而是跨帧去重、事件累计、属性过滤和时序定位。
- 提高分辨率或写更复杂 prompt 不一定提升准确率，模型可能只学会输出格式而不是学会 grounded visual evidence。
- 微调数据需要从真实错误模式出发，而不是只做泛化视频指令数据。

## 技术路线

1. **基础链路验证**
   - 使用 `Qwen/Qwen3-VL-8B-Instruct` + `qwen3_vl_nothink`。
   - 打通视频推理、LoRA SFT、Whisper 音频转写 smoke test。
   - 修复 HF 推理中 `video_metadata` 被错误传给 `generate()` 的兼容问题。

2. **目标数据构造**
   - 从 LLaVA-Video-178K 中筛选视频 QA，构造 `targeted_sft_10k`。
   - 覆盖 counting、OCR/detail、temporal、sports action、general 等类别。
   - 所有样本校验视频路径存在，避免训练时静默丢数据。

3. **Video-MME 诊断评测**
   - 抽取 Video-MME `Counting Problem` 子集，共 268 个样本。
   - 对 short + medium 的 220 个样本做 baseline 评测和错误分类。
   - 按 `object_count`、`event_count`、`attribute_constrained_count`、`unique_identity_count` 等类型分析模型弱点。

4. **微调与对比实验**
   - 训练 targeted LoRA、evidence SFT、evidence DPO-hard 多条路线。
   - 对比 direct prompt、high-res prompt、structured evidence prompt、taxonomy router、planner+ledger agent。
   - 输出 fixed / broken / both_wrong case lists，支撑后续 hard negative 构造。

## 数据与训练资产

| 资产 | 规模 | 用途 |
| --- | ---: | --- |
| `qwen3vl_toy_video_qa` | 4 | 最小视频 QA smoke test |
| `qwen3vl_llava_video_targeted_10k` | 10,000 | 面向 counting / temporal / OCR detail 的 targeted SFT |
| `qwen3vl_llava_video_evidence_attr_event_2k` | 2,000 | 属性约束计数 + 事件计数的 structured evidence SFT |
| `qwen3vl_llava_video_evidence_attr_event_dpo_2k` | 2,000 pairs | hard rejected DPO 偏好训练 |
| Video-MME Counting Problem | 268 | 计数类 benchmark 诊断 |
| Video-MME short+medium counting eval | 220 | baseline / LoRA / high-res 对比 |

训练配置集中在：

- `examples/qwen3vl_smoke/`
- `examples/qwen3vl_targeted/`
- `examples/qwen3vl_evidence/`

数据处理和评测脚本集中在：

- `scripts/qwen3vl_smoke/`
- `scripts/qwen3vl_targeted/`
- `scripts/videomme/`
- `scripts/eval_videomme_qwen3vl.py`

## 阶段结果

### Targeted LoRA 有明确收益

Video-MME short + medium counting，220 题：

| 模型 | Overall | Short | Medium |
| --- | ---: | ---: | ---: |
| Qwen3-VL-8B baseline | 38.18% | 40.00% | 35.79% |
| Targeted LoRA v1 | 44.55% | 51.20% | 35.79% |
| Targeted LoRA epoch2 | 43.18% | 48.80% | 35.79% |

观察：

- v1 在 overall 上提升 6.36 pct，在 short counting 上提升 11.20 pct。
- epoch2 没有继续提升，说明当前数据配比和训练轮数已经出现过拟合或能力偏移。
- medium counting 没有提升，下一步应加强长时序定位、clip selection 和跨片段累计。

### 高分辨率不是银弹

同一 220 题上，高分辨率 counting prompt 达到 43.64%，低于 targeted LoRA v1 的 44.55%。同时生成了 `fixed_34`、`broken_22`、`both_wrong_102` case list，用于定位“分辨率提高但答案变差”的样本。

典型案例位于：

- `data/Video-MME-counting/resized_previews_full/broken_22/`
- `outputs/videomme/counting_highres_case_lists/`

### Evidence SFT / DPO 提升格式，不等于提升视觉 grounding

在 attribute + event counting 的 110 题上：

| 方法 | Accuracy | JSON Parse | Count Consistency |
| --- | ---: | ---: | ---: |
| Direct baseline | 36.36% | - | - |
| Base taxonomy router | 37.27% | 93.64% | 85.44% |
| Evidence-SFT structured evidence | 30.00% | 100.00% | 100.00% |
| Evidence-DPO-hard structured evidence | 29.09% | 100.00% | 99.09% |

结论：

- SFT/DPO 管线已经打通，模型能稳定输出结构化 evidence JSON。
- 但当前偏好数据主要优化了格式与选项一致性，没有充分优化“看对关键帧”。
- 下一轮应从模型真实错误中构造 hard negatives，并加入 frame/time-localized evidence。

## 可复现命令

环境记录见 `outputs/qwen3vl_smoke/environment.txt`。当前已验证环境：

- Python 3.11
- Torch 2.6.0 + CUDA 12.4
- RTX 4090
- LLaMA-Factory 0.9.4
- Transformers 5.6.0

```bash
conda activate qwen3vl_lf
cd /path/to/LLaMA-Factory

# 1. Qwen3-VL 视频推理 smoke test
CUDA_VISIBLE_DEVICES=3 python scripts/qwen3vl_smoke/run_video_infer.py

# 2. 最小 LoRA 训练 smoke test
CUDA_VISIBLE_DEVICES=3 FORCE_TORCHRUN=1 NPROC_PER_NODE=1 \
  llamafactory-cli train examples/qwen3vl_smoke/qwen3vl_8b_lora_smoke.yaml

# 3. Targeted 10k LoRA SFT
CUDA_VISIBLE_DEVICES=3 FORCE_TORCHRUN=1 NPROC_PER_NODE=1 \
  llamafactory-cli train examples/qwen3vl_targeted/qwen3vl_8b_lora_targeted_sft.yaml

# 4. Evidence SFT + DPO
CUDA_VISIBLE_DEVICES=3 FORCE_TORCHRUN=1 NPROC_PER_NODE=1 \
  llamafactory-cli train examples/qwen3vl_evidence/qwen3vl_8b_lora_evidence_sft_attr_event_2k.yaml

CUDA_VISIBLE_DEVICES=3 FORCE_TORCHRUN=1 NPROC_PER_NODE=1 \
  llamafactory-cli train examples/qwen3vl_evidence/qwen3vl_8b_lora_evidence_dpo_attr_event_2k_hard.yaml

# 5. Video-MME zero-shot / LoRA evaluation
CUDA_VISIBLE_DEVICES=3 python scripts/eval_videomme_qwen3vl.py \
  --durations short medium \
  --task-types "Counting Problem" \
  --video-fps 2 \
  --video-maxlen 128
```

## 面试讲法

可以把这个项目压缩成下面这段：

> 我基于 LLaMA-Factory 搭建了 Qwen3-VL-8B 的视频理解微调闭环，覆盖视频推理、LoRA SFT、DPO、Video-MME 评测和错误诊断。项目重点不是只跑通训练，而是针对 Video-MME counting 中的计数、属性约束和事件累计问题做了数据筛选与 taxonomy 分析。Targeted LoRA 在 short+medium counting 上从 38.18% 提升到 44.55%，其中 short subset 从 40.0% 提升到 51.2%。同时我验证了 high-res、structured evidence、DPO-hard 等路线的边界：evidence 微调能把 JSON parse 和 count-answer consistency 提到接近 100%，但准确率没有提升，说明后续需要基于真实错误构造时序定位的 hard negatives，而不是只优化输出格式。

## 后续计划

- 基于 `both_wrong` 和 `broken` case list 自动构造 hard negative pairs。
- 引入 query-aware frame / clip selection，把 evidence 从文本格式约束升级为视觉证据定位。
- 对 medium / long 视频做分段累计推理，减少长视频中关键事件被采样漏掉的问题。
- 增加 adapter 加载后的固定回归集，避免微调提升一类题同时破坏另一类题。

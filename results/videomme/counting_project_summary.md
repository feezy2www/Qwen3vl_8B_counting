# Qwen3VL Video Counting 项目阶段性结果

评测集：Video-MME counting taxonomy 中的 `attribute_constrained_count` + `event_count`，共 110 条。

| 方法 | Overall | Attribute | Event | Fixed | Broken | JSON parse | Count consistency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3VL direct baseline | 36.36% | 36.51% | 36.17% | 0 | 0 | - | - |
| Base structured evidence | 32.73% | 31.75% | 34.04% | 19 | 23 | 85.45% | 91.49% |
| Base taxonomy router | 37.27% | 36.51% | 38.30% | 21 | 20 | 93.64% | 85.44% |
| Base planner+ledger agent | 27.27% | 25.40% | 29.79% | 14 | 24 | 96.36% | 72.64% |
| Base planner+ledger+verifier agent | 27.27% | 22.22% | 34.04% | 14 | 24 | 93.64% | 88.35% |
| LoRA v1 structured evidence | 23.64% | 25.40% | 21.28% | 13 | 27 | 79.09% | 82.76% |
| LoRA v1 taxonomy router | 29.09% | 33.33% | 23.40% | 16 | 24 | 96.36% | 86.67% |
| Evidence-SFT structured evidence | 30.00% | 30.16% | 29.79% | 18 | 25 | 100.00% | 100.00% |
| Evidence-DPO-hard structured evidence | 29.09% | 28.57% | 29.79% | 19 | 27 | 100.00% | 99.09% |

## 当前观察

- `structured_evidence` 和 `taxonomy_router` 显著改善 JSON 可解析率，但不保证准确率提升。
- `Base taxonomy router` 在当前 110 条上略高于 direct baseline，但提升只有 1 条净正确，不能单独当作强结果。
- `planner+ledger` 和 `planner+ledger+verifier` 单次 prompt agent 没有提升准确率，说明只让同一个 VLM 写更复杂的账本会放大早期误判。
- `planner+ledger+verifier` 在 event 上接近 structured evidence，但 attribute 明显下降；下一步 agent 必须改变视觉输入，比如分段 clip、query-aware frame/crop、局部高分辨率复核。
- `LoRA v1` 在 structured/router prompt 下准确率下降，说明第一轮泛 counting SFT 会改变输出偏好，不适合直接迁移到 evidence 输出格式。
- `Evidence-SFT` 把 JSON parse 和 count-answer consistency 提到 100%，但准确率低于 direct baseline，说明它主要学会了格式和选项一致性，没有学到足够的视觉 grounding。
- `Evidence-DPO-hard` 训练信号正常，但复测仍低于 baseline；这轮 DPO 更像是验证了 preference/RFT 管线，而不是完成了能力提升。
- 下一轮应构造来自模型真实错误的 hard negatives，并加入 frame/time-localized evidence 或 query-aware frame selection，否则 reward 会继续优化格式而不是优化视频理解。

# Qwen3-VL-8B Video Counting

This repository is a compact project showcase for Qwen3-VL-8B video understanding experiments. It keeps the reproducible code, training configs, result summaries, and representative failure cases from a larger LLaMA-Factory workspace, while excluding model weights, raw benchmark videos, and large prediction dumps.

## Highlights

- Built a Qwen3-VL-8B video fine-tuning pipeline with LLaMA-Factory.
- Constructed targeted video SFT data from LLaVA-Video-178K for counting, temporal reasoning, OCR/detail, and action understanding.
- Evaluated Qwen3-VL on Video-MME `Counting Problem` and built an error taxonomy for object count, event count, attribute-constrained count, unique-identity count, and comparative count.
- Trained LoRA SFT and DPO variants, then compared direct prompting, high-resolution prompting, structured evidence prompting, taxonomy routing, and agent-style ledger prompts.
- Found a concrete improvement from targeted LoRA on short/medium counting while also documenting negative results from evidence-only SFT/DPO.

## Key Results

Video-MME short + medium counting, 220 questions:

| Model / Method | Overall | Short | Medium |
| --- | ---: | ---: | ---: |
| Qwen3-VL-8B baseline | 38.18% | 40.00% | 35.79% |
| Targeted LoRA v1 | 44.55% | 51.20% | 35.79% |
| Targeted LoRA epoch2 | 43.18% | 48.80% | 35.79% |
| High-res prompt | 43.64% | - | - |

Attribute + event counting subset, 110 questions:

| Method | Accuracy | JSON Parse | Count Consistency |
| --- | ---: | ---: | ---: |
| Direct baseline | 36.36% | - | - |
| Base taxonomy router | 37.27% | 93.64% | 85.44% |
| Evidence-SFT structured evidence | 30.00% | 100.00% | 100.00% |
| Evidence-DPO-hard structured evidence | 29.09% | 100.00% | 99.09% |

Takeaway: targeted SFT improved short counting, but format-oriented evidence training mainly improved parseability and answer consistency rather than visual grounding. The next useful direction is hard-negative construction from real model failures plus query-aware frame/clip selection.

## Repository Layout

```text
configs/
  qwen3vl_smoke/       Minimal Qwen3-VL smoke configs
  qwen3vl_targeted/    Targeted 10k LoRA SFT configs
  qwen3vl_evidence/    Evidence SFT and DPO configs
scripts/
  qwen3vl_smoke/       Video inference and Whisper smoke scripts
  qwen3vl_targeted/    Dataset construction and validation scripts
  videomme/            Video-MME counting evaluation and analysis scripts
results/
  data_reports/        Dataset construction reports
  videomme/            Metrics, taxonomy, and structured-counting summaries
sample_cases/
  highres_broken_005_1 Representative case where high-res changed a correct answer to wrong
docs/
  project_overview_zh.md  Chinese portfolio-style project write-up
  smoke_test.md           Minimal smoke-test notes
data/
  qwen3vl_toy_video_qa.json  Tiny toy QA sample for schema reference
```

## Reproduction

This project was developed inside LLaMA-Factory. To reproduce the full pipeline, place this repository next to or inside a LLaMA-Factory checkout and update dataset paths in the scripts for your local machine.

Verified environment:

- Python 3.11
- PyTorch 2.6.0 + CUDA 12.4
- NVIDIA RTX 4090
- LLaMA-Factory 0.9.4
- Transformers 5.6.0
- `qwen-vl-utils`, `decord`, `ffmpeg`

Example commands:

```bash
conda activate qwen3vl_lf
cd /path/to/LLaMA-Factory

# Targeted LoRA SFT
CUDA_VISIBLE_DEVICES=0 FORCE_TORCHRUN=1 NPROC_PER_NODE=1 \
  llamafactory-cli train /path/to/this_repo/configs/qwen3vl_targeted/qwen3vl_8b_lora_targeted_sft.yaml

# Video-MME evaluation
CUDA_VISIBLE_DEVICES=0 python /path/to/this_repo/scripts/eval_videomme_qwen3vl.py \
  --data-root /path/to/Video-MME \
  --durations short medium \
  --task-types "Counting Problem" \
  --video-fps 2 \
  --video-maxlen 128
```

## Data And Model Weights

This repository intentionally does not include:

- Qwen3-VL model weights
- LoRA adapter weights
- raw Video-MME videos
- raw LLaVA-Video-178K videos
- large prediction JSONL files

The included JSON reports and one visual sample case are enough to review the methodology and results. Use the official dataset sources and update local paths before running the scripts.

## Interview Summary

I built a Qwen3-VL-8B video understanding fine-tuning and diagnostic pipeline on top of LLaMA-Factory. The project covers video inference, LoRA SFT, DPO, Video-MME evaluation, and failure analysis. On Video-MME counting, targeted LoRA improved short+medium accuracy from 38.18% to 44.55%, and short-video accuracy from 40.00% to 51.20%. I also verified that high-resolution prompting and evidence-format fine-tuning are not sufficient by themselves: evidence SFT/DPO reached nearly 100% JSON parse and count-answer consistency, but did not improve accuracy, indicating that the next bottleneck is visual grounding and temporal evidence selection rather than output formatting.

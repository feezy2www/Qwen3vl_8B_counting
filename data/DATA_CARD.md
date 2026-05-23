# Data Card

This repository contains only compact metadata and schema examples. It does not redistribute raw benchmark videos or large training datasets.

## Included

- `qwen3vl_toy_video_qa.json`: tiny ShareGPT-style video QA schema example.
- `results/data_reports/*.json`: data construction reports for targeted SFT and evidence SFT/DPO.
- `sample_cases/highres_broken_005_1/`: one representative Video-MME high-resolution failure case with a preview grid and sanitized case metadata.

## Not Included

- Qwen3-VL weights
- LoRA adapter weights
- raw Video-MME videos
- raw LLaVA-Video-178K videos
- full 10k / 2k training JSON files
- full prediction dumps

## Dataset Sources

- Video-MME: used for counting evaluation and error analysis.
- LLaVA-Video-178K: used for targeted SFT and evidence SFT/DPO data construction.

Before running scripts, update local paths such as `/path/to/Video-MME` and `/path/to/LLaVA-Video-178K` to your own dataset locations.

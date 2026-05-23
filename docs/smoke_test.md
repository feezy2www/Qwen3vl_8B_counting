# Qwen3-VL Video Smoke Test

This is the minimal reproducible entry point for the larger Qwen3-VL video understanding project. For the portfolio-style overview, see `QWEN3VL_VIDEO_PROJECT.md`.

## Scope

- Model: `Qwen/Qwen3-VL-8B-Instruct`
- Framework: LLaMA-Factory
- Template: `qwen3_vl_nothink`
- Environment: `qwen3vl_lf`
- GPU default: `CUDA_VISIBLE_DEVICES=3`
- Toy dataset: `data/qwen3vl_toy_video_qa.json`
- LoRA config: `examples/qwen3vl_smoke/qwen3vl_8b_lora_smoke.yaml`

## Commands

```bash
conda activate qwen3vl_lf
cd /path/to/LLaMA-Factory

CUDA_VISIBLE_DEVICES=3 llamafactory-cli version
CUDA_VISIBLE_DEVICES=3 python scripts/qwen3vl_smoke/run_video_infer.py
CUDA_VISIBLE_DEVICES=3 FORCE_TORCHRUN=1 NPROC_PER_NODE=1 llamafactory-cli train examples/qwen3vl_smoke/qwen3vl_8b_lora_smoke.yaml
CUDA_VISIBLE_DEVICES=3 python scripts/qwen3vl_smoke/run_whisper_transcribe.py
```

## Artifacts

- `outputs/qwen3vl_smoke/qwen3vl_video_infer.jsonl`
- `saves/qwen3-vl-8b/lora/toy-smoke/`
- `outputs/qwen3vl_smoke/whisper_transcript.json`
- `data/qwen3vl_toy_videos/*.mp4`
- `outputs/qwen3vl_smoke/environment.txt`

## Verified Results

- CUDA verified in `qwen3vl_lf`: Torch `2.6.0+cu124`, CUDA available on RTX 4090.
- LLaMA-Factory CLI verified: `llamafactory-cli version` reports `0.9.4`.
- Qwen3-VL video inference succeeded on `Qwen/Qwen3-VL-8B-Instruct`.
- LoRA smoke test succeeded for 5 steps and saved `adapter_model.safetensors`; train loss was `1.3893`.
- Whisper tiny ran on the audio track extracted from a toy video and wrote a non-empty transcript.

## Implementation Notes

The current LLaMA-Factory HF engine tried to pass Qwen3-VL `video_metadata` into `model.generate()`, which Transformers rejects. `src/llamafactory/chat/hf_engine.py` now skips that processor-only key after it has been used by the Qwen3-VL multimodal plugin.

The smoke script is intentionally lightweight and should be treated as an environment and pipeline check. The main project experiments live in:

- `examples/qwen3vl_targeted/`
- `examples/qwen3vl_evidence/`
- `scripts/qwen3vl_targeted/`
- `scripts/videomme/`

## Resume Bullet

Built a Qwen3-VL video understanding fine-tuning pipeline with LLaMA-Factory: prepared toy and targeted video QA data, validated Qwen3-VL-8B-Instruct video inference, ran LoRA SFT/DPO experiments, connected audio extraction plus Whisper transcription, and evaluated counting failures on Video-MME with taxonomy and evidence-based diagnostics.

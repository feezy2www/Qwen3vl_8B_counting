import json
import subprocess
from pathlib import Path

import torch
import whisper


ROOT = Path(__file__).resolve().parents[2]
VIDEO = ROOT / "data" / "qwen3vl_toy_videos" / "purple_triangle_with_audio.mp4"
AUDIO = ROOT / "outputs" / "qwen3vl_smoke" / "purple_triangle_audio.wav"
OUTPUT = ROOT / "outputs" / "qwen3vl_smoke" / "whisper_transcript.json"


def extract_audio() -> None:
    AUDIO.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(VIDEO),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(AUDIO),
        ],
        check=True,
    )


def main() -> None:
    extract_audio()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model("tiny", device=device)
    result = model.transcribe(str(AUDIO), fp16=(device == "cuda"), language="en")
    text = result.get("text", "").strip()
    payload = {
        "video": str(VIDEO.relative_to(ROOT)),
        "audio": str(AUDIO.relative_to(ROOT)),
        "model": "openai-whisper tiny",
        "device": device,
        "text": text,
        "segments": [
            {
                "start": round(segment["start"], 3),
                "end": round(segment["end"], 3),
                "text": segment["text"].strip(),
            }
            for segment in result.get("segments", [])
        ],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT}")
    print(text)


if __name__ == "__main__":
    main()

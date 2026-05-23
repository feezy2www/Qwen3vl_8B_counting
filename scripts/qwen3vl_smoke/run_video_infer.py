import json
import os
from pathlib import Path

from llamafactory.chat import ChatModel


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "qwen3vl_toy_video_qa.json"
OUTPUT = ROOT / "outputs" / "qwen3vl_smoke" / "qwen3vl_video_infer.jsonl"


def main() -> None:
    chat_model = ChatModel(
        {
            "model_name_or_path": "Qwen/Qwen3-VL-8B-Instruct",
            "template": "qwen3_vl_nothink",
            "infer_backend": "huggingface",
            "image_max_pixels": 65536,
            "video_max_pixels": 16384,
            "video_fps": 1.0,
            "video_maxlen": 4,
            "infer_dtype": "bfloat16",
            "trust_remote_code": True,
            "max_new_tokens": 64,
            "do_sample": False,
        }
    )

    sample = json.loads(DATASET.read_text(encoding="utf-8"))[0]
    question = os.environ.get("QWEN3VL_SMOKE_QUESTION", sample["messages"][0]["content"])
    video_path = Path(os.environ.get("QWEN3VL_SMOKE_VIDEO", ROOT / "data" / sample["videos"][0]))
    messages = [{"role": "user", "content": question}]
    responses = chat_model.chat(messages, videos=[str(video_path)], max_new_tokens=512, do_sample=False)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "model": "Qwen/Qwen3-VL-8B-Instruct",
                    "video": str(video_path),
                    "question": question,
                    "answer": responses[0].response_text,
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()

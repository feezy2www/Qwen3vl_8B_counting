import argparse
import json
import os
import re
import zipfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import pandas as pd

from llamafactory.chat import ChatModel


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path(os.environ.get("VIDEOMME_ROOT", "data/Video-MME"))
DEFAULT_OUTPUT = ROOT / "outputs" / "videomme" / "qwen3vl_8b_predictions.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Qwen3-VL zero-shot on Video-MME multiple-choice QA.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--adapter-name-or-path", "--adapter_name_or_path", dest="adapter_name_or_path", default=None)
    parser.add_argument("--template", default="qwen3_vl_nothink")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N unanswered examples.")
    parser.add_argument("--start", type=int, default=0, help="Start row offset in the parquet file.")
    parser.add_argument("--video-cache", type=Path, default=None, help="Directory for extracted mp4 files.")
    parser.add_argument("--video-fps", type=float, default=1.0)
    parser.add_argument("--video-maxlen", type=int, default=64)
    parser.add_argument("--video-max-pixels", type=int, default=16384)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--durations", nargs="+", default=None, help="Filter by duration, e.g. short medium.")
    parser.add_argument("--task-types", nargs="+", default=None, help="Filter by task_type, e.g. 'Counting Problem'.")
    parser.add_argument("--baseline-output", type=Path, default=None, help="Optional JSONL with baseline predictions.")
    return parser.parse_args()


def build_zip_index(data_root: Path) -> dict[str, tuple[Path, str]]:
    index: dict[str, tuple[Path, str]] = {}
    for zip_path in sorted(data_root.glob("videos_chunked_*.zip")):
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():
                if name.lower().endswith((".mp4", ".mkv", ".webm")):
                    index[Path(name).name] = (zip_path, name)

    return index


def ensure_video(video_id: str, data_root: Path, video_cache: Path, zip_index: dict[str, tuple[Path, str]]) -> Path:
    filename = f"{video_id}.mp4"
    candidates = [
        data_root / "data" / filename,
        data_root / "videos" / filename,
        video_cache / "data" / filename,
        video_cache / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    if filename not in zip_index:
        raise FileNotFoundError(f"Cannot find {filename} in extracted videos or videos_chunked_*.zip")

    zip_path, member = zip_index[filename]
    video_cache.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extract(member, video_cache)

    extracted = video_cache / member
    if not extracted.exists():
        raise FileNotFoundError(f"Extracted video is missing: {extracted}")

    return extracted


def make_prompt(row: pd.Series) -> str:
    options = "\n".join(str(option) for option in row["options"])
    return (
        "<video>\n"
        "Watch the video and answer the multiple-choice question.\n"
        f"Question: {row['question']}\n"
        f"Options:\n{options}\n"
        "Reply with only one letter: A, B, C, or D."
    )


def extract_choice(text: str) -> str:
    cleaned = text.strip()
    match = re.search(r"(?i)(?:^|[^A-Z])([ABCD])(?:[^A-Z]|$)", cleaned)
    return match.group(1).upper() if match else ""


def load_done(output: Path) -> set[str]:
    if not output.exists():
        return set()

    done: set[str] = set()
    with output.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                done.add(json.loads(line)["question_id"])

    return done


def load_baseline(output: Path | None) -> dict[str, dict]:
    if output is None or not output.exists():
        return {}

    rows = {}
    with output.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["question_id"])] = row

    return rows


def main() -> None:
    args = parse_args()
    parquet = args.data_root / "videomme" / "test-00000-of-00001.parquet"
    video_cache = args.video_cache or (args.data_root / "extracted")
    output = args.output

    df = pd.read_parquet(parquet)
    if args.durations:
        duration_set = {duration.lower() for duration in args.durations}
        df = df[df["duration"].astype(str).str.lower().isin(duration_set)]
    if args.task_types:
        task_type_set = set(args.task_types)
        df = df[df["task_type"].astype(str).isin(task_type_set)]
    if args.start:
        df = df.iloc[args.start :]

    done = load_done(output)
    baseline = load_baseline(args.baseline_output)
    zip_index = build_zip_index(args.data_root)

    model_config = {
            "model_name_or_path": args.model,
            "template": args.template,
            "infer_backend": "huggingface",
            "image_max_pixels": 65536,
            "video_max_pixels": args.video_max_pixels,
            "video_fps": args.video_fps,
            "video_maxlen": args.video_maxlen,
            "infer_dtype": "bfloat16",
            "trust_remote_code": True,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
    }
    if args.adapter_name_or_path:
        model_config["adapter_name_or_path"] = args.adapter_name_or_path

    chat_model = ChatModel(model_config)

    output.parent.mkdir(parents=True, exist_ok=True)
    total = correct = processed = 0

    with output.open("a", encoding="utf-8") as f:
        for _, row in df.iterrows():
            question_id = str(row["question_id"])
            if question_id in done:
                continue
            if args.limit is not None and processed >= args.limit:
                break

            video_path = ensure_video(str(row["videoID"]), args.data_root, video_cache, zip_index)
            prompt = make_prompt(row)
            response = chat_model.chat(
                [{"role": "user", "content": prompt}],
                videos=[str(video_path)],
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )[0].response_text
            pred = extract_choice(response)
            answer = str(row["answer"]).strip().upper()
            is_correct = pred == answer

            record = {
                "question_id": question_id,
                "video_id": str(row["video_id"]),
                "videoID": str(row["videoID"]),
                "duration": str(row["duration"]),
                "domain": str(row["domain"]),
                "sub_category": str(row["sub_category"]),
                "task_type": str(row["task_type"]),
                "question": str(row["question"]),
                "options": list(row["options"]),
                "answer": answer,
                "prediction": pred,
                "response": response,
                "correct": is_correct,
                "video_path": str(video_path),
            }
            if question_id in baseline:
                base_row = baseline[question_id]
                record["baseline_prediction"] = base_row.get("prediction")
                record["baseline_correct"] = bool(base_row.get("correct"))
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

            processed += 1
            total += 1
            correct += int(is_correct)
            print(
                f"[{processed}] {question_id} pred={pred or 'NA'} answer={answer} "
                f"running_acc={correct / total:.4f}",
                flush=True,
            )

    all_rows = []
    if output.exists():
        with output.open("r", encoding="utf-8") as f:
            all_rows = [json.loads(line) for line in f if line.strip()]

    if all_rows:
        metrics = {
            "num_examples": len(all_rows),
            "accuracy": sum(bool(row["correct"]) for row in all_rows) / len(all_rows),
            "output": str(output),
        }
        metrics_path = output.with_suffix(".metrics.json")
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

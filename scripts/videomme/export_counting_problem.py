import csv
import json
import os
import zipfile
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("VIDEOMME_ROOT", "data/Video-MME"))
PARQUET = DATA_ROOT / "videomme" / "test-00000-of-00001.parquet"
OUTPUT_DIR = ROOT / "data" / "Video-MME-counting"


def build_zip_index() -> dict[str, str]:
    index = {}
    for zip_path in sorted(DATA_ROOT.glob("videos_chunked_*.zip")):
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():
                if member.lower().endswith((".mp4", ".mkv", ".webm")):
                    index[Path(member).name] = zip_path.name

    return index


def find_video(video_id: str) -> Path | None:
    candidates = [
        DATA_ROOT / "extracted" / "data" / f"{video_id}.mp4",
        DATA_ROOT / "data" / f"{video_id}.mp4",
        OUTPUT_DIR / "videos" / f"{video_id}.mp4",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    return None


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    video_link_dir = OUTPUT_DIR / "videos"
    video_link_dir.mkdir(exist_ok=True)

    df = pd.read_parquet(PARQUET)
    rows = df[df["task_type"] == "Counting Problem"].copy()
    zip_index = build_zip_index()
    records = []

    for _, row in rows.iterrows():
        video_id = str(row["videoID"])
        source_video = find_video(video_id)
        link_path = video_link_dir / f"{video_id}.mp4"
        if source_video is not None and not link_path.exists():
            link_path.symlink_to(source_video)

        records.append(
            {
                "question_id": str(row["question_id"]),
                "video_id": str(row["video_id"]),
                "videoID": video_id,
                "duration": str(row["duration"]),
                "domain": str(row["domain"]),
                "sub_category": str(row["sub_category"]),
                "url": str(row["url"]),
                "question": str(row["question"]),
                "options": list(row["options"]),
                "answer": str(row["answer"]),
                "video_path": str(link_path) if link_path.exists() else "",
                "source_video_path": str(source_video) if source_video is not None else "",
                "zip_file": zip_index.get(f"{video_id}.mp4", ""),
            }
        )

    json_path = OUTPUT_DIR / "counting_problem.json"
    json_path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    jsonl_path = OUTPUT_DIR / "counting_problem.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    csv_path = OUTPUT_DIR / "counting_problem.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "question_id",
                "video_id",
                "videoID",
                "duration",
                "domain",
                "sub_category",
                "answer",
                "question",
                "options",
                "video_path",
                "zip_file",
            ],
        )
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["options"] = " | ".join(record["options"])
            writer.writerow({key: row[key] for key in writer.fieldnames})

    existing = sum(1 for record in records if record["video_path"])
    summary = {
        "num_examples": len(records),
        "num_unique_videos": len({record["videoID"] for record in records}),
        "num_examples_with_video_link": existing,
        "num_missing_video_link": len(records) - existing,
        "by_duration": rows.groupby("duration").size().to_dict(),
        "output_dir": str(OUTPUT_DIR),
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    readme = f"""# Video-MME Counting Problem

This folder contains the `Counting Problem` subset exported from Video-MME for inspection and follow-up experiments.

- Examples: {summary["num_examples"]}
- Unique videos: {summary["num_unique_videos"]}
- Examples with local video symlink: {summary["num_examples_with_video_link"]}
- Missing local video symlink: {summary["num_missing_video_link"]}

Files:

- `counting_problem.json`: readable JSON.
- `counting_problem.jsonl`: one example per line.
- `counting_problem.csv`: spreadsheet-friendly view.
- `summary.json`: counts and split summary.
- `videos/`: symlinks to already-extracted local videos when available.

The video files are symlinks rather than copies, so this folder stays small.
If a `video_path` is empty, check its `zip_file` field and extract that Video-MME zip chunk first.
"""
    (OUTPUT_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

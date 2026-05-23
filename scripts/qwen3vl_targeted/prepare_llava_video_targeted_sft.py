import argparse
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path


DEFAULT_SOURCE = Path(os.environ.get("LLAVA_VIDEO_178K_ROOT", "data/LLaVA-Video-178K/0_30_s_academic_v0_1"))
DEFAULT_OUTPUT = Path("data/qwen3vl_llava_video_targeted_10k.json")

CATEGORY_KEYWORDS = {
    "counting": [
        "how many",
        "number of",
        "count",
        "counting",
        "times",
        "how often",
        "how much",
    ],
    "temporal": [
        "first",
        "second",
        "before",
        "after",
        "then",
        "next",
        "finally",
        "start",
        "end",
        "begin",
        "order",
        "sequence",
        "while",
        "during",
    ],
    "sports_action": [
        "score",
        "player",
        "team",
        "ball",
        "basketball",
        "football",
        "soccer",
        "tennis",
        "baseball",
        "athlete",
        "sport",
        "game",
        "match",
        "run",
        "jump",
        "throw",
        "catch",
        "hit",
        "kick",
    ],
    "ocr_detail": [
        "text",
        "sign",
        "word",
        "letter",
        "written",
        "read",
        "label",
        "logo",
        "number",
        "color",
        "wearing",
        "visible",
    ],
}

TARGET_COUNTS = {
    "counting": 3500,
    "temporal": 2000,
    "sports_action": 2000,
    "ocr_detail": 1500,
    "general": 1000,
}

SOURCE_FILES = [
    "0_30_s_academic_oe_v0_1_qa_processed.json",
    "0_30_s_academic_mc_v0_1_qa_processed.json",
    "0_30_s_academic_v0_1_cap_processed.json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build targeted Qwen3-VL SFT data from LLaVA-Video-178K.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=10_000)
    parser.add_argument("--strict-video-exists", action="store_true")
    parser.add_argument("--report", type=Path, default=Path("outputs/qwen3vl_targeted_sft/data_report.json"))
    return parser.parse_args()


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def has_keyword(text: str, keyword: str) -> bool:
    if " " in keyword:
        return keyword in text

    return re.search(rf"\b{re.escape(keyword)}\b", text) is not None


def categorize(text: str) -> str:
    norm = normalize_text(text)
    for category in ["counting", "sports_action", "temporal", "ocr_detail"]:
        if any(has_keyword(norm, keyword) for keyword in CATEGORY_KEYWORDS[category]):
            return category

    return "general"


def convert_role(role: str) -> str:
    if role == "human":
        return "user"
    if role == "gpt":
        return "assistant"
    raise ValueError(f"Unexpected role: {role}")


def convert_sample(sample: dict, source_dir: Path, source_file: str) -> dict | None:
    video_rel = sample.get("video")
    if not video_rel:
        return None

    video_path = source_dir / video_rel
    messages = []
    user_texts = []
    for turn in sample.get("conversations", []):
        role = convert_role(turn["from"])
        content = str(turn["value"]).replace("<image>", "<video>").strip()
        if role == "user":
            user_texts.append(content)

        messages.append({"role": role, "content": content})

    if not messages or messages[0]["role"] != "user":
        return None

    category = categorize("\n".join(user_texts))
    return {
        "messages": messages,
        "videos": [str(video_path)],
        "metadata": {
            "source": "LLaVA-Video-178K/0_30_s_academic_v0_1",
            "source_file": source_file,
            "source_id": str(sample.get("id", "")),
            "video": video_rel,
            "target_category": category,
            "video_exists": video_path.exists(),
        },
    }


def load_candidates(source_dir: Path) -> dict[str, list[dict]]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for source_file in SOURCE_FILES:
        path = source_dir / source_file
        data = json.loads(path.read_text(encoding="utf-8"))
        for sample in data:
            converted = convert_sample(sample, source_dir, source_file)
            if converted is not None:
                buckets[converted["metadata"]["target_category"]].append(converted)

    return buckets


def select_samples(buckets: dict[str, list[dict]], max_samples: int, seed: int, strict_video_exists: bool) -> list[dict]:
    rng = random.Random(seed)
    selected = []
    selected_keys = set()

    for category, items in buckets.items():
        rng.shuffle(items)

    for category, target in TARGET_COUNTS.items():
        for item in buckets.get(category, []):
            if strict_video_exists and not item["metadata"]["video_exists"]:
                continue

            key = (item["metadata"]["source_file"], item["metadata"]["source_id"], item["metadata"]["video"])
            if key in selected_keys:
                continue

            selected.append(item)
            selected_keys.add(key)
            if sum(1 for sample in selected if sample["metadata"]["target_category"] == category) >= target:
                break

    if len(selected) < max_samples:
        leftovers = [
            item
            for items in buckets.values()
            for item in items
            if (item["metadata"]["source_file"], item["metadata"]["source_id"], item["metadata"]["video"]) not in selected_keys
            and (item["metadata"]["video_exists"] or not strict_video_exists)
        ]
        rng.shuffle(leftovers)
        for item in leftovers:
            selected.append(item)
            if len(selected) >= max_samples:
                break

    rng.shuffle(selected)
    return selected[:max_samples]


def main() -> None:
    args = parse_args()
    buckets = load_candidates(args.source_dir)
    selected = select_samples(buckets, args.max_samples, args.seed, args.strict_video_exists)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    train_samples = [{"messages": sample["messages"], "videos": sample["videos"]} for sample in selected]
    args.output.write_text(json.dumps(train_samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = {
        "output": str(args.output),
        "num_samples": len(selected),
        "strict_video_exists": args.strict_video_exists,
        "bucket_candidates": {category: len(items) for category, items in sorted(buckets.items())},
        "selected_categories": {},
        "selected_source_files": {},
        "missing_videos": sum(1 for sample in selected if not sample["metadata"]["video_exists"]),
    }
    for sample in selected:
        category = sample["metadata"]["target_category"]
        source_file = sample["metadata"]["source_file"]
        report["selected_categories"][category] = report["selected_categories"].get(category, 0) + 1
        report["selected_source_files"][source_file] = report["selected_source_files"].get(source_file, 0) + 1

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

import argparse
import hashlib
import json
import os
import random
import re
from pathlib import Path


DEFAULT_SOURCE = Path(os.environ.get("LLAVA_VIDEO_178K_ROOT", "data/LLaVA-Video-178K/0_30_s_academic_v0_1"))
DEFAULT_SFT_OUTPUT = Path("data/qwen3vl_llava_video_evidence_attr_event_2k.json")
DEFAULT_DPO_OUTPUT = Path("data/qwen3vl_llava_video_evidence_attr_event_dpo_2k.json")
DEFAULT_REPORT = Path("outputs/qwen3vl_evidence_sft_dpo/data_report.json")

SOURCE_FILES = [
    "0_30_s_academic_oe_v0_1_qa_processed.json",
    "0_30_s_academic_mc_v0_1_qa_processed.json",
    "0_30_s_academic_v0_1_cap_processed.json",
]

ATTRIBUTE_KEYWORDS = {
    "red",
    "blue",
    "green",
    "yellow",
    "black",
    "white",
    "wearing",
    "holding",
    "visible",
    "first",
    "last",
    "end",
    "beginning",
    "above",
    "below",
    "left",
    "right",
    "on the table",
    "in the background",
    "at the end",
    "in the first",
    "second half",
}

EVENT_KEYWORDS = {
    "how many times",
    "times",
    "appear",
    "appears",
    "introduced",
    "take out",
    "took out",
    "score",
    "scores",
    "goal",
    "goals",
    "hit",
    "shot",
    "shots",
    "jump",
    "jumps",
    "created",
    "finished",
    "overtaken",
}

COUNTING_KEYWORDS = {
    "how many",
    "number of",
    "count",
    "times",
}

NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build structured evidence SFT/DPO data from LLaVA-Video-178K.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--sft-output", type=Path, default=DEFAULT_SFT_OUTPUT)
    parser.add_argument("--dpo-output", type=Path, default=DEFAULT_DPO_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--max-sft-samples", type=int, default=2000)
    parser.add_argument("--max-dpo-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict-video-exists", action="store_true", default=True)
    parser.add_argument(
        "--rejected-mode",
        choices=["hard", "easy"],
        default="hard",
        help="easy uses an obviously unreliable rejected explanation; hard only changes the wrong count/answer.",
    )
    return parser.parse_args()


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def has_any(text: str, keywords: set[str]) -> bool:
    for keyword in keywords:
        if " " in keyword:
            if keyword in text:
                return True
        elif re.search(rf"\b{re.escape(keyword)}\b", text):
            return True
    return False


def infer_count_type(question: str) -> str | None:
    lowered = norm(question)
    if not has_any(lowered, COUNTING_KEYWORDS):
        return None
    if has_any(lowered, ATTRIBUTE_KEYWORDS):
        return "attribute_constrained_count"
    if has_any(lowered, EVENT_KEYWORDS):
        return "event_count"
    return None


def extract_question_text(text: str) -> str:
    text = text.replace("<image>", "").replace("<video>", "").strip()
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"(?i)^[ABCD][\).：:]\s*", stripped):
            continue
        if re.match(r"(?i)^please\s+", stripped):
            continue
        lines.append(line)
    text = "\n".join(lines)
    return text


def extract_options(question: str) -> list[str]:
    return re.findall(r"(?m)([ABCD]\.\s*[^\n]+)", question)


def build_pseudo_options(final_count: int, key: str) -> tuple[list[str], str]:
    """Create stable MC options for open-ended counting samples."""
    digest = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16)
    offsets = [-2, -1, 1, 2, 3, -3, 4, -4]
    counts = [final_count]
    for offset in offsets:
        value = final_count + offset
        if value >= 0 and value not in counts:
            counts.append(value)
        if len(counts) == 4:
            break

    value = 0
    while len(counts) < 4:
        if value not in counts:
            counts.append(value)
        value += 1

    correct_index = digest % 4
    ordered = [None] * 4
    ordered[correct_index] = final_count
    distractors = [count for count in counts if count != final_count]
    rng = random.Random(digest)
    rng.shuffle(distractors)
    for idx in range(4):
        if ordered[idx] is None:
            ordered[idx] = distractors.pop()

    letters = "ABCD"
    return [f"{letter}. {count}" for letter, count in zip(letters, ordered)], letters[correct_index]


def append_options(question: str, options: list[str]) -> str:
    if extract_options(question):
        return question
    return question.rstrip() + "\n" + "\n".join(options)


def extract_answer_letter(answer: str) -> str | None:
    answer = answer.strip()
    match = re.search(r"(?i)(?:^|[^A-Z])([ABCD])(?:[^A-Z]|$)", answer)
    return match.group(1).upper() if match else None


def extract_count(answer: str, options: list[str], answer_letter: str | None) -> int | None:
    candidates = []
    if answer_letter and options:
        idx = "ABCD".find(answer_letter)
        if 0 <= idx < len(options):
            candidates.append(options[idx])
    candidates.append(answer)

    for text in candidates:
        match = re.search(r"[-+]?\d+", text)
        if match:
            return int(match.group(0))
        lowered = text.lower()
        for word, value in NUMBER_WORDS.items():
            if re.search(rf"\b{word}\b", lowered):
                return value
    return None


def target_from_question(question: str) -> str:
    cleaned = extract_question_text(question)
    cleaned = re.sub(r"(?i)^according to the video,\s*", "", cleaned)
    cleaned = re.sub(r"(?i)^in the video,\s*", "", cleaned)
    return cleaned.rstrip("?")


def constraints_from_question(question: str, count_type: str) -> list[str]:
    lowered = norm(question)
    constraints = []
    for keyword in sorted(ATTRIBUTE_KEYWORDS):
        if keyword in lowered:
            constraints.append(keyword)
    if count_type == "event_count":
        constraints.append("count each event occurrence once")
    if not constraints:
        constraints.append("none")
    return constraints[:6]


def evidence_json(count_type: str, question: str, answer_text: str, answer_letter: str | None, options: list[str]) -> str:
    final_count = extract_count(answer_text, options, answer_letter)
    payload = {
        "count_type": count_type,
        "target": target_from_question(question),
        "constraints": constraints_from_question(question, count_type),
        "evidence": [
            {
                "time": "unknown",
                "observation": "The source annotation supports this count, but frame-level timestamps are not provided.",
                "count_delta": final_count if isinstance(final_count, int) else None,
            }
        ],
        "final_count": final_count,
        "answer": answer_letter or "",
    }
    return json.dumps(payload, ensure_ascii=False)


def rejected_json(count_type: str, question: str, answer_letter: str | None, options: list[str], mode: str) -> str:
    candidates = [letter for letter in "ABCD" if letter != answer_letter]
    digest = int(hashlib.md5((question + str(answer_letter)).encode("utf-8")).hexdigest(), 16)
    wrong_answer = candidates[digest % len(candidates)]
    wrong_count = extract_count("", options, wrong_answer)
    if wrong_count is None:
        correct_count = extract_count("", options, answer_letter)
        if correct_count is None:
            correct_count = 0
        wrong_count = correct_count + 1
    payload = {
        "count_type": count_type,
        "target": target_from_question(question),
        "constraints": constraints_from_question(question, count_type),
        "evidence": [
            {
                "time": "unknown",
                "observation": (
                    "This response does not provide reliable evidence and may double-count or miss events."
                    if mode == "easy"
                    else "The source annotation supports this count, but frame-level timestamps are not provided."
                ),
                "count_delta": wrong_count if isinstance(wrong_count, int) else None,
            }
        ],
        "final_count": wrong_count,
        "answer": wrong_answer,
    }
    return json.dumps(payload, ensure_ascii=False)


def convert_role(role: str) -> str:
    if role == "human":
        return "user"
    if role == "gpt":
        return "assistant"
    raise ValueError(f"Unexpected role: {role}")


def iter_turn_pairs(sample: dict) -> list[tuple[str, str]]:
    conv = sample.get("conversations", [])
    pairs = []
    for idx in range(0, len(conv) - 1, 2):
        if conv[idx].get("from") != "human" or conv[idx + 1].get("from") != "gpt":
            continue
        pairs.append((str(conv[idx]["value"]), str(conv[idx + 1]["value"])))
    return pairs


def build_prompt(question: str, count_type: str) -> str:
    question = question.replace("<image>", "<video>").strip()
    if "<video>" not in question:
        question = "<video>\n" + question
    return (
        f"{question}\n"
        "Solve this as a structured video counting task. Return only a valid JSON object with keys "
        "count_type, target, constraints, evidence, final_count, answer. "
        f"Use count_type=\"{count_type}\"."
    )


def collect_examples(source_dir: Path, strict_video_exists: bool, rejected_mode: str) -> list[dict]:
    examples = []
    for source_file in SOURCE_FILES:
        data = json.loads((source_dir / source_file).read_text(encoding="utf-8"))
        for sample in data:
            video_rel = sample.get("video")
            if not video_rel:
                continue
            video_path = source_dir / video_rel
            if strict_video_exists and not video_path.exists():
                continue
            for question, answer_text in iter_turn_pairs(sample):
                count_type = infer_count_type(question)
                if count_type is None:
                    continue
                options = extract_options(question)
                answer_letter = extract_answer_letter(answer_text)
                final_count = extract_count(answer_text, options, answer_letter)
                if options:
                    if answer_letter is None:
                        continue
                else:
                    if final_count is None:
                        continue
                    options, answer_letter = build_pseudo_options(final_count, question + "\n" + answer_text)
                    question = append_options(question, options)

                chosen = evidence_json(count_type, question, answer_text, answer_letter, options)
                try:
                    parsed = json.loads(chosen)
                except Exception:
                    continue
                if parsed.get("final_count") is None:
                    continue
                if parsed.get("answer") not in {"A", "B", "C", "D"}:
                    continue
                prompt = build_prompt(question, count_type)
                examples.append(
                    {
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": chosen},
                        ],
                        "videos": [str(video_path)],
                        "metadata": {
                            "source": "LLaVA-Video-178K/0_30_s_academic_v0_1",
                            "source_file": source_file,
                            "source_id": str(sample.get("id", "")),
                            "video": video_rel,
                            "count_type": count_type,
                            "answer_letter": answer_letter,
                            "has_options": bool(options),
                        },
                            "dpo": {
                                "conversations": [{"from": "human", "value": prompt}],
                                "chosen": {"from": "gpt", "value": chosen},
                                "rejected": {
                                    "from": "gpt",
                                    "value": rejected_json(count_type, question, answer_letter, options, rejected_mode),
                                },
                                "videos": [str(video_path)],
                            },
                        }
                    )
    return examples


def balanced_select(examples: list[dict], max_samples: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    buckets = {
        "attribute_constrained_count": [ex for ex in examples if ex["metadata"]["count_type"] == "attribute_constrained_count"],
        "event_count": [ex for ex in examples if ex["metadata"]["count_type"] == "event_count"],
    }
    for items in buckets.values():
        rng.shuffle(items)

    per_type = max_samples // 2
    selected = buckets["attribute_constrained_count"][:per_type] + buckets["event_count"][:per_type]
    if len(selected) < max_samples:
        used = {id(ex) for ex in selected}
        leftovers = [ex for ex in examples if id(ex) not in used]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: max_samples - len(selected)])
    rng.shuffle(selected)
    return selected[:max_samples]


def main() -> None:
    args = parse_args()
    examples = collect_examples(args.source_dir, args.strict_video_exists, args.rejected_mode)
    sft_selected = balanced_select(examples, args.max_sft_samples, args.seed)
    dpo_candidates = [
        ex
        for ex in examples
        if ex["metadata"]["answer_letter"] in {"A", "B", "C", "D"}
        and json.loads(ex["messages"][-1]["content"]).get("final_count") is not None
    ]
    dpo_selected = balanced_select(dpo_candidates, args.max_dpo_samples, args.seed + 1)

    args.sft_output.parent.mkdir(parents=True, exist_ok=True)
    args.dpo_output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    sft_payload = [{"messages": ex["messages"], "videos": ex["videos"]} for ex in sft_selected]
    dpo_payload = [ex["dpo"] for ex in dpo_selected]
    args.sft_output.write_text(json.dumps(sft_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.dpo_output.write_text(json.dumps(dpo_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def counts(items: list[dict]) -> dict:
        out = {}
        for ex in items:
            key = ex["metadata"]["count_type"]
            out[key] = out.get(key, 0) + 1
        return out

    report = {
        "source_dir": str(args.source_dir),
        "sft_output": str(args.sft_output),
        "dpo_output": str(args.dpo_output),
        "num_candidates": len(examples),
        "num_dpo_candidates": len(dpo_candidates),
        "num_sft_samples": len(sft_selected),
        "num_dpo_samples": len(dpo_selected),
        "candidate_counts": counts(examples),
        "sft_counts": counts(sft_selected),
        "dpo_counts": counts(dpo_selected),
        "strict_video_exists": args.strict_video_exists,
        "rejected_mode": args.rejected_mode,
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

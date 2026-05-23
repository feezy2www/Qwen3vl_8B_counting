import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from llamafactory.chat import ChatModel


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "data" / "Video-MME-counting" / "typed_eval" / "attribute_event_combined.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "videomme" / "counting_structured" / "predictions.jsonl"


DIRECT_PROMPT = (
    "<video>\n"
    "Watch the video and answer the multiple-choice question.\n"
    "Question: {question}\n"
    "Options:\n{options}\n"
    "Reply with only one letter: A, B, C, or D."
)

STRUCTURED_PROMPT = (
    "<video>\n"
    "Watch the video and solve the counting question using structured evidence.\n"
    "Question: {question}\n"
    "Options:\n{options}\n"
    "Return only a valid JSON object with these keys: "
    "count_type, target, constraints, evidence, final_count, answer. "
    "The answer value must be one of A, B, C, or D. "
    "The evidence value must be a list of at most 5 objects with time, observation, and count_delta. "
    "Do not repeat identical timestamps or duplicate the same event. "
    "The final_count must match the selected option whenever the option contains a number."
)

ATTRIBUTE_PROMPT = (
    "<video>\n"
    "This is an attribute-constrained counting question. First identify the target, then apply all constraints "
    "such as color, position, time segment, or visible state before counting.\n"
    "Question: {question}\n"
    "Options:\n{options}\n"
    "Return only a valid JSON object with keys count_type, target, constraints, evidence, final_count, answer. "
    "Use count_type=\"attribute_constrained_count\" and answer must be A, B, C, or D. "
    "Use at most 5 evidence items and do not count objects that do not satisfy the attribute constraints."
)

EVENT_PROMPT = (
    "<video>\n"
    "This is an event counting question. Split the video into temporal segments, count each event occurrence once, "
    "and avoid double-counting the same event.\n"
    "Question: {question}\n"
    "Options:\n{options}\n"
    "Return only a valid JSON object with keys count_type, target, constraints, evidence, final_count, answer. "
    "Use count_type=\"event_count\" and answer must be A, B, C, or D. "
    "Use at most 5 evidence items, merge duplicate observations, and keep events in temporal order."
)

PLANNER_LEDGER_PROMPT = (
    "<video>\n"
    "Solve this as a visual evidence collection task, not as a guess. "
    "First make a compact question plan, then maintain a brief counting ledger, then choose the option.\n"
    "Question: {question}\n"
    "Options:\n{options}\n"
    "Return only a valid JSON object with these keys: plan, ledger, final_count, answer. "
    "The plan must include count_type, target, constraints, temporal_scope, and risks. "
    "Keep every plan field short. The ledger must be a list of at most 4 visual evidence objects. "
    "Use aggregate ledger items when many similar objects or events are visible; do not enumerate every instance. "
    "Each ledger item must include "
    "time, visible_target, matched_constraints, new_count_delta, and reason. "
    "Keep reason under 12 words. Use new_count_delta=0 for observations that should not increase the count. "
    "Do not duplicate the same object or event. The answer must be A, B, C, or D. final_count "
    "must match the selected option whenever the option contains a number."
)

PLANNER_LEDGER_VERIFIER_PROMPT = (
    "<video>\n"
    "Solve this counting question with explicit visual evidence and verification. "
    "Do not answer directly. Build a plan, collect a counting ledger, verify common counting errors, "
    "then choose the final option.\n"
    "Question: {question}\n"
    "Options:\n{options}\n"
    "Return only a valid JSON object with these keys: plan, ledger, verification, final_count, answer. "
    "The plan must include count_type, target, constraints, temporal_scope, and risks. "
    "Keep every plan field short. "
    "For attribute-constrained counts, verify that every counted item satisfies all attributes. "
    "For event counts, verify that each event is complete and counted once. "
    "For identity counts, verify that repeated appearances are not double-counted. "
    "The ledger must be a list of at most 4 visual evidence objects with time, visible_target, "
    "matched_constraints, new_count_delta, and reason. "
    "Use aggregate ledger items when many similar objects or events are visible; do not enumerate every instance. "
    "Keep reason under 12 words. "
    "The verification object must include duplicate_check, constraint_check, event_completion_check, "
    "count_sum, option_match, and answer. "
    "The answer must be A, B, C, or D. final_count must equal the sum of ledger new_count_delta values "
    "when the evidence is countable, and must match the selected option whenever the option contains a number."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Qwen3-VL on typed Video-MME counting prompts.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--adapter-name-or-path", "--adapter_name_or_path", dest="adapter_name_or_path", default=None)
    parser.add_argument(
        "--prompt-mode",
        choices=[
            "direct",
            "structured_evidence",
            "taxonomy_router",
            "planner_ledger",
            "planner_ledger_verifier",
        ],
        default="direct",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video-fps", type=float, default=1.0)
    parser.add_argument("--video-maxlen", type=int, default=64)
    parser.add_argument("--video-max-pixels", type=int, default=16384)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows


def format_options(options: list[str]) -> str:
    return "\n".join(str(option) for option in options)


def make_prompt(case: dict, prompt_mode: str) -> str:
    values = {"question": case["question"], "options": format_options(case["options"])}
    if prompt_mode == "direct":
        return DIRECT_PROMPT.format(**values)
    if prompt_mode == "structured_evidence":
        return STRUCTURED_PROMPT.format(**values)
    if prompt_mode == "planner_ledger":
        return PLANNER_LEDGER_PROMPT.format(**values)
    if prompt_mode == "planner_ledger_verifier":
        return PLANNER_LEDGER_VERIFIER_PROMPT.format(**values)
    if case.get("counting_type") == "attribute_constrained_count":
        return ATTRIBUTE_PROMPT.format(**values)
    if case.get("counting_type") == "event_count":
        return EVENT_PROMPT.format(**values)
    return STRUCTURED_PROMPT.format(**values)


def extract_json(text: str) -> dict | None:
    cleaned = re.sub(r"(?is)<think>.*?</think>", " ", text).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()

    candidates = [cleaned]
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if match:
        candidates.append(match.group(0))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def normalize_choice(value: object) -> str:
    answer = str(value or "").strip().upper()
    if answer in {"A", "B", "C", "D"}:
        return answer

    match = re.search(r"(?i)(?:^|\bOPTION\s*|\bANSWER\s*:?\s*|\()([ABCD])(?:\b|[.)：:])", answer)
    if match:
        return match.group(1).upper()
    return ""


def extract_choice(text: str, parsed: dict | None) -> str:
    if parsed is not None:
        answer = normalize_choice(parsed.get("answer", ""))
        if answer:
            return answer

    cleaned = re.sub(r"(?is)<think>.*?</think>", " ", text.strip())
    for pattern in (
        r"(?i)\b(?:answer|option|choice)\s*(?:is|:)?\s*([ABCD])\b",
        r"(?i)(?:^|[^A-Z])([ABCD])(?:[.)：:]|\s*$)",
    ):
        match = re.search(pattern, cleaned)
        if match:
            return match.group(1).upper()
    return ""


def option_number(options: list[str], answer: str) -> int | None:
    idx = "ABCD".find(answer)
    if idx < 0 or idx >= len(options):
        return None
    text = options[idx]
    match = re.search(r"[-+]?\d+", text)
    if match:
        return int(match.group(0))

    words = {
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
    lowered = text.lower()
    for word, value in words.items():
        if re.search(rf"\b{word}\b", lowered):
            return value
    return None


def count_consistent(parsed: dict | None, options: list[str], pred: str) -> bool | None:
    if parsed is None or "final_count" not in parsed or pred not in {"A", "B", "C", "D"}:
        return None
    option_value = option_number(options, pred)
    if option_value is None:
        return None
    try:
        final_count = int(parsed["final_count"])
    except Exception:
        return None
    return final_count == option_value


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["question_id"] for line in path.open(encoding="utf-8") if line.strip()}


def summarize(rows: list[dict]) -> dict:
    by_type = defaultdict(list)
    for row in rows:
        by_type[row.get("counting_type", "unknown")].append(row)

    def stats(group: list[dict]) -> dict:
        total = len(group)
        json_rows = [row for row in group if row.get("json_parse_success")]
        consistency_rows = [row for row in group if row.get("answer_count_consistent") is not None]
        fixed = sum((not row.get("base_correct", False)) and row["correct"] for row in group)
        broken = sum(row.get("base_correct", False) and (not row["correct"]) for row in group)
        return {
            "total": total,
            "correct": sum(row["correct"] for row in group),
            "accuracy": sum(row["correct"] for row in group) / total if total else 0.0,
            "fixed_vs_base": fixed,
            "broken_vs_base": broken,
            "json_parse_success": len(json_rows),
            "json_parse_rate": len(json_rows) / total if total else 0.0,
            "count_consistency_available": len(consistency_rows),
            "count_consistency_rate": (
                sum(row["answer_count_consistent"] for row in consistency_rows) / len(consistency_rows)
                if consistency_rows
                else 0.0
            ),
        }

    return {
        "overall": stats(rows),
        "by_type": {counting_type: stats(group) for counting_type, group in sorted(by_type.items())},
    }


def main() -> None:
    args = parse_args()
    cases = read_jsonl(args.manifest)
    if args.limit is not None:
        cases = cases[: args.limit]

    model_config = {
        "model_name_or_path": args.model,
        "template": "qwen3_vl_nothink",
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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.output)

    with args.output.open("a", encoding="utf-8") as f:
        for idx, case in enumerate(cases, start=1):
            if case["question_id"] in done:
                continue
            response = chat_model.chat(
                [{"role": "user", "content": make_prompt(case, args.prompt_mode)}],
                videos=[case["video_path"]],
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )[0].response_text
            parsed = extract_json(response)
            pred = extract_choice(response, parsed)
            record = {
                **case,
                "prompt_mode": args.prompt_mode,
                "adapter_name_or_path": args.adapter_name_or_path,
                "prediction": pred,
                "response": response,
                "parsed_response": parsed,
                "json_parse_success": parsed is not None,
                "answer_count_consistent": count_consistent(parsed, case["options"], pred),
                "correct": pred == str(case["answer"]).strip().upper(),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"[{idx}/{len(cases)}] {case['question_id']} type={case.get('counting_type')} "
                f"pred={pred or 'NA'} answer={case['answer']} correct={record['correct']}",
                flush=True,
            )

    rows = read_jsonl(args.output)
    summary = {
        "output": str(args.output),
        "manifest": str(args.manifest),
        "prompt_mode": args.prompt_mode,
        "adapter_name_or_path": args.adapter_name_or_path,
        "video_fps": args.video_fps,
        "video_maxlen": args.video_maxlen,
        "video_max_pixels": args.video_max_pixels,
        **summarize(rows),
    }
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

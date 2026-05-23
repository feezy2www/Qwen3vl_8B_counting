import argparse
import json
from collections import Counter
from pathlib import Path


DEFAULT_SFT = Path("data/qwen3vl_llava_video_evidence_attr_event_2k.json")
DEFAULT_DPO = Path("data/qwen3vl_llava_video_evidence_attr_event_dpo_2k.json")
DEFAULT_REPORT = Path("outputs/qwen3vl_evidence_sft_dpo/validation_report.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate structured evidence SFT/DPO data.")
    parser.add_argument("--sft", type=Path, default=DEFAULT_SFT)
    parser.add_argument("--dpo", type=Path, default=DEFAULT_DPO)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def load_json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_payload(text: str) -> dict | None:
    try:
        payload = json.loads(text)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def validate_payload(payload: dict | None) -> list[str]:
    errors = []
    if payload is None:
        return ["bad_json"]
    if payload.get("answer") not in {"A", "B", "C", "D"}:
        errors.append("bad_answer")
    if payload.get("final_count") is None:
        errors.append("final_count_null")
    if payload.get("count_type") not in {"attribute_constrained_count", "event_count"}:
        errors.append("bad_count_type")
    evidence = payload.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        errors.append("bad_evidence")
    return errors


def check_video_paths(paths: list[str]) -> list[str]:
    errors = []
    for path in paths:
        if "Video-MME" in path:
            errors.append("videomme_path")
        if not Path(path).exists():
            errors.append("missing_video")
    return errors


def summarize_sft(rows: list[dict]) -> dict:
    errors = Counter()
    count_types = Counter()
    answers = Counter()
    for row in rows:
        errors.update(check_video_paths(row.get("videos", [])))
        messages = row.get("messages", [])
        if len(messages) < 2:
            errors["bad_messages"] += 1
            continue
        if messages[0].get("role") != "user" or messages[-1].get("role") != "assistant":
            errors["bad_roles"] += 1
        payload = parse_payload(messages[-1].get("content", ""))
        payload_errors = validate_payload(payload)
        errors.update(payload_errors)
        if payload:
            count_types[payload.get("count_type", "")] += 1
            answers[payload.get("answer", "")] += 1
    return {
        "num_rows": len(rows),
        "errors": dict(errors),
        "count_types": dict(count_types),
        "answers": dict(answers),
    }


def summarize_dpo(rows: list[dict]) -> dict:
    errors = Counter()
    chosen_answers = Counter()
    rejected_answers = Counter()
    chosen_types = Counter()
    rejected_types = Counter()
    same_answer = 0
    for row in rows:
        errors.update(check_video_paths(row.get("videos", [])))
        if not row.get("conversations"):
            errors["bad_conversations"] += 1
        chosen = parse_payload(row.get("chosen", {}).get("value", ""))
        rejected = parse_payload(row.get("rejected", {}).get("value", ""))
        for prefix, payload in (("chosen", chosen), ("rejected", rejected)):
            errors.update(f"{prefix}_{err}" for err in validate_payload(payload))
        if chosen:
            chosen_answers[chosen.get("answer", "")] += 1
            chosen_types[chosen.get("count_type", "")] += 1
        if rejected:
            rejected_answers[rejected.get("answer", "")] += 1
            rejected_types[rejected.get("count_type", "")] += 1
        if chosen and rejected and chosen.get("answer") == rejected.get("answer"):
            same_answer += 1
    return {
        "num_rows": len(rows),
        "errors": dict(errors),
        "chosen_answers": dict(chosen_answers),
        "rejected_answers": dict(rejected_answers),
        "chosen_types": dict(chosen_types),
        "rejected_types": dict(rejected_types),
        "same_answer_pairs": same_answer,
    }


def main() -> None:
    args = parse_args()
    report = {
        "sft": summarize_sft(load_json(args.sft)),
        "dpo": summarize_dpo(load_json(args.dpo)),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

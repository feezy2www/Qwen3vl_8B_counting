import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREDICTIONS = ROOT / "outputs" / "videomme" / "qwen3vl_8b_predictions.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "videomme" / "counting_error_taxonomy"


TAXONOMY = [
    "object_count",
    "unique_identity_count",
    "event_count",
    "repetition_count",
    "attribute_constrained_count",
    "comparative_count",
    "other_count",
]


ATTRIBUTE_WORDS = {
    "red",
    "blue",
    "green",
    "yellow",
    "black",
    "white",
    "brown",
    "orange",
    "purple",
    "pink",
    "gray",
    "grey",
    "male",
    "female",
    "adult",
    "young",
    "old",
    "left",
    "right",
    "same",
    "different",
    "wearing",
    "holding",
    "visible",
    "introductory",
    "first",
    "last",
    "end",
    "beginning",
    "top",
    "bottom",
    "above",
    "below",
}

IDENTITY_WORDS = {
    "different people",
    "different person",
    "different persons",
    "different individuals",
    "different players",
    "different cars",
    "different animals",
    "different guitar",
    "unique",
    "appear in different",
    "individuals",
    "people appear",
    "people can be seen",
    "persons",
}

EVENT_WORDS = {
    "times",
    "how many times",
    "appear",
    "appears",
    "visible",
    "shown",
    "mentioned",
    "introduced",
    "take out",
    "took out",
    "finishing",
    "finished",
    "score",
    "scores",
    "goal",
    "goals",
    "point",
    "points",
    "jump",
    "jumps",
    "hit",
    "hits",
    "shot",
    "shots",
    "created",
    "discovered",
}

REPETITION_WORDS = {
    "again",
    "repeat",
    "repeated",
    "cycle",
    "cycles",
    "round",
    "rounds",
    "laps",
    "turns",
    "rotations",
    "spins",
    "steps",
    "actions",
    "move",
    "moves",
}

COMPARATIVE_WORDS = {
    "largest number",
    "most",
    "maximum number",
    "minimum number",
    "more",
    "fewer",
    "least",
    "same number",
    "which kind",
    "which of",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze baseline errors by Video-MME counting question taxonomy.")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--durations", nargs="+", default=["short", "medium"])
    parser.add_argument("--task-type", default="Counting Problem")
    return parser.parse_args()


def has_any(text: str, phrases: set[str]) -> bool:
    return any(phrase in text for phrase in phrases)


def classify_question(question: str) -> tuple[str, list[str]]:
    q = question.lower()
    reasons = []

    if has_any(q, COMPARATIVE_WORDS):
        reasons.append("comparative wording")
        return "comparative_count", reasons

    if has_any(q, IDENTITY_WORDS):
        reasons.append("identity/unique wording")
        return "unique_identity_count", reasons

    if has_any(q, ATTRIBUTE_WORDS):
        reasons.append("attribute/region/temporal constraint")
        return "attribute_constrained_count", reasons

    if has_any(q, REPETITION_WORDS):
        reasons.append("repetition/action-cycle wording")
        return "repetition_count", reasons

    if has_any(q, EVENT_WORDS):
        reasons.append("event occurrence wording")
        return "event_count", reasons

    if re.search(r"\bhow many\b|\bnumber of\b|\bcount\b", q):
        reasons.append("plain object count wording")
        return "object_count", reasons

    reasons.append("fallback")
    return "other_count", reasons


def load_rows(path: Path, durations: set[str], task_type: str) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("duration", "")).lower() not in durations:
                continue
            if str(row.get("task_type", "")) != task_type:
                continue
            taxonomy, reasons = classify_question(str(row["question"]))
            row = dict(row)
            row["counting_type"] = taxonomy
            row["taxonomy_reasons"] = reasons
            rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    summary = {
        "num_examples": len(rows),
        "num_correct": sum(bool(row["correct"]) for row in rows),
        "accuracy": sum(bool(row["correct"]) for row in rows) / len(rows) if rows else 0.0,
        "by_type": {},
        "by_duration_and_type": {},
    }

    by_type = defaultdict(list)
    by_duration_type = defaultdict(list)
    for row in rows:
        by_type[row["counting_type"]].append(row)
        by_duration_type[(row["duration"], row["counting_type"])].append(row)

    for taxonomy in TAXONOMY:
        group = by_type.get(taxonomy, [])
        if not group:
            continue
        correct = sum(bool(row["correct"]) for row in group)
        summary["by_type"][taxonomy] = {
            "total": len(group),
            "correct": correct,
            "wrong": len(group) - correct,
            "accuracy": correct / len(group),
            "domains": Counter(row["domain"] for row in group).most_common(),
            "sub_categories": Counter(row["sub_category"] for row in group).most_common(10),
        }

    for (duration, taxonomy), group in sorted(by_duration_type.items()):
        correct = sum(bool(row["correct"]) for row in group)
        summary["by_duration_and_type"][f"{duration}/{taxonomy}"] = {
            "total": len(group),
            "correct": correct,
            "wrong": len(group) - correct,
            "accuracy": correct / len(group),
        }

    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "question_id",
        "counting_type",
        "duration",
        "domain",
        "sub_category",
        "answer",
        "prediction",
        "correct",
        "question",
        "options",
        "taxonomy_reasons",
        "video_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            record = dict(row)
            record["options"] = " | ".join(row["options"])
            record["taxonomy_reasons"] = " | ".join(row["taxonomy_reasons"])
            writer.writerow({field: record.get(field, "") for field in fields})


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# Video-MME Counting Baseline Error Taxonomy",
        "",
        "Scope: baseline `Qwen/Qwen3-VL-8B-Instruct`, Video-MME `Counting Problem`, short + medium.",
        "",
        "This is a text-based first-pass taxonomy. It is meant for diagnosis and sampling, not as a final human label.",
        "",
        "## Overall",
        "",
        f"- Examples: {summary['num_examples']}",
        f"- Correct: {summary['num_correct']}",
        f"- Accuracy: {summary['accuracy']:.2%}",
        "",
        "## By Type",
        "",
        "| Type | Total | Correct | Wrong | Acc | Main issue |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]

    descriptions = {
        "object_count": "static object quantity in one frame or whole clip",
        "unique_identity_count": "deduplicate identities across time",
        "event_count": "count event occurrences over time",
        "repetition_count": "count repeated action cycles",
        "attribute_constrained_count": "count with color/position/person/temporal constraints",
        "comparative_count": "compare counts among categories/options",
        "other_count": "unclear from text",
    }
    for taxonomy in TAXONOMY:
        item = summary["by_type"].get(taxonomy)
        if not item:
            continue
        lines.append(
            f"| {taxonomy} | {item['total']} | {item['correct']} | {item['wrong']} | "
            f"{item['accuracy']:.2%} | {descriptions[taxonomy]} |"
        )

    lines.extend(["", "## By Duration And Type", "", "| Duration/Type | Total | Correct | Wrong | Acc |", "| --- | ---: | ---: | ---: | ---: |"])
    for key, item in summary["by_duration_and_type"].items():
        lines.append(f"| {key} | {item['total']} | {item['correct']} | {item['wrong']} | {item['accuracy']:.2%} |")

    lines.extend(["", "## Wrong Case Examples", ""])
    for taxonomy in TAXONOMY:
        wrong = [row for row in rows if row["counting_type"] == taxonomy and not row["correct"]]
        if not wrong:
            continue
        lines.extend([f"### {taxonomy}", ""])
        for row in wrong[:8]:
            options = " / ".join(row["options"])
            lines.append(
                f"- `{row['question_id']}` ({row['duration']}, {row['domain']} / {row['sub_category']}): "
                f"{row['question']} Answer={row['answer']}, Pred={row['prediction']}. Options: {options}"
            )
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    durations = {duration.lower() for duration in args.durations}
    rows = load_rows(args.predictions, durations, args.task_type)
    summary = summarize(rows)

    all_path = args.output_dir / "baseline_counting_taxonomy_all.jsonl"
    wrong_path = args.output_dir / "baseline_counting_taxonomy_wrong.jsonl"
    with all_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with wrong_path.open("w", encoding="utf-8") as f:
        for row in rows:
            if not row["correct"]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_csv(args.output_dir / "baseline_counting_taxonomy_all.csv", rows)
    write_csv(args.output_dir / "baseline_counting_taxonomy_wrong.csv", [row for row in rows if not row["correct"]])
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.output_dir / "README.md", rows, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

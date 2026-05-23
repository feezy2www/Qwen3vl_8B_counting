import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SUMMARY_DIR = ROOT / "outputs" / "videomme" / "counting_structured"
BASELINE_SUMMARY = ROOT / "data" / "Video-MME-counting" / "typed_eval" / "summary.json"
OUTPUT = ROOT / "outputs" / "videomme" / "qwen3vl_counting_project_summary.md"

RUNS = [
    ("Qwen3VL direct baseline", None),
    ("Base structured evidence", "base_structured_evidence_attr_event.summary.json"),
    ("Base taxonomy router", "base_taxonomy_router_attr_event.summary.json"),
    ("Base planner+ledger agent", "base_planner_ledger_attr_event.summary.json"),
    ("Base planner+ledger+verifier agent", "base_planner_ledger_verifier_attr_event.summary.json"),
    ("LoRA v1 structured evidence", "lora_v1_structured_evidence_attr_event.summary.json"),
    ("LoRA v1 taxonomy router", "lora_v1_taxonomy_router_attr_event.summary.json"),
    ("Evidence-SFT structured evidence", "evidence_sft_structured_attr_event.summary.json"),
    ("Evidence-DPO-hard structured evidence", "evidence_dpo_hard_structured_attr_event.summary.json"),
]


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def baseline_row(summary: dict) -> dict:
    counts = summary["counts"]
    acc = summary["base_accuracy"]
    return {
        "overall": {
            "total": counts["attribute_event_combined"],
            "accuracy": acc["attribute_event_combined"],
            "fixed_vs_base": 0,
            "broken_vs_base": 0,
            "json_parse_rate": 0.0,
            "count_consistency_rate": 0.0,
        },
        "by_type": {
            "attribute_constrained_count": {
                "total": counts["attribute_constrained_count"],
                "accuracy": acc["attribute_constrained_count"],
            },
            "event_count": {
                "total": counts["event_count"],
                "accuracy": acc["event_count"],
            },
        },
    }


def markdown_table(rows: list[tuple[str, dict]]) -> str:
    lines = [
        "| 方法 | Overall | Attribute | Event | Fixed | Broken | JSON parse | Count consistency |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, data in rows:
        overall = data["overall"]
        by_type = data["by_type"]
        parse_rate = overall.get("json_parse_rate")
        consistency = overall.get("count_consistency_rate")
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    pct(overall["accuracy"]),
                    pct(by_type["attribute_constrained_count"]["accuracy"]),
                    pct(by_type["event_count"]["accuracy"]),
                    str(overall.get("fixed_vs_base", 0)),
                    str(overall.get("broken_vs_base", 0)),
                    "-" if not parse_rate else pct(parse_rate),
                    "-" if not consistency else pct(consistency),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    baseline = baseline_row(load_json(BASELINE_SUMMARY))
    rows = []
    missing = []
    for name, filename in RUNS:
        if filename is None:
            rows.append((name, baseline))
            continue
        data = load_json(SUMMARY_DIR / filename)
        if data is None:
            missing.append(filename)
            continue
        rows.append((name, data))

    content = [
        "# Qwen3VL Video Counting 项目阶段性结果",
        "",
        "评测集：Video-MME counting taxonomy 中的 `attribute_constrained_count` + `event_count`，共 110 条。",
        "",
        markdown_table(rows),
        "",
        "## 当前观察",
        "",
        "- `structured_evidence` 和 `taxonomy_router` 显著改善 JSON 可解析率，但不保证准确率提升。",
        "- `Base taxonomy router` 在当前 110 条上略高于 direct baseline，但提升只有 1 条净正确，不能单独当作强结果。",
        "- `planner+ledger` 和 `planner+ledger+verifier` 单次 prompt agent 没有提升准确率，说明只让同一个 VLM 写更复杂的账本会放大早期误判。",
        "- `planner+ledger+verifier` 在 event 上接近 structured evidence，但 attribute 明显下降；下一步 agent 必须改变视觉输入，比如分段 clip、query-aware frame/crop、局部高分辨率复核。",
        "- `LoRA v1` 在 structured/router prompt 下准确率下降，说明第一轮泛 counting SFT 会改变输出偏好，不适合直接迁移到 evidence 输出格式。",
        "- `Evidence-SFT` 把 JSON parse 和 count-answer consistency 提到 100%，但准确率低于 direct baseline，说明它主要学会了格式和选项一致性，没有学到足够的视觉 grounding。",
        "- `Evidence-DPO-hard` 训练信号正常，但复测仍低于 baseline；这轮 DPO 更像是验证了 preference/RFT 管线，而不是完成了能力提升。",
        "- 下一轮应构造来自模型真实错误的 hard negatives，并加入 frame/time-localized evidence 或 query-aware frame selection，否则 reward 会继续优化格式而不是优化视频理解。",
        "",
    ]
    if missing:
        content.extend(["## 尚未完成", "", *[f"- `{name}`" for name in missing], ""])

    OUTPUT.write_text("\n".join(content), encoding="utf-8")
    print(str(OUTPUT))


if __name__ == "__main__":
    main()

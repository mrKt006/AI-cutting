from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def evaluate(gold_dir: Path, jobs_dir: Path) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    totals = {
        "reviewed_samples": 0,
        "expected_delete_tokens": 0,
        "predicted_delete_tokens": 0,
        "correct_delete_tokens": 0,
        "exact_delete_operations": 0,
        "expected_delete_operations": 0,
        "wrong_delete_tokens": 0,
        "expected_corrections": 0,
        "correct_corrections": 0,
        "wrong_corrections": 0,
        "publish_without_changes": 0,
        "critical_term_errors": 0,
    }
    for path in sorted(gold_dir.glob("*.json"), key=lambda item: item.stem):
        gold = _read(path)
        reviewed = (gold.get("review") or {}).get("status") == "completed"
        job_id = str((gold.get("transcript") or {}).get("source_job") or "")
        decisions = _read(jobs_dir / job_id / "work" / "001" / "ai_decisions.json") if job_id else {}
        semantic = decisions.get("semantic_edit") if isinstance(decisions.get("semantic_edit"), dict) else {}
        predicted_rows = semantic.get("verified_deletions") or decisions.get("verified_deletions") or []
        predicted_spans = {_span_key(row) for row in predicted_rows if _span_key(row)}
        predicted_tokens = {token_id for row in predicted_rows for token_id in row.get("token_ids", [])}

        labels = [row for row in gold.get("deletion_labels", []) if isinstance(row, dict)]
        expected_rows = [row for row in labels if row.get("expected_delete") is True]
        forbidden_rows = [row for row in labels if row.get("expected_delete") is False]
        expected_spans = {_span_key(row) for row in expected_rows if _span_key(row)}
        expected_tokens = {token_id for row in expected_rows for token_id in row.get("token_ids", [])}
        forbidden_tokens = {
            token_id
            for row in [*forbidden_rows, *gold.get("forbidden_deletions", [])]
            if isinstance(row, dict)
            for token_id in row.get("token_ids", [])
        }

        correction_labels = [
            row for row in gold.get("correction_labels", [])
            if isinstance(row, dict) and row.get("expected_apply") is True
        ]
        predicted_corrections = {
            (_span_key(row), str(row.get("replacement") or ""))
            for row in semantic.get("corrections", decisions.get("correction", []))
            if _span_key(row)
        }
        expected_corrections = {(_span_key(row), str(row.get("replacement") or "")) for row in correction_labels}
        acceptance = gold.get("semantic_acceptance") or {}
        row = {
            "sample": path.stem,
            "source": gold.get("source"),
            "reviewed": reviewed,
            "job_id": job_id,
            "has_semantic_decisions": bool(semantic),
        }
        if reviewed:
            totals["reviewed_samples"] += 1
            totals["expected_delete_tokens"] += len(expected_tokens)
            totals["predicted_delete_tokens"] += len(predicted_tokens)
            totals["correct_delete_tokens"] += len(expected_tokens & predicted_tokens)
            totals["wrong_delete_tokens"] += len((predicted_tokens - expected_tokens) | (predicted_tokens & forbidden_tokens))
            totals["exact_delete_operations"] += len(expected_spans & predicted_spans)
            totals["expected_delete_operations"] += len(expected_spans)
            totals["expected_corrections"] += len(expected_corrections)
            totals["correct_corrections"] += len(expected_corrections & predicted_corrections)
            totals["wrong_corrections"] += len(predicted_corrections - expected_corrections)
            totals["publish_without_changes"] += int(acceptance.get("publish_without_changes") is True)
            totals["critical_term_errors"] += int(acceptance.get("critical_term_errors") or 0)
        samples.append(row)

    precision = _ratio(totals["correct_delete_tokens"], totals["predicted_delete_tokens"])
    recall = _ratio(totals["correct_delete_tokens"], totals["expected_delete_tokens"])
    correction_precision = _ratio(
        totals["correct_corrections"], totals["correct_corrections"] + totals["wrong_corrections"]
    )
    release_gate = {
        "passed": (
            totals["reviewed_samples"] >= 10
            and totals["wrong_delete_tokens"] == 0
            and totals["critical_term_errors"] == 0
            and precision is not None and precision >= 0.99
            and recall is not None and recall >= 0.95
            and correction_precision is not None and correction_precision >= 0.98
            and totals["publish_without_changes"] == totals["reviewed_samples"]
        ),
        "required_reviewed_samples": 10,
    }
    return {
        "version": 1,
        "metrics": {
            **totals,
            "deletion_span_precision": precision,
            "deletion_span_recall": recall,
            "deletion_operation_exact_match": _ratio(
                totals["exact_delete_operations"], totals["expected_delete_operations"]
            ),
            "correction_precision": correction_precision,
        },
        "release_gate": release_gate,
        "samples": samples,
    }


def _span_key(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(str(value) for value in row.get("token_ids", []) if str(value))


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate semantic edit decisions against reviewed gold spans")
    parser.add_argument("--gold-dir", type=Path, default=ROOT / "evaluation" / "gold")
    parser.add_argument("--jobs-dir", type=Path, default=ROOT / "jobs")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation" / "semantic-report.local.json")
    args = parser.parse_args()
    report = evaluate(args.gold_dir, args.jobs_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"], ensure_ascii=False))
    print(f"release_gate={report['release_gate']['passed']} output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

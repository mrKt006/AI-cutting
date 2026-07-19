from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def build_drafts(input_dir: Path, jobs_dir: Path, output_dir: Path, count: int = 10) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    artifacts = _latest_artifacts_by_source(jobs_dir)
    for index in range(1, count + 1):
        video = input_dir / f"{index}.mp4"
        if not video.is_file():
            continue
        target = output_dir / f"{index}.json"
        existing = _read_json(target)
        artifact = artifacts.get(video.name, {})
        analysis = _read_json(Path(artifact.get("analysis", ""))) if artifact.get("analysis") else {}
        raw_segments = _read_list(Path(artifact.get("segments", ""))) if artifact.get("segments") else []
        decisions = _read_json(Path(artifact.get("decisions", ""))) if artifact.get("decisions") else {}
        existing_transcript = existing.get("transcript") if isinstance(existing.get("transcript"), dict) else {}
        if not raw_segments:
            raw_segments = [
                segment for segment in existing_transcript.get("segments", []) if isinstance(segment, dict)
            ]
        transcript = "".join(str(segment.get("text") or "") for segment in raw_segments)
        tokens = [
            token
            for segment in raw_segments
            for token in (segment.get("tokens") or [])
            if isinstance(token, dict)
        ]
        draft = {
            "version": 2,
            "schema": "semantic-edit-gold-v2",
            "source": video.name,
            "source_sha256": _sha256(video),
            "source_bytes": video.stat().st_size,
            "status": "draft_pending_review",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "transcript": {
                "text": transcript,
                "segments": raw_segments,
                "tokens": tokens,
                    "source_job": artifact.get("job_id", "") or existing_transcript.get("source_job", ""),
                },
            "correction_labels": existing.get("correction_labels") or [
                {
                    "token_ids": item.get("token_ids", []),
                    "source_text": item.get("source_text", item.get("text", "")),
                    "replacement": item.get("replacement", ""),
                    "expected_apply": None,
                    "critical": False,
                    "source": "ai_draft",
                }
                for item in analysis.get("corrections", [])
            ],
            "deletion_labels": existing.get("deletion_labels") or [
                {
                    **candidate,
                    "expected_delete": None,
                    "preferred_take": candidate.get("preferred_take", ""),
                    "source": "ai_draft",
                }
                for candidate in decisions.get("deletion_candidates", analysis.get("deletion_candidates", []))
            ],
            "preferred_takes": existing.get("preferred_takes", []),
            "forbidden_deletions": existing.get("forbidden_deletions", []),
            "ambiguous_spans": existing.get("ambiguous_spans", []),
            "business_terms": existing.get("business_terms", []),
            "semantic_acceptance": existing.get("semantic_acceptance") or {
                "publish_without_changes": None,
                "critical_term_errors": None,
                "wrong_deletion_duration_ms": None,
            },
            "legacy_layout_labels": {
                "protected_phrases": existing.get("protected_phrases", analysis.get("forbidden_breaks", [])),
                "breakpoints": existing.get("breakpoints") or [
                    {"after_token_id": sentence.get("token_ids", [""])[-1], "source": "ai_draft"}
                    for sentence in analysis.get("final_sentences", [])
                    if sentence.get("token_ids")
                ],
            },
            "cover_safe_zones": existing.get("cover_safe_zones") or {
                "avoid_top_ratio": 0.10,
                "person_safe_center_width_ratio": 0.45,
                "title_regions": ["top", "bottom"],
                "reviewed": False,
            },
            "review": existing.get("review") or {
                "status": "pending",
                "reviewed_at": None,
                "reviewed_by": None,
                "notes": "AI 只生成候选草稿；expected_* 未人工填写前不得计入发布门。",
            },
        }
        target.write_text(json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append(target)
    return written


def _latest_artifacts_by_source(jobs_dir: Path) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    paths = sorted(jobs_dir.glob("*/job.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    for job_path in paths:
        job = _read_json(job_path)
        for item in job.get("params", {}).get("items", []):
            source = str(item.get("source_name") or "")
            if not source or source in result:
                continue
            work = job_path.parent / "work" / str(item.get("id") or "001")
            segments_path = next((
                work / name for name in (
                    "raw_transcript_segments.json", "aligned_transcript_segments.json", "volcengine_segments.json"
                ) if (work / name).is_file()
            ), None)
            if segments_path is None:
                continue
            result[source] = {
                "job_id": str(job.get("id") or job_path.parent.name),
                "analysis": str(work / "transcript_analysis.json"),
                "segments": str(segments_path),
                "decisions": str(work / "ai_decisions.json"),
            }
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _read_list(path: Path) -> list[dict[str, Any]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return []
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate reviewable gold-standard drafts for the fixed video set")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "input")
    parser.add_argument("--jobs-dir", type=Path, default=ROOT / "jobs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "evaluation" / "gold")
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    written = build_drafts(args.input_dir, args.jobs_dir, args.output_dir, max(1, args.count))
    print(f"Gold-standard drafts written: {len(written)}")
    return 0 if len(written) == args.count else 1


if __name__ == "__main__":
    raise SystemExit(main())

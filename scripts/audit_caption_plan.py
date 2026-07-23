from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import av


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anchored_edit_plan import build_anchored_request  # noqa: E402
from caption_planner import (  # noqa: E402
    apply_caption_sequence_repairs,
    audit_caption_sequence,
    detect_caption_sequence_risks,
    merge_caption_plans,
    plan_caption_windows,
    repair_caption_sequence,
)
from llm_analysis import _materialize_holistic_index_result, build_holistic_request  # noqa: E402
from style_presets import get_style_preset  # noqa: E402
from subtitle_layout import build_layout_capacity  # noqa: E402


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def flatten_tokens(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        token
        for segment in segments
        if isinstance(segment, dict)
        for token in segment.get("tokens", [])
        if isinstance(token, dict)
    ]


def retained_tokens(tokens: list[dict[str, Any]], analysis: dict[str, Any]) -> list[dict[str, Any]]:
    semantic = analysis.get("semantic_decisions") if isinstance(analysis.get("semantic_decisions"), dict) else analysis
    deleted_ids = {
        str(token_id)
        for row in semantic.get("verified_deletions", [])
        if isinstance(row, dict)
        for token_id in row.get("token_ids", [])
    }
    corrected_by_id: dict[str, str] = {}
    for row in semantic.get("corrections", []):
        if not isinstance(row, dict):
            continue
        ids = [str(value) for value in row.get("token_ids", [])]
        pieces = [str(value) for value in row.get("replacement_token_texts", [])]
        if len(ids) == len(pieces):
            corrected_by_id.update(zip(ids, pieces))
    result: list[dict[str, Any]] = []
    for token in tokens:
        token_id = str(token.get("id") or "")
        if token_id in deleted_ids:
            continue
        copied = dict(token)
        if token_id in corrected_by_id:
            copied["text"] = corrected_by_id[token_id]
        if str(copied.get("text") or ""):
            result.append(copied)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Recheck caption planning without rerunning semantic editing")
    parser.add_argument("video")
    parser.add_argument("segments")
    parser.add_argument("analysis")
    parser.add_argument("output")
    parser.add_argument("--sequence-audit", action="store_true")
    parser.add_argument("--sequence-refine", action="store_true")
    parser.add_argument(
        "--base-model",
        choices=("fast", "reasoning"),
        default="fast",
        help="Model role used for the initial parallel caption windows",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("disabled", "low", "medium", "high"),
        default="disabled",
        help="A/B the same caption input with model thinking enabled or disabled",
    )
    parser.add_argument("--max-plans", type=int, default=17)
    args = parser.parse_args()

    settings = read_json(ROOT / "web" / "settings.local.json")
    preset = get_style_preset("default-white", ROOT / "web" / "style_presets.local.json")
    style = dict(preset.get("subtitle") or {})
    with av.open(str(Path(args.video).resolve())) as container:
        stream = container.streams.video[0]
        width, height = int(stream.width), int(stream.height)
    capacity = build_layout_capacity(style, width, height)
    tokens = retained_tokens(flatten_tokens(read_json(Path(args.segments))), read_json(Path(args.analysis)))
    physical, validation_tokens = build_holistic_request(
        tokens, layout=capacity, style=style, width=width, height=height
    )
    request_layout = build_anchored_request(physical, validation_tokens).get("layout") or capacity

    plans: list[dict[str, Any]] = []
    merged: dict[str, Any] = {}
    materialized: dict[str, Any] | None = None
    last_failure = ""
    previous_state: tuple[str, tuple[tuple[int, str], ...]] | None = None
    stagnant_repairs = 0
    for attempt in range(max(1, int(args.max_plans))):
        feedback = last_failure if plans else ""
        plans.append(plan_caption_windows(
            validation_tokens,
            layout=request_layout,
            base_url=str(settings.get("llm_base_url") or ""),
            api_key=str(settings.get("llm_api_key") or ""),
            model=str(
                settings.get("llm_reasoning_model")
                if feedback or args.base_model == "reasoning"
                else settings.get("llm_fast_model")
            ) or ("deepseek-v4-pro" if feedback else "deepseek-v4-flash"),
            timeout=float(settings.get("llm_timeout") or 180),
            include_debug=True,
            repair_feedback=feedback,
            reasoning_effort=args.reasoning_effort,
        ))
        merged = merge_caption_plans(validation_tokens, plans)
        if any(plan.get("failure_kind") == "external_dependency" for plan in plans):
            last_failure = next(
                str(plan.get("reason") or "DeepSeek API 外部依赖错误")
                for plan in plans
                if plan.get("failure_kind") == "external_dependency"
            )
            break
        if merged.get("status") != "ok":
            last_failure = str(merged.get("reason") or "边界覆盖不完整")
            continue
        try:
            materialized = _materialize_holistic_index_result(
                merged,
                validation_tokens,
                request_layout,
                style=style,
                width=width,
                height=height,
                # In refinement mode local wrapping is only a draft scaffold.
                # It cannot become publishable until the model audit and
                # repair loop below returns zero actionable issues.
                allow_local_pixel_repair=args.sequence_refine,
            )
            break
        except ValueError as exc:
            last_failure = str(exc)
        fingerprint = tuple(
            (int(row.get("after_i")), str(row.get("grade") or ""))
            for row in (merged.get("allowed_breaks") or [])
            if isinstance(row, dict)
        )
        state = (last_failure[:1000], fingerprint)
        stagnant_repairs = stagnant_repairs + 1 if state == previous_state else 0
        previous_state = state
        if stagnant_repairs >= 2:
            last_failure = "字幕局部修复连续两轮没有新增有效边界：" + last_failure
            break

    result: dict[str, Any] = {"plan": merged, "plans": plans}
    if materialized is not None:
        result["materialized"] = materialized
        if args.sequence_audit or args.sequence_refine:
            sequence_audits: list[dict[str, Any]] = []
            sequence_repairs: list[dict[str, Any]] = []
            refined_captions = materialized.get("captions") or []
            ignored_boundary_ends: set[int] = set()
            for _cycle in range(3 if args.sequence_refine else 1):
                audit = (
                    detect_caption_sequence_risks(
                        validation_tokens,
                        refined_captions,
                        ignored_boundary_ends=ignored_boundary_ends,
                    )
                    if args.sequence_refine
                    else audit_caption_sequence(
                        refined_captions,
                        base_url=str(settings.get("llm_base_url") or ""),
                        api_key=str(settings.get("llm_api_key") or ""),
                        model=str(settings.get("llm_reasoning_model") or "deepseek-v4-pro"),
                        timeout=float(settings.get("llm_timeout") or 180),
                    )
                )
                sequence_audits.append(audit)
                if not audit.get("actionable_issues") or not args.sequence_refine:
                    break
                repair = repair_caption_sequence(
                    validation_tokens,
                    refined_captions,
                    audit.get("actionable_issues") or [],
                    base_url=str(settings.get("llm_base_url") or ""),
                    api_key=str(settings.get("llm_api_key") or ""),
                    model=str(settings.get("llm_reasoning_model") or "deepseek-v4-pro"),
                    timeout=float(settings.get("llm_timeout") or 180),
                    reasoning_effort="medium",
                )
                sequence_repairs.append(repair)
                for rejection in repair.get("rejections") or []:
                    if rejection.get("validated"):
                        ignored_boundary_ends.update(
                            int(value) for value in rejection.get("validated_boundary_ends") or []
                        )
                if not repair.get("repairs"):
                    break
                refined_captions = apply_caption_sequence_repairs(
                    validation_tokens,
                    refined_captions,
                    repair,
                    layout=request_layout,
                    style=style,
                    width=width,
                    height=height,
                    allow_partial=True,
                )
            if (
                args.sequence_refine
                and sequence_repairs
                and sequence_repairs[-1].get("repairs")
                and sequence_audits
                and sequence_audits[-1].get("actionable_issues")
            ):
                final_audit = detect_caption_sequence_risks(
                    validation_tokens,
                    refined_captions,
                    ignored_boundary_ends=ignored_boundary_ends,
                )
                sequence_audits.append(final_audit)
            result["sequence_audits"] = sequence_audits
            result["sequence_repairs"] = sequence_repairs
            result["sequence_refine_complete"] = bool(
                sequence_audits
                and sequence_audits[-1].get("complete")
                and not sequence_audits[-1].get("actionable_issues")
            )
            result["refined_captions"] = refined_captions
    else:
        result["materialize_error"] = last_failure
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"status={merged.get('status')} captions={len((result.get('materialized') or {}).get('captions', []))} "
        f"plans={len(plans)} reason={str(merged.get('reason') or result.get('materialize_error') or '')[:300]}"
    )
    return 0 if result.get("materialized") else 1


if __name__ == "__main__":
    raise SystemExit(main())

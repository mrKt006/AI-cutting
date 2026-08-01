from __future__ import annotations

from typing import Any

from markdown_edit import MARKDOWN_PROTOCOL_VERSION


def compile_semantic_edits(
    tokens: list[dict[str, Any]],
    analysis: dict[str, Any],
    mode: str,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Validate AI deletions and compile exact audiovisual cut ranges.

    This function is intentionally media-agnostic.  Production and the visual
    editor both consume the same compiled spans, so token deletion, attached
    pause absorption, and execution evidence cannot drift between surfaces.
    """
    token_index = {
        str(token.get("id") or ""): index for index, token in enumerate(tokens)
    }
    policies = {
        "conservative": ({"stutter", "false_start", "exact_repeat"}, 0.9),
        "standard": (
            {
                "stutter",
                "false_start",
                "exact_repeat",
                "semantic_repeat",
                "filler",
                "redundant",
            },
            0.82,
        ),
        "aggressive": (
            {
                "stutter",
                "false_start",
                "exact_repeat",
                "semantic_repeat",
                "filler",
                "redundant",
            },
            0.72,
        ),
    }
    allowed_types, threshold = policies.get(mode, policies["standard"])
    type_thresholds = {
        "stutter": threshold,
        "false_start": max(threshold, 0.86),
        "exact_repeat": max(threshold, 0.88),
        "semantic_repeat": 0.96 if mode == "standard" else threshold,
        "filler": max(threshold, 0.9),
        "redundant": 0.95 if mode == "standard" else max(threshold, 0.9),
    }
    removed_ids: set[str] = set()
    applied: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    ai_direct_execution = (
        str(analysis.get("pipeline_version") or "") == MARKDOWN_PROTOCOL_VERSION
    )
    for operation in analysis.get("delete_ranges", []):
        kind = str(operation.get("type") or "redundant")
        raw_ids = [str(item) for item in operation.get("token_ids", [])]
        ids = [item for item in raw_ids if item in token_index]
        if ai_direct_execution:
            identity_error = _direct_identity_error(
                operation, raw_ids, ids, tokens
            )
            if identity_error:
                skipped.append(
                    {
                        **operation,
                        "skip_reason": "token_identity_mismatch",
                        "identity_error": identity_error,
                    }
                )
                continue
        confidence = (
            None if ai_direct_execution else float(operation.get("confidence", 0))
        )
        independent_review = operation.get("independent_review") or {}
        semantic_compiled = str(
            analysis.get("pipeline_version") or ""
        ).startswith("semantic-edit-v1")
        if str(analysis.get("pipeline_version") or "").startswith(
            "multistage-v"
        ) and not (
            independent_review.get("approved") is True
            and float(independent_review.get("confidence", 0)) >= 0.90
        ):
            skipped.append(
                {**operation, "skip_reason": "independent_review_failed"}
            )
            continue
        if not ai_direct_execution and (
            kind not in allowed_types
            or (
                not semantic_compiled
                and float(confidence or 0)
                < type_thresholds.get(kind, threshold)
            )
            or not ids
        ):
            skipped.append({**operation, "skip_reason": "policy_or_confidence"})
            continue
        indices = sorted({token_index[token_id] for token_id in ids})
        if not indices or indices != list(range(indices[0], indices[-1] + 1)):
            skipped.append(
                {**operation, "skip_reason": "non_contiguous_tokens"}
            )
            continue
        run_ids = [str(tokens[index].get("id") or "") for index in indices]
        if set(run_ids) & removed_ids:
            skipped.append({**operation, "skip_reason": "overlapping_delete"})
            continue
        removed_ids.update(run_ids)
        applied.append(
            {
                **operation,
                "token_ids": run_ids,
                "start": round(float(tokens[indices[0]].get("start") or 0), 3),
                "end": round(float(tokens[indices[-1]].get("end") or 0), 3),
                "validation": "ai_semantic_decision",
                "verification": {
                    "status": "executed" if ai_direct_execution else "verified",
                    "method": (
                        "ai_decision_plus_deterministic_compiler"
                        if ai_direct_execution
                        else "semantic_edit_compiler"
                        if semantic_compiled
                        else "independent_model_review_plus_deterministic_evidence"
                    ),
                    "candidate_confidence": confidence,
                    "review_confidence": (
                        None
                        if ai_direct_execution
                        else float(
                            independent_review.get(
                                "confidence", confidence or 0
                            )
                        )
                    ),
                },
            }
        )

    compiled = _compile_removal_runs(tokens, removed_ids, mode)
    for item in applied:
        item_ids = set(str(token_id) for token_id in item.get("token_ids", []))
        run = next(
            (
                row
                for row in compiled
                if item_ids
                and item_ids.issubset(set(row.get("token_ids", [])))
            ),
            None,
        )
        if run:
            item.update(
                {
                    "compiled_segment_id": run["id"],
                    "cut_start": run["start"],
                    "cut_end": run["end"],
                    "absorbed_pause_before_ms": run[
                        "absorbed_pause_before_ms"
                    ],
                    "absorbed_pause_after_ms": run[
                        "absorbed_pause_after_ms"
                    ],
                }
            )
    analysis["auto_edit_mode"] = mode
    analysis["applied_delete_ranges"] = applied
    analysis["skipped_delete_ranges"] = skipped
    analysis["compiled_delete_segments"] = compiled
    return compiled, removed_ids


def _direct_identity_error(
    operation: dict[str, Any],
    raw_ids: list[str],
    known_ids: list[str],
    tokens: list[dict[str, Any]],
) -> str:
    source_indices = operation.get("source_indices") or []
    try:
        if not isinstance(source_indices, list) or len(source_indices) != 2:
            return "missing_source_indices"
        source_start, source_end = int(source_indices[0]), int(source_indices[1])
        if source_start < 0 or source_end < source_start or source_end >= len(tokens):
            return "invalid_source_indices"
        expected_ids = [
            str(tokens[index].get("id") or "")
            for index in range(source_start, source_end + 1)
        ]
        expected_text = "".join(
            str(tokens[index].get("text") or "")
            for index in range(source_start, source_end + 1)
        )
        if raw_ids != expected_ids:
            return "token_ids_do_not_match_source_indices"
        if str(operation.get("source_text") or "") != expected_text:
            return "source_text_does_not_match_source_indices"
        if not raw_ids or len(known_ids) != len(raw_ids):
            return "invalid_token_reference"
    except (TypeError, ValueError):
        return "invalid_source_identity"
    return ""


def _compile_removal_runs(
    tokens: list[dict[str, Any]],
    removed_ids: set[str],
    mode: str,
) -> list[dict[str, Any]]:
    removed_indices = [
        index
        for index, token in enumerate(tokens)
        if str(token.get("id") or "") in removed_ids
    ]
    if not removed_indices:
        return []
    speech_guard = {
        "conservative": 0.075,
        "standard": 0.050,
        "aggressive": 0.035,
    }.get(mode, 0.050)
    runs: list[tuple[int, int]] = []
    run_start = run_end = removed_indices[0]
    for index in removed_indices[1:]:
        if index == run_end + 1:
            run_end = index
        else:
            runs.append((run_start, run_end))
            run_start = run_end = index
    runs.append((run_start, run_end))

    compiled: list[dict[str, Any]] = []
    for number, (start_i, end_i) in enumerate(runs, start=1):
        first, last = tokens[start_i], tokens[end_i]
        core_start = max(0.0, float(first.get("start") or 0.0))
        core_end = max(
            core_start + 0.04, float(last.get("end") or core_start)
        )
        previous = tokens[start_i - 1] if start_i > 0 else None
        following = tokens[end_i + 1] if end_i + 1 < len(tokens) else None
        if previous is not None:
            previous_end = max(
                0.0, float(previous.get("end") or core_start)
            )
            gap_before = max(0.0, core_start - previous_end)
            cut_start = previous_end + min(speech_guard, gap_before / 2.0)
        else:
            gap_before = 0.0
            cut_start = max(0.0, core_start - 0.025)
        if following is not None:
            following_start = max(
                core_end, float(following.get("start") or core_end)
            )
            gap_after = max(0.0, following_start - core_end)
            cut_end = following_start - min(speech_guard, gap_after / 2.0)
        else:
            gap_after = 0.0
            cut_end = core_end + 0.025
        cut_start = max(0.0, min(cut_start, core_start))
        cut_end = max(core_end, cut_end)
        compiled.append(
            {
                "id": f"cut-{number:04d}",
                "token_ids": [
                    str(tokens[index].get("id") or "")
                    for index in range(start_i, end_i + 1)
                ],
                "source_text": "".join(
                    str(tokens[index].get("text") or "")
                    for index in range(start_i, end_i + 1)
                ),
                "start_i": start_i,
                "end_i": end_i,
                "core_start": round(core_start, 3),
                "core_end": round(core_end, 3),
                "start": round(cut_start, 3),
                "end": round(cut_end, 3),
                "absorbed_pause_before_ms": round(
                    max(0.0, core_start - cut_start) * 1000
                ),
                "absorbed_pause_after_ms": round(
                    max(0.0, cut_end - core_end) * 1000
                ),
                "preserved_join_pause_ms": round(
                    (
                        min(speech_guard, gap_before / 2.0)
                        + min(speech_guard, gap_after / 2.0)
                    )
                    * 1000
                ),
            }
        )
    return compiled

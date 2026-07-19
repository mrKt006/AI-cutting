from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request
from typing import Any, Callable


SEMANTIC_EDIT_VERSION = "semantic-edit-decisions-v1"
SEMANTIC_PROMPT_VERSION = "2026-07-19-semantic-edit-v2"

CANDIDATE_PROMPT = """你是中文口播视频的语义编辑候选发现器。阅读完整、不可变的 ASR token 时间带，只找出可能的纠错和口播失败候选，不做字幕断句。

只返回严格 JSON：
{"version":"semantic-edit-candidates-v1","corrections":[{"start_token_id":"...","end_token_id":"...","source_text":"原文","replacement":"纠正文字","confidence":0.0,"reason":"证据"}],"deletions":[{"start_token_id":"...","end_token_id":"...","source_text":"原文","type":"stutter|false_start|exact_repeat|semantic_repeat","confidence":0.0,"reason":"证据","preferred_take":"保留哪一遍及原因"}]}

规则：
1. 只能引用输入中存在且连续的 token ID；source_text 必须逐字等于该范围原文。
2. corrections 只发现明确同音错字、错别字或英文大小写；禁止润色、补写、改变数字、事实或语气。
3. deletions 只发现口吃、放弃后重说、完全重复和语义重复。比较两遍信息完整度，不能把强调、解释、递进、对比当作重复。
4. 宁可漏报，不要猜测。不要输出 filler 或 redundant，不要输出最终全文、字幕断点或布局。
5. p 是下一 token 前的真实停顿毫秒；它只是证据，不是段界。相同文字多次出现时必须用 token ID 精确定位。
"""

REVIEW_PROMPT = """你是独立的中文口播编辑复核员。你没有看到候选生成过程，只根据原始证据逐项判断。只返回严格 JSON：
{"version":"semantic-edit-reviews-v1","reviews":[{"candidate_id":"...","verdict":"approve|reject|uncertain","confidence":0.0,"reason":"删除或纠错后是否更准确","preferred_take":"应保留的完整表达"}]}

规则：
1. 每个 candidate_id 必须恰好出现一次，不得提出候选范围外的新操作。
2. 删除后必须保留信息更完整、语法更自然的一遍；强调、解释、递进、对比一律 reject。
3. 数字、否定、品牌、产品、人物、客户案例和行动指令有任何信息损失时 reject。
4. 纠错只在原词明显错误且 replacement 不改变发音事实时 approve；证据不足必须 uncertain。
5. confidence 表示对 verdict 的把握，而不是对候选生成器的认同。
"""

PRO_REVIEW_PROMPT = """你是中文口播剪辑的高级疑难复核员。只处理已经发生分歧或涉及高风险信息的候选。只返回 semantic-edit-reviews-v1 JSON。

逐项比较原文、候选范围、删除/纠错后的文本和风险标记。semantic_repeat 只有在两遍信息等价且能明确选出更完整版本时 approve；否则 uncertain 或 reject。禁止为了流畅而损失事实、数字、否定、业务名词或行动指令。
"""

NEGATIONS = ("不", "没", "无", "未", "别", "不能", "不是", "没有")
AUTO_DELETE_TYPES = {"stutter", "false_start", "exact_repeat", "semantic_repeat"}


class SemanticStageError(ValueError):
    def __init__(
        self, message: str, *, attempt_count: int, usage: dict[str, int], raw_response: str = ""
    ) -> None:
        super().__init__(message)
        self.attempt_count = attempt_count
        self.usage = usage
        self.raw_response = raw_response


def analyze_semantic_edits(
    tokens: list[dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    fast_model: str,
    reasoning_model: str,
    timeout: float = 120.0,
    business_terms: list[str] | None = None,
    audio_evidence_provider: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
    include_debug: bool = False,
    prompt_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    business_terms = _clean_terms(business_terms or [])
    source = build_semantic_source(tokens, business_terms)
    source_fingerprint = hashlib.sha256(
        json.dumps(source, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    usage = _empty_usage()
    calls: list[dict[str, Any]] = []
    prompt_overrides = prompt_overrides or {}
    try:
        local_candidates = detect_local_candidates(tokens, business_terms)
        candidate_payload, call = _call_json_with_retry(
            base_url,
            api_key=api_key,
            model=fast_model,
            system_prompt=str(prompt_overrides.get("candidate") or CANDIDATE_PROMPT),
            user_payload={"version": "semantic-edit-source-v1", "source": source},
            timeout=timeout,
            reasoning_effort="low",
            validator=lambda value: normalize_candidate_response(value, tokens, business_terms),
        )
        calls.append(call)
        usage = _add_usage(usage, call.get("usage") or {})
        ai_operations = normalize_candidate_response(candidate_payload, tokens, business_terms)
        candidates = merge_candidates(local_candidates, ai_operations["deletions"])
        corrections = ai_operations["corrections"]
        review_items = [*candidates, *corrections]
        reviews: dict[str, dict[str, Any]] = {}
        if review_items:
            review_payload, call = _call_json_with_retry(
                base_url,
                api_key=api_key,
                model=fast_model,
                system_prompt=str(prompt_overrides.get("review") or REVIEW_PROMPT),
                user_payload={"version": "semantic-edit-review-input-v1", "items": build_review_items(review_items, tokens)},
                timeout=timeout,
                reasoning_effort="low",
                validator=lambda value: normalize_reviews(value, review_items),
            )
            calls.append(call)
            usage = _add_usage(usage, call.get("usage") or {})
            reviews = normalize_reviews(review_payload, review_items)

        escalations = [item for item in review_items if needs_pro_review(item, reviews.get(item["candidate_id"]))]
        pro_reviews: dict[str, dict[str, Any]] = {}
        if escalations and reasoning_model:
            pro_payload, call = _call_json_with_retry(
                base_url,
                api_key=api_key,
                model=reasoning_model,
                system_prompt=str(prompt_overrides.get("pro_review") or PRO_REVIEW_PROMPT),
                user_payload={"version": "semantic-edit-review-input-v1", "items": build_review_items(escalations, tokens)},
                timeout=max(timeout, 180.0),
                reasoning_effort="medium",
                validator=lambda value: normalize_reviews(value, escalations),
            )
            calls.append(call)
            usage = _add_usage(usage, call.get("usage") or {})
            pro_reviews = normalize_reviews(pro_payload, escalations)

        if audio_evidence_provider:
            for correction in corrections:
                if correction_requires_audio(correction):
                    correction["audio_evidence"] = audio_evidence_provider(correction)

        compiled = compile_semantic_decisions(
            tokens,
            candidates=candidates,
            corrections=corrections,
            reviews=reviews,
            pro_reviews=pro_reviews,
            business_terms=business_terms,
        )
        result = {
            "version": SEMANTIC_EDIT_VERSION,
            "status": "ok",
            "prompt_version": SEMANTIC_PROMPT_VERSION,
            "source": {
                "fingerprint": source_fingerprint,
                "token_count": len(tokens),
                "business_terms": business_terms,
            },
            **compiled,
            "usage": usage,
            "api_calls": sum(int(row.get("attempt_count") or 1) for row in calls),
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "models": {"fast": fast_model, "reasoning": reasoning_model},
        }
        if include_debug:
            result["decision_traces"] = calls
            result["debug_source"] = source
        return result
    except Exception as exc:
        failed_usage = getattr(exc, "usage", {})
        usage = _add_usage(usage, failed_usage if isinstance(failed_usage, dict) else {})
        failed_attempts = int(getattr(exc, "attempt_count", 0) or 0)
        failed = {
            "version": SEMANTIC_EDIT_VERSION,
            "status": "failed",
            "prompt_version": SEMANTIC_PROMPT_VERSION,
            "reason": f"{exc.__class__.__name__}: {str(exc)[:1000]}",
            "candidates": [],
            "reviews": [],
            "corrections": [],
            "verified_deletions": [],
            "rejected_operations": [],
            "uncertain_operations": [],
            "validation": {"valid": False, "errors": [str(exc)[:1000]]},
            "usage": usage,
            "api_calls": sum(int(row.get("attempt_count") or 1) for row in calls) + failed_attempts,
            "latency_ms": round((time.perf_counter() - started) * 1000),
        }
        if include_debug and str(getattr(exc, "raw_response", "")):
            failed["failed_stage_raw_response"] = str(getattr(exc, "raw_response"))
        return failed


def build_semantic_source(tokens: list[dict[str, Any]], business_terms: list[str]) -> dict[str, Any]:
    _validate_source_tokens(tokens)
    tape: list[dict[str, Any]] = []
    for index, token in enumerate(tokens):
        end = float(token.get("end", token.get("start", 0)) or 0)
        next_start = float(tokens[index + 1].get("start", end) or end) if index + 1 < len(tokens) else end
        pause_ms = max(0, round((next_start - end) * 1000))
        row = {
            "id": str(token.get("id") or ""),
            "t": str(token.get("text") or ""),
            "p": pause_ms if pause_ms >= 80 else 0,
        }
        confidence = token.get("asr_confidence")
        if confidence is not None:
            row["c"] = round(float(confidence), 4)
        risks = risk_flags("", str(token.get("text") or ""), business_terms, [token])
        if risks:
            row["r"] = risks
        tape.append(row)
    return {"token_tape": tape, "business_terms": business_terms}


def detect_local_candidates(tokens: list[dict[str, Any]], business_terms: list[str] | None = None) -> list[dict[str, Any]]:
    business_terms = business_terms or []
    pieces = [str(token.get("text") or "") for token in tokens]
    candidates: list[dict[str, Any]] = []
    occupied_until = -1
    for start in range(len(tokens)):
        if start <= occupied_until:
            continue
        max_size = min(8, (len(tokens) - start) // 2)
        matched = 0
        for size in range(max_size, 0, -1):
            left = pieces[start : start + size]
            right = pieces[start + size : start + size * 2]
            text = "".join(left)
            if left == right and text.strip() and not _punctuation_only(text):
                matched = size
                break
        if not matched:
            continue
        end = start + matched - 1
        repeated_end = start + matched * 2 - 1
        source_text = "".join(pieces[start : end + 1])
        candidate = _span_operation(
            tokens,
            start,
            end,
            operation="deletion",
            source="local_repeat_detector",
            type="stutter" if matched <= 2 else "exact_repeat",
            confidence=1.0,
            reason="相邻文字完全重复，提交语义复核后再决定是否删除",
        )
        candidate["preferred_take"] = "候选删除前一遍，保留后一遍；最终由复核决定"
        candidate["comparison_span"] = {
            "start_token_id": str(tokens[start + matched].get("id") or ""),
            "end_token_id": str(tokens[repeated_end].get("id") or ""),
            "source_text": source_text,
        }
        candidate["risk_flags"] = risk_flags(source_text, "", business_terms, tokens[start : end + 1])
        candidates.append(candidate)
        occupied_until = repeated_end
    return candidates


def normalize_candidate_response(
    parsed: dict[str, Any], tokens: list[dict[str, Any]], business_terms: list[str] | None = None
) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(parsed.get("corrections"), list) or not isinstance(parsed.get("deletions"), list):
        raise ValueError("候选响应必须包含 corrections 和 deletions 数组")
    business_terms = business_terms or []
    corrections = _normalize_operations(parsed.get("corrections"), tokens, "correction", business_terms)
    deletions = _normalize_operations(parsed.get("deletions"), tokens, "deletion", business_terms)
    return {"corrections": corrections, "deletions": deletions}


def merge_candidates(local: list[dict[str, Any]], ai: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[tuple[int, int, str], dict[str, Any]] = {}
    for item in [*local, *ai]:
        key = (int(item["start_i"]), int(item["end_i"]), str(item.get("type") or ""))
        if key in merged:
            sources = set(merged[key].get("evidence_sources") or [merged[key].get("source")])
            sources.add(str(item.get("source") or "ai_candidate"))
            merged[key]["evidence_sources"] = sorted(source for source in sources if source)
            merged[key]["confidence"] = max(float(merged[key].get("confidence", 0)), float(item.get("confidence", 0)))
        else:
            merged[key] = dict(item)
    result = sorted(merged.values(), key=lambda row: (int(row["start_i"]), int(row["end_i"])))
    for index, item in enumerate(result, start=1):
        item["candidate_id"] = f"d{index:04d}"
    return result


def build_review_items(items: list[dict[str, Any]], tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pieces = [str(token.get("text") or "") for token in tokens]
    result: list[dict[str, Any]] = []
    for item in items:
        start, end = int(item["start_i"]), int(item["end_i"])
        before_start, after_end = max(0, start - 32), min(len(tokens) - 1, end + 32)
        without = "".join(pieces[before_start:start] + pieces[end + 1 : after_end + 1])
        result.append(
            {
                "candidate_id": item["candidate_id"],
                "operation": item["operation"],
                "type": item.get("type"),
                "source_text": item["source_text"],
                "replacement": item.get("replacement"),
                "context_before": "".join(pieces[before_start:start]),
                "context_after": "".join(pieces[end + 1 : after_end + 1]),
                "text_after_operation": without if item["operation"] == "deletion" else (
                    "".join(pieces[before_start:start]) + str(item.get("replacement") or "") + "".join(pieces[end + 1 : after_end + 1])
                ),
                "preferred_take": item.get("preferred_take", ""),
                "risk_flags": item.get("risk_flags") or [],
            }
        )
    return result


def normalize_reviews(parsed: dict[str, Any], items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if not isinstance(parsed.get("reviews"), list):
        raise ValueError("复核响应必须包含 reviews 数组")
    expected = {str(item["candidate_id"]) for item in items}
    result: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(parsed["reviews"], start=1):
        if not isinstance(row, dict):
            raise ValueError(f"reviews[{index}] 必须是对象")
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id not in expected or candidate_id in result:
            raise ValueError(f"reviews[{index}] candidate_id 无效或重复")
        verdict = str(row.get("verdict") or "")
        if verdict not in {"approve", "reject", "uncertain"}:
            raise ValueError(f"reviews[{index}] verdict 无效")
        confidence = float(row.get("confidence", 0))
        if not 0 <= confidence <= 1:
            raise ValueError(f"reviews[{index}] confidence 越界")
        result[candidate_id] = {
            "candidate_id": candidate_id,
            "verdict": verdict,
            "confidence": confidence,
            "reason": str(row.get("reason") or ""),
            "preferred_take": str(row.get("preferred_take") or ""),
        }
    if set(result) != expected:
        missing = sorted(expected - set(result))
        raise ValueError(f"复核没有覆盖全部候选：{missing[:8]}")
    return result


def needs_pro_review(item: dict[str, Any], review: dict[str, Any] | None) -> bool:
    if not review:
        return True
    if item.get("type") == "semantic_repeat":
        return True
    if item.get("risk_flags"):
        return True
    if review.get("verdict") == "uncertain" or float(review.get("confidence", 0)) < 0.95:
        return True
    if item.get("operation") == "correction" and correction_requires_audio(item):
        return True
    return False


def correction_requires_audio(item: dict[str, Any]) -> bool:
    if item.get("operation") != "correction":
        return False
    if item.get("risk_flags"):
        return True
    source = str(item.get("source_text") or "")
    replacement = str(item.get("replacement") or "")
    return not (_english_case_only(source, replacement) or _same_pronunciation(source, replacement))


def compile_semantic_decisions(
    tokens: list[dict[str, Any]],
    *,
    candidates: list[dict[str, Any]],
    corrections: list[dict[str, Any]],
    reviews: dict[str, dict[str, Any]],
    pro_reviews: dict[str, dict[str, Any]],
    business_terms: list[str],
) -> dict[str, Any]:
    verified_deletions: list[dict[str, Any]] = []
    verified_corrections: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    uncertain: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    occupied: set[int] = set()

    for item in [*candidates, *corrections]:
        candidate_id = item["candidate_id"]
        review = reviews.get(candidate_id) or {}
        pro = pro_reviews.get(candidate_id)
        review_rows.append({"candidate_id": candidate_id, "flash": review, "pro": pro})
        final_review = pro or review
        verdict = str(final_review.get("verdict") or "uncertain")
        confidence = float(final_review.get("confidence", 0))
        operation = item["operation"]
        threshold = 0.97 if item.get("type") == "semantic_repeat" else 0.95
        generation_ok = item.get("source") == "local_repeat_detector" or float(item.get("confidence", 0)) >= 0.85
        range_indices = set(range(int(item["start_i"]), int(item["end_i"]) + 1))
        hard_risk = bool(set(item.get("risk_flags") or []) & {"digit", "negation"})

        if operation == "deletion":
            approved = (
                item.get("type") in AUTO_DELETE_TYPES
                and generation_ok
                and verdict == "approve"
                and confidence >= threshold
                and not hard_risk
                and not (range_indices & occupied)
            )
        else:
            audio = item.get("audio_evidence") or {}
            replacement_token_texts = _replacement_token_texts(item)
            evidence_ok = (
                _english_case_only(str(item.get("source_text") or ""), str(item.get("replacement") or ""))
                or (
                    _same_pronunciation(str(item.get("source_text") or ""), str(item.get("replacement") or ""))
                    and not item.get("risk_flags")
                )
                or audio.get("supports_replacement") is True
            )
            approved = (
                generation_ok
                and verdict == "approve"
                and confidence >= 0.95
                and evidence_ok
                and replacement_token_texts is not None
                and not (range_indices & occupied)
            )

        enriched = {**item, "independent_review": review, "pro_review": pro, "final_verdict": verdict}
        if operation == "correction" and replacement_token_texts is not None:
            enriched["replacement_token_texts"] = replacement_token_texts
        if approved:
            occupied.update(range_indices)
            enriched["verification"] = {
                "status": "verified",
                "review_confidence": confidence,
                "method": "flash_review" if not pro else "pro_escalation_review",
            }
            if operation == "deletion":
                verified_deletions.append(enriched)
            else:
                verified_corrections.append(enriched)
        elif verdict == "reject" or hard_risk or (operation == "correction" and replacement_token_texts is None):
            enriched["decision_status"] = "rejected"
            if operation == "correction" and replacement_token_texts is None:
                enriched["rejection_reason"] = "replacement_cannot_preserve_token_count"
            rejected.append(enriched)
        else:
            enriched["decision_status"] = "uncertain"
            uncertain.append(enriched)

    validation = validate_compiled_operations(tokens, verified_deletions, verified_corrections)
    critical_uncertain = [row for row in uncertain if row.get("risk_flags")]
    quality_status = "needs_review" if critical_uncertain else ("safe_output" if uncertain else "passed")
    return {
        "candidates": candidates,
        "reviews": review_rows,
        "correction_candidates": corrections,
        "corrections": verified_corrections,
        "verified_deletions": verified_deletions,
        "delete_ranges": verified_deletions,
        "deletion_candidates": candidates,
        "rejected_operations": rejected,
        "uncertain_operations": uncertain,
        "validation": validation,
        "semantic_quality_status": quality_status,
        "uncertain_operation_count": len(uncertain),
        "critical_uncertain_count": len(critical_uncertain),
    }


def validate_compiled_operations(
    tokens: list[dict[str, Any]], deletions: list[dict[str, Any]], corrections: list[dict[str, Any]]
) -> dict[str, Any]:
    _validate_source_tokens(tokens)
    covered: set[int] = set()
    errors: list[str] = []
    for row in [*deletions, *corrections]:
        start, end = int(row["start_i"]), int(row["end_i"])
        indices = set(range(start, end + 1))
        if indices & covered:
            errors.append(f"操作范围重叠：{row.get('candidate_id')}")
        covered.update(indices)
        expected = "".join(str(token.get("text") or "") for token in tokens[start : end + 1])
        if expected != str(row.get("source_text") or ""):
            errors.append(f"原文不一致：{row.get('candidate_id')}")
        if row.get("operation") == "correction":
            replacement_parts = row.get("replacement_token_texts") or []
            if len(replacement_parts) != end - start + 1 or "".join(str(value) for value in replacement_parts) != str(row.get("replacement") or ""):
                errors.append(f"纠错 token 映射无效：{row.get('candidate_id')}")
    deleted = {index for row in deletions for index in range(int(row["start_i"]), int(row["end_i"]) + 1)}
    retained = [index for index in range(len(tokens)) if index not in deleted]
    return {
        "valid": not errors,
        "errors": errors,
        "token_coverage": 1.0 if len(deleted) + len(retained) == len(tokens) else 0.0,
        "deleted_token_count": len(deleted),
        "retained_token_count": len(retained),
    }


def risk_flags(
    source_text: str, replacement: str, business_terms: list[str], tokens: list[dict[str, Any]]
) -> list[str]:
    combined = source_text + replacement
    flags: list[str] = []
    if re.search(r"\d", combined):
        flags.append("digit")
    if any(word in combined for word in NEGATIONS):
        flags.append("negation")
    if any(term and (term in source_text or term in replacement) for term in business_terms):
        flags.append("business_term")
    confidences = [token.get("asr_confidence") for token in tokens if token.get("asr_confidence") is not None]
    if confidences and min(float(value) for value in confidences) < 0.75:
        flags.append("low_asr_confidence")
    return flags


def _normalize_operations(
    values: Any, tokens: list[dict[str, Any]], operation: str, business_terms: list[str]
) -> list[dict[str, Any]]:
    if not isinstance(values, list):
        raise ValueError(f"{operation} 候选必须是数组")
    ids = [str(token.get("id") or "") for token in tokens]
    index_by_id = {token_id: index for index, token_id in enumerate(ids)}
    result: list[dict[str, Any]] = []
    for item_index, item in enumerate(values, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"{operation}[{item_index}] 必须是对象")
        start_id = str(item.get("start_token_id") or "")
        end_id = str(item.get("end_token_id") or "")
        if start_id not in index_by_id or end_id not in index_by_id:
            raise ValueError(f"{operation}[{item_index}] 引用了不存在的 token")
        start, end = index_by_id[start_id], index_by_id[end_id]
        if end < start:
            raise ValueError(f"{operation}[{item_index}] 范围倒序")
        source_text = "".join(str(token.get("text") or "") for token in tokens[start : end + 1])
        if source_text != str(item.get("source_text") or ""):
            raise ValueError(f"{operation}[{item_index}] source_text 与 token 不一致，期望“{source_text}”")
        confidence = float(item.get("confidence", 0))
        if not 0 <= confidence <= 1:
            raise ValueError(f"{operation}[{item_index}] confidence 越界")
        if operation == "deletion" and str(item.get("type") or "") not in AUTO_DELETE_TYPES:
            continue
        row = _span_operation(
            tokens,
            start,
            end,
            operation=operation,
            source="deepseek_candidate",
            confidence=confidence,
            reason=str(item.get("reason") or ""),
            type=str(item.get("type") or "") if operation == "deletion" else None,
        )
        if operation == "correction":
            replacement = str(item.get("replacement") or "")
            if not replacement or replacement == source_text:
                continue
            row["replacement"] = replacement
        else:
            row["preferred_take"] = str(item.get("preferred_take") or "")
        row["risk_flags"] = risk_flags(source_text, str(row.get("replacement") or ""), business_terms, tokens[start : end + 1])
        result.append(row)
    result.sort(key=lambda row: (int(row["start_i"]), int(row["end_i"])))
    prefix = "c" if operation == "correction" else "d-ai"
    for index, row in enumerate(result, start=1):
        row["candidate_id"] = f"{prefix}{index:04d}"
    return result


def _span_operation(tokens: list[dict[str, Any]], start: int, end: int, **values: Any) -> dict[str, Any]:
    row = {
        **values,
        "start_i": start,
        "end_i": end,
        "start_token_id": str(tokens[start].get("id") or ""),
        "end_token_id": str(tokens[end].get("id") or ""),
        "token_ids": [str(token.get("id") or "") for token in tokens[start : end + 1]],
        "source_text": "".join(str(token.get("text") or "") for token in tokens[start : end + 1]),
        "source_indices": [start, end],
    }
    if row.get("type") is None:
        row.pop("type", None)
    return row


def _call_json(
    base_url: str,
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    user_payload: dict[str, Any],
    timeout: float,
    reasoning_effort: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not base_url or not api_key or not model:
        raise ValueError("DeepSeek语义编辑配置不完整")
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": 8192,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))},
        ],
    }
    if "v4" in model.casefold():
        payload["thinking"] = {"type": "enabled"}
        payload["reasoning_effort"] = reasoning_effort
    else:
        payload["temperature"] = 0
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=max(float(timeout), 30.0)) as response:
        body = json.loads(response.read().decode("utf-8"))
    raw = str(body["choices"][0].get("message", {}).get("content") or "")
    parsed = _parse_json(raw)
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    return parsed, {
        "model": model,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "usage": {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        },
        "raw_response": raw,
    }


def _call_json_with_retry(
    base_url: str,
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    user_payload: dict[str, Any],
    timeout: float,
    reasoning_effort: str,
    validator: Callable[[dict[str, Any]], Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    errors: list[str] = []
    total_usage = _empty_usage()
    last_raw_response = ""
    for attempt in range(1, 3):
        try:
            parsed, trace = _call_json(
                base_url,
                api_key=api_key,
                model=model,
                system_prompt=(
                    system_prompt
                    if attempt == 1
                    else system_prompt + "\n上次响应未通过结构校验：" + errors[-1][:600] + "。只修正结构和锚点，重新返回完整 JSON。"
                ),
                user_payload=user_payload,
                timeout=timeout,
                reasoning_effort=reasoning_effort,
            )
            total_usage = _add_usage(total_usage, trace.get("usage") or {})
            last_raw_response = str(trace.get("raw_response") or "")
            if validator is not None:
                validator(parsed)
            trace["attempt_count"] = attempt
            trace["retry_errors"] = errors
            trace["usage"] = total_usage
            return parsed, trace
        except (ValueError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            errors.append(f"{exc.__class__.__name__}: {str(exc)[:800]}")
    raise SemanticStageError(
        "DeepSeek 两次响应都未通过结构校验：" + "；".join(errors),
        attempt_count=2,
        usage=total_usage,
        raw_response=last_raw_response,
    )


def _parse_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("DeepSeek 必须返回 JSON 对象")
    return value


def _validate_source_tokens(tokens: list[dict[str, Any]]) -> None:
    if not tokens:
        raise ValueError("ASR token 为空")
    ids = [str(token.get("id") or "") for token in tokens]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("ASR token ID 必须非空且全片唯一")
    previous_end = -1.0
    for index, token in enumerate(tokens):
        start = float(token.get("start", 0) or 0)
        end = float(token.get("end", start) or start)
        if end < start or start + 0.2 < previous_end:
            raise ValueError(f"ASR token 时间顺序错误：{index}")
        previous_end = max(previous_end, end)


def _same_pronunciation(source: str, replacement: str) -> bool:
    if not source or not replacement or len(source) != len(replacement):
        return False
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return False
    return lazy_pinyin(source, style=Style.NORMAL, errors="default") == lazy_pinyin(
        replacement, style=Style.NORMAL, errors="default"
    )


def _replacement_token_texts(item: dict[str, Any]) -> list[str] | None:
    token_ids = [str(value) for value in item.get("token_ids", []) if str(value)]
    replacement = str(item.get("replacement") or "")
    if not token_ids or not replacement:
        return None
    if len(token_ids) == 1:
        return [replacement]
    if len(replacement) == len(token_ids):
        return list(replacement)
    return None


def _english_case_only(source: str, replacement: str) -> bool:
    return bool(source) and source.casefold() == replacement.casefold() and source != replacement


def _clean_terms(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        term = " ".join(str(value).strip().split())
        if term and term not in seen:
            seen.add(term)
            result.append(term)
    return result[:5000]


def _punctuation_only(text: str) -> bool:
    return not any(char.isalnum() or "\u4e00" <= char <= "\u9fff" for char in text)


def _empty_usage() -> dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _add_usage(left: dict[str, int], right: dict[str, Any]) -> dict[str, int]:
    return {key: int(left.get(key, 0)) + int(right.get(key, 0) or 0) for key in _empty_usage()}

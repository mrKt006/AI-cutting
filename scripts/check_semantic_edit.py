from __future__ import annotations

import sys
import json
import tempfile
import urllib.error
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asr_provider import (  # noqa: E402
    normalize_bigmodel_response,
    recognize_bigmodel_flash,
    recognize_bigmodel_standard,
    transcribe_audio,
)
from caption_planner import (  # noqa: E402
    CAPTION_SEQUENCE_REPAIR_VERSION,
    CAPTION_WINDOW_PROMPT,
    CAPTION_WINDOW_VERSION,
    _build_caption_windows,
    _build_caption_sequence_choices,
    _normalize_caption_sequence_choice,
    apply_caption_sequence_repairs,
    detect_caption_sequence_risks,
    merge_caption_plans,
    normalize_caption_repair_response,
    normalize_caption_sequence_audit,
    normalize_caption_window_response,
    plan_caption_windows,
    repair_caption_sequence,
)
from semantic_edit import (  # noqa: E402
    CANDIDATE_PROMPT,
    REVIEW_PROMPT,
    _same_pronunciation,
    analyze_semantic_edits,
    bounded_span_calibration_targets,
    build_bounded_span_choice_items,
    build_compiled_audit_groups,
    build_review_items,
    build_semantic_source,
    build_semantic_windows,
    compile_semantic_decisions,
    correction_to_repeat_deletion,
    deletion_changes_question_to_statement,
    deletion_splits_aabb_reduplication,
    deletion_removes_unique_complete_question,
    deletion_removes_unique_instruction_frame,
    detect_local_candidates,
    detect_local_correction_candidates,
    merge_candidates,
    normalize_candidate_response,
    normalize_bounded_span_choices,
    normalize_compiled_audits,
    normalize_span_repairs,
    rollback_failed_compiled_audits,
    span_repair_targets,
)
from llm_analysis import (  # noqa: E402
    _is_adverbial_ba_boundary,
    _lexical_protected_breaks,
    _materialize_holistic_index_result,
    analyze_transcript,
)
from subtitle_layout import tokens_from_text  # noqa: E402


def lossless_proof(**overrides):
    proof = {
        "failure_expression": True,
        "same_syntactic_role": True,
        "proposition_preserved": True,
        "discourse_function_preserved": True,
        "information_loss": False,
        "edited_text_fluent": True,
        "span_exact": True,
    }
    proof.update(overrides)
    return proof


def main() -> int:
    # Prompt contract: discover and审计“后句覆盖前句”的改口，不把所有差异都误判为递进。
    assert "同一个表达任务" in CANDIDATE_PROMPT
    assert "后句取代前句" in CANDIDATE_PROMPT
    assert "更完整版本" in CANDIDATE_PROMPT
    assert "无法确定时降低 confidence，但仍输出候选" in CANDIDATE_PROMPT
    assert "完整包含 A 的有效命题" in REVIEW_PROMPT
    assert "不自动构成信息损失" in REVIEW_PROMPT
    assert "必须指出其新增的独立语义功能" in REVIEW_PROMPT

    anchored_tokens = tokens_from_text("每天每天几十个精准客资进来", 0.0, 3.0, prefix="anchored")
    anchored_source = build_semantic_source(anchored_tokens, [])
    assert anchored_source["format"] == "anchored-readable-windows-v1"
    assert "token_tape" not in anchored_source
    assert anchored_source["windows"][0]["readable_transcript"].startswith("<W001-A001>每天每天")
    anchored_response = normalize_candidate_response({
        "version": "semantic-edit-candidates-v2",
        "corrections": [],
        "deletions": [{
            "anchor": "W001-A001",
            "source_text": "每天",
            "occurrence": 2,
            "type": "exact_repeat",
            "confidence": 0.98,
            "reason": "第二遍是重复口吃",
            "preferred_take": "保留第一遍",
        }],
    }, anchored_tokens, anchors=build_semantic_windows(anchored_tokens, [])[0]["anchor_map"], allowed_range=(0, len(anchored_tokens) - 1), window_id="W001")
    assert anchored_response["deletions"][0]["source_indices"] == [2, 3]
    assert anchored_response["deletions"][0]["anchor"] == "W001-A001"

    repair_tokens = tokens_from_text("了这10万的他说早知道我就交了这9万8的加盟费", 0.0, 4.0, prefix="repair")
    repair_window = build_semantic_windows(repair_tokens, [])[0]
    oversized = normalize_candidate_response({
        "version": "semantic-edit-candidates-v2",
        "corrections": [],
        "deletions": [{
            "anchor": "W001-A001",
            "source_text": "了这10万的他说早知道我就交了这9万8的加盟费",
            "occurrence": 1,
            "type": "false_start",
            "confidence": 0.9,
            "reason": "范围过大",
            "preferred_take": "保留后句最终版本",
        }],
    }, repair_tokens, anchors=repair_window["anchor_map"], allowed_range=(0, len(repair_tokens) - 1), window_id="W001")["deletions"][0]
    oversized["candidate_id"] = "d0001"
    oversized_review = {
        "d0001": {
            "candidate_id": "d0001",
            "verdict": "reject",
            "confidence": 0.99,
            "reason": "删除范围过大，仅了这10万的应删除",
            "preferred_take": "他说早知道我就交了这9万8的加盟费",
            "proof": lossless_proof(span_exact=False, information_loss=True),
        }
    }
    assert span_repair_targets([oversized], oversized_review) == [oversized]
    repaired = normalize_span_repairs({
        "version": "semantic-span-repairs-v1",
        "repairs": [{
            "candidate_id": "d0001",
            "action": "replace",
            "anchor": "W001-A001",
            "source_text": "了这10万的",
            "occurrence": 1,
            "type": "false_start",
            "confidence": 0.99,
            "reason": "只移除失败起句",
            "preferred_take": "他说早知道我就交了这9万8的加盟费",
        }],
    }, [oversized], repair_tokens, [], repair_window["anchor_map"])
    assert repaired[0]["source_text"] == "了这10万的"
    assert repaired[0]["parent_candidate_id"] == "d0001"
    restart_tokens = tokens_from_text(
        "他对我说早知道我就交了这10万的他说早知道我就交了这9万8的加盟费",
        0.0, 6.0, prefix="restart-repair",
    )
    first_take_token_count = len(tokens_from_text(
        "他对我说早知道我就交了这10万的", 0.0, 3.0, prefix="first-take"
    ))
    for token_index, token in enumerate(restart_tokens):
        token["id"] = f"u0001-w{token_index + 1:04d}" if token_index < first_take_token_count else f"u0002-w{token_index - first_take_token_count + 1:04d}"
    restart_local_candidates = detect_local_candidates(restart_tokens)
    assert any(
        row.get("source") == "local_restart_detector"
        and row["source_text"] == "他对我说早知道我就交了这10万的"
        for row in restart_local_candidates
    )
    restart_window = build_semantic_windows(restart_tokens, [])[0]
    truncated_restart = normalize_candidate_response({
        "version": "semantic-edit-candidates-v2",
        "corrections": [],
        "deletions": [{
            "anchor": "W001-A001",
            "source_text": "早知道我就交了这10万的",
            "occurrence": 1,
            "type": "false_start",
            "confidence": 0.9,
            "reason": "前一遍数字和表达未完成",
            "preferred_take": "保留“他说早知道我就交了这9万8的加盟费”",
        }],
    }, restart_tokens, anchors=restart_window["anchor_map"], allowed_range=(0, len(restart_tokens) - 1), window_id="W001")["deletions"][0]
    truncated_restart["candidate_id"] = "d0002"
    restart_review = {
        "d0002": {
            "candidate_id": "d0002", "verdict": "reject", "confidence": 0.95,
            "reason": "方向正确，但当前范围删除后接缝不流畅",
            "preferred_take": "保留后一遍完整表达",
            "proof": lossless_proof(edited_text_fluent=False),
        }
    }
    assert span_repair_targets([truncated_restart], restart_review) == [truncated_restart]
    expanded_restart = normalize_span_repairs({
        "version": "semantic-span-repairs-v1",
        "repairs": [{
            "candidate_id": "d0002",
            "action": "replace",
            "anchor": "W001-A001",
            "source_text": "他对我说早知道我就交了这10万的",
            "occurrence": 1,
            "type": "false_start",
            "confidence": 0.99,
            "reason": "覆盖完整失败起句，避免删除后残留他说",
            "preferred_take": "保留“他说早知道我就交了这9万8的加盟费”",
        }],
    }, [truncated_restart], restart_tokens, [], restart_window["anchor_map"])
    assert expanded_restart[0]["source_indices"][0] == 0
    assert expanded_restart[0]["source_text"].startswith("他对我说")
    kept_restart = normalize_span_repairs({
        "version": "semantic-span-repairs-v1",
        "repairs": [{
            "candidate_id": "d0002", "action": "keep", "confidence": 0.99,
            "reason": "原范围已经覆盖完整失败起句", "preferred_take": "保留后一遍",
        }],
    }, [truncated_restart], restart_tokens, [], restart_window["anchor_map"])
    assert kept_restart[0]["source"] == "pro_span_repair"
    assert kept_restart[0]["parent_candidate_id"] == "d0002"
    calibrated_compile = compile_semantic_decisions(
        restart_tokens,
        candidates=expanded_restart,
        corrections=[],
        reviews={expanded_restart[0]["candidate_id"]: {
            "candidate_id": expanded_restart[0]["candidate_id"],
            "verdict": "approve",
            "confidence": 0.95,
            "reason": "完整失败起句已由后一遍正确数字表达覆盖",
            "preferred_take": "保留“他说早知道我就交了这9万8的加盟费”",
            "proof": lossless_proof(),
        }},
        pro_reviews={},
        business_terms=[],
    )
    assert calibrated_compile["verified_deletions"][0]["source_text"].startswith("他对我说")

    bounded_text = "我见过太多人倒在了这认为的自我努力跟自我摸索的道路上"
    bounded_tokens = tokens_from_text(
        bounded_text, 0.0, 6.0, prefix="bounded-span"
    )
    bounded_start = bounded_text.index("这认为的自我")
    bounded_end = bounded_start + len("这认为的自我") - 1
    bounded_candidate = {
        "candidate_id": "d0099", "operation": "deletion",
        "source": "local_restart_detector", "type": "false_start",
        "confidence": 0.87, "start_i": bounded_start, "end_i": bounded_end,
        "source_text": "这认为的自我", "source_indices": [bounded_start, bounded_end],
        "token_ids": [row["id"] for row in bounded_tokens[bounded_start : bounded_end + 1]],
        "preferred_take": "保留自我努力跟自我摸索", "comparison_span": {"source_text": "自我"},
        "risk_flags": [],
    }
    bounded_review = {
        "candidate_id": "d0099", "verdict": "approve", "confidence": 0.95,
        "reason": "方向像改口但范围仍需校准", "proof": lossless_proof(),
    }
    assert bounded_span_calibration_targets(
        [bounded_candidate], {"d0099": bounded_review}
    ) == [bounded_candidate]
    bounded_items = build_bounded_span_choice_items([bounded_candidate], bounded_tokens)
    correct_choice = next(
        row for row in bounded_items[0]["options"] if row["deleted_text"] == "这认为的"
    )
    assert all(
        row["source_indices"][0] == bounded_start for row in bounded_items[0]["options"]
    )
    assert correct_choice["edited_text"].endswith("倒在了自我努力跟自我摸索的道路上")
    calibrated_rows = normalize_bounded_span_choices({
        "version": "semantic-bounded-span-choice-v1",
        "choices": [{
            "candidate_id": "d0099", "choice_id": correct_choice["choice_id"],
            "confidence": 0.99, "reason": "保留并列结构中的第一处自我",
        }],
    }, [bounded_candidate], bounded_tokens, [])
    assert calibrated_rows[0]["source_text"] == "这认为的"
    assert calibrated_rows[0]["source"] == "pro_bounded_span_choice"
    assert calibrated_rows[0]["calibration_confidence"] == 0.99
    calibrated_flash = {
        "candidate_id": "d0099c1", "verdict": "approve", "confidence": 0.95,
        "reason": "精确子范围删后保留完整并列结构", "proof": lossless_proof(),
    }
    calibrated_pro = {
        **calibrated_flash, "confidence": 0.90,
    }
    calibrated_provisional = compile_semantic_decisions(
        bounded_tokens,
        candidates=calibrated_rows,
        corrections=[],
        reviews={"d0099c1": calibrated_flash},
        pro_reviews={"d0099c1": calibrated_pro},
        business_terms=[],
    )
    assert len(calibrated_provisional["verified_deletions"]) == 1
    calibrated_groups = build_compiled_audit_groups(
        bounded_tokens, calibrated_provisional["verified_deletions"]
    )
    calibrated_rollback = normalize_compiled_audits({
        "version": "semantic-compiled-audit-v1",
        "audits": [{
            "group_id": "G001", "verdict": "rollback", "confidence": 0.99,
            "reason": "最终删后文稿仍不确定",
            "proof": {
                "meaning_preserved": False, "edited_text_fluent": True,
                "one_final_take": True, "no_failed_attempt": True,
            },
        }],
    }, calibrated_groups)
    calibrated_safe = rollback_failed_compiled_audits(
        bounded_tokens, calibrated_provisional, calibrated_groups, calibrated_rollback
    )
    assert not calibrated_safe["verified_deletions"]
    kept_bounded = normalize_bounded_span_choices({
        "version": "semantic-bounded-span-choice-v1",
        "choices": [{
            "candidate_id": "d0099", "choice_id": "KEEP",
            "confidence": 0.99, "reason": "没有无损方案",
        }],
    }, [bounded_candidate], bounded_tokens, [])
    assert kept_bounded == []
    retained_conflict = compile_semantic_decisions(
        repair_tokens,
        candidates=[oversized],
        corrections=[],
        reviews={
            "d0001": {
                "candidate_id": "d0001",
                "verdict": "approve",
                "confidence": 0.99,
                "reason": "错误批准",
                "preferred_take": "保留“他说早知道我就交了这9万8的加盟费”",
                "proof": lossless_proof(),
            }
        },
        pro_reviews={},
        business_terms=[],
    )
    assert not retained_conflict["verified_deletions"]
    assert retained_conflict["rejected_operations"][0]["rejection_reason"] == (
        "deletion_contains_declared_retained_text"
    )

    # “保留 B，删除 A” must not mark both quoted spans as retained.  This
    # previously blocked valid corrections such as 错路 -> 弯路.
    restart_word_tokens = tokens_from_text("少走错路少走弯路", 0.0, 2.0, prefix="restart-word")
    restart_word_window = build_semantic_windows(restart_word_tokens, [])[0]
    restart_word_candidate = normalize_candidate_response({
        "version": "semantic-edit-candidates-v2",
        "corrections": [],
        "deletions": [{
            "anchor": "W001-A001",
            "source_text": "少走错路",
            "occurrence": 1,
            "type": "false_start",
            "confidence": 0.9,
            "reason": "后一遍纠正了口误",
            "preferred_take": "保留“少走弯路”，删除“少走错路”。",
        }],
    }, restart_word_tokens, anchors=restart_word_window["anchor_map"], allowed_range=(0, len(restart_word_tokens) - 1), window_id="W001")["deletions"][0]
    restart_word_candidate["candidate_id"] = "d-restart-word"
    restart_word_compile = compile_semantic_decisions(
        restart_word_tokens,
        candidates=[restart_word_candidate],
        corrections=[],
        reviews={"d-restart-word": {
            "candidate_id": "d-restart-word",
            "verdict": "approve",
            "confidence": 0.95,
            "reason": "前一遍是口误，后一遍完整纠正",
            "preferred_take": "保留“少走弯路”，删除“少走错路”。",
            "proof": lossless_proof(),
        }},
        pro_reviews={},
        business_terms=[],
    )
    assert restart_word_compile["verified_deletions"][0]["source_text"] == "少走错路"

    # Identical text in two immediately adjacent occurrences is occurrence-
    # safe: deleting the first still leaves the quoted retained take.  The
    # exception must not apply to the same words reused later in a new clause.
    adjacent_repeat_tokens = tokens_from_text("合伙人更重要合伙人更重要", 0.0, 2.0, prefix="adjacent-repeat")
    adjacent_repeat_window = build_semantic_windows(adjacent_repeat_tokens, [])[0]
    adjacent_repeat_candidate = normalize_candidate_response({
        "version": "semantic-edit-candidates-v2",
        "corrections": [],
        "deletions": [{
            "anchor": "W001-A001",
            "source_text": "合伙人更重要",
            "occurrence": 1,
            "type": "exact_repeat",
            "confidence": 0.9,
            "reason": "连续重复一遍",
            "preferred_take": "保留第二次“合伙人更重要”，删除第一次。",
        }],
    }, adjacent_repeat_tokens, anchors=adjacent_repeat_window["anchor_map"], allowed_range=(0, len(adjacent_repeat_tokens) - 1), window_id="W001")["deletions"][0]
    adjacent_repeat_candidate["candidate_id"] = "d-adjacent-repeat"
    adjacent_repeat_compile = compile_semantic_decisions(
        adjacent_repeat_tokens,
        candidates=[adjacent_repeat_candidate],
        corrections=[],
        reviews={"d-adjacent-repeat": {
            "candidate_id": "d-adjacent-repeat",
            "verdict": "approve",
            "confidence": 0.95,
            "reason": "第一遍被紧邻的第二遍逐字覆盖",
            "preferred_take": "保留第二次“合伙人更重要”，删除第一次。",
            "proof": lossless_proof(),
        }},
        pro_reviews={},
        business_terms=[],
    )
    assert adjacent_repeat_compile["verified_deletions"][0]["source_text"] == "合伙人更重要"

    aabb_tokens = tokens_from_text("颤颤巍巍地递交资料", 0.0, 2.0, prefix="aabb")
    aabb_candidate = {
        "candidate_id": "d-aabb",
        "operation": "deletion",
        "source": "deepseek_candidate",
        "type": "stutter",
        "confidence": 0.99,
        "start_i": 0,
        "end_i": 1,
        "start_token_id": aabb_tokens[0]["id"],
        "end_token_id": aabb_tokens[1]["id"],
        "token_ids": [aabb_tokens[0]["id"], aabb_tokens[1]["id"]],
        "source_text": "颤颤",
        "source_indices": [0, 1],
        "preferred_take": "保留巍巍地递交资料",
        "risk_flags": [],
    }
    assert deletion_splits_aabb_reduplication(aabb_tokens, aabb_candidate)
    aabb_compile = compile_semantic_decisions(
        aabb_tokens,
        candidates=[aabb_candidate],
        corrections=[],
        reviews={"d-aabb": {
            "candidate_id": "d-aabb",
            "verdict": "approve",
            "confidence": 1.0,
            "reason": "错误地当成口吃",
            "preferred_take": "巍巍地递交资料",
            "proof": lossless_proof(),
        }},
        pro_reviews={},
        business_terms=[],
    )
    assert not aabb_compile["verified_deletions"]
    assert aabb_compile["rejected_operations"][0]["rejection_reason"] == "aabb_lexical_reduplication"

    assert _is_adverbial_ba_boundary("走到门口颤颤巍巍的", "把手中的辞职信")
    assert _is_adverbial_ba_boundary("他犹犹豫豫地", "将资料递过去")
    assert not _is_adverbial_ba_boundary("老板选择的", "把产品做好")

    caption_breaks = normalize_caption_window_response({
        "version": "caption-boundary-ratings-v2",
        "breaks": [{
            "anchor": "W001-A001",
            "end_text": "每天",
            "occurrence": 2,
            "grade": "acceptable",
            "reason": "完整时间状语后",
        }],
    }, anchored_tokens, anchors=build_semantic_windows(anchored_tokens, [])[0]["anchor_map"], allowed_range=(0, len(anchored_tokens) - 1), window_id="W001")
    assert caption_breaks[0]["after_i"] == 3
    exhaustive_ratings = normalize_caption_window_response({
        "version": "caption-boundary-ratings-v3",
        "ratings": "002300000000",
    }, anchored_tokens, anchors=build_semantic_windows(anchored_tokens, [])[0]["anchor_map"], allowed_range=(0, len(anchored_tokens) - 1), window_id="W001")
    assert [(row["after_i"], row["grade"]) for row in exhaustive_ratings] == [
        (2, "acceptable"), (3, "preferred"),
    ]
    dense_ratings = normalize_caption_window_response({
        "version": "caption-boundary-ratings-v5",
        "ratings": "02340",
    }, anchored_tokens, anchors={}, allowed_range=(0, 9), accepted_range=(2, 6), window_id="W001")
    assert [(row["after_i"], row["grade"]) for row in dense_ratings] == [
        (3, "acceptable"), (4, "preferred"), (5, "mandatory"),
    ]
    exact_segments = normalize_caption_window_response({
        "version": "caption-boundary-ratings-v2",
        "segments": [
            {"text": "每天", "grade": "acceptable"},
            {"text": "每天几十个", "grade": "preferred"},
            {"text": "精准客资进来", "grade": "preferred"},
        ],
    }, anchored_tokens, anchors=build_semantic_windows(anchored_tokens, [])[0]["anchor_map"], allowed_range=(0, len(anchored_tokens) - 1), window_id="W001")
    assert [row["after_i"] for row in exact_segments] == [1, 6]
    at_limit_microblocks = normalize_caption_window_response({
            "version": CAPTION_WINDOW_VERSION,
            "segments": [
                {"text": "每天每天几十个精准客资", "grade": "acceptable"},
                {"text": "进来", "grade": "preferred"},
            ],
        }, anchored_tokens, anchors=build_semantic_windows(anchored_tokens, [])[0]["anchor_map"], allowed_range=(0, len(anchored_tokens) - 1), window_id="W001")
    assert at_limit_microblocks[0]["planning_overflow"] is False
    runaway_window_tokens = tokens_from_text(
        "这是一段明显没有执行分组要求而整段返回的超长字幕规划内容",
        0.0,
        4.0,
        prefix="runaway-caption-window",
    )
    try:
        normalize_caption_window_response({
            "version": CAPTION_WINDOW_VERSION,
            "segments": [{
                "text": "".join(token["text"] for token in runaway_window_tokens),
                "grade": "mandatory",
            }],
        }, runaway_window_tokens, anchors={}, allowed_range=(0, len(runaway_window_tokens) - 1), window_id="W001")
    except ValueError as exc:
        assert "粗分组上限" in str(exc)
    else:
        raise AssertionError("整窗长文不得伪装成一个有效字幕语义块")
    repair_candidates = [
        {"id": "B000011", "left": "现在的视频号", "right": "是三个平台里", "pause_ms": 0},
        {"id": "B000019", "left": "现在的视频号是三个", "right": "平台里最好做的", "pause_ms": 200},
    ]
    repaired_boundary = normalize_caption_repair_response({
        "version": "caption-boundary-repair-v1",
        "choices": [{
            "id": "B000011", "grade": "preferred", "reason": "主语话题完整",
        }],
    }, repair_candidates, {19}, window_id="REPAIR001")
    assert repaired_boundary[0]["after_i"] == 11
    try:
        normalize_caption_repair_response({
            "version": "caption-boundary-repair-v1",
            "choices": [{
                "id": "B000019", "grade": "preferred", "reason": "重复旧答案",
            }],
        }, repair_candidates, {19}, window_id="REPAIR001")
    except ValueError as exc:
        assert "已被拒绝" in str(exc)
    else:
        raise AssertionError("局部修复不得重新返回已被语法门拒绝的边界")
    audit_rows = [{"display_text": "挂载企微客户", "source_indices": [0, 5]}, {"display_text": "刷到感兴趣", "source_indices": [6, 10]}]
    normalized_audit = normalize_caption_sequence_audit({
        "version": "caption-sequence-audit-v3",
        "issues": [{
            "type": "misplaced_boundary",
            "caption_number": 1,
            "confidence": 0.98,
            "reason": "客户是右侧新分句的主语",
            "category": "forced_misread",
        }],
    }, audit_rows)
    assert normalized_audit["actionable_issues"][0]["caption_number"] == 1
    risk_tokens = tokens_from_text("而是为了记得出发", 0.0, 1.6, prefix="risk")
    risk_captions = [
        {"display_text": "而是为了", "source_indices": [0, 3]},
        {"display_text": "记得出发", "source_indices": [4, 7]},
    ]
    risks = detect_caption_sequence_risks(risk_tokens, risk_captions)
    assert risks["actionable_issues"][0]["category"] == "dangling_function"
    orphan_tail_tokens = tokens_from_text(
        "我坐在堆积如山的面膜仓库", 0.0, 2.0, prefix="orphan-tail-risk"
    )
    orphan_tail_risks = detect_caption_sequence_risks(
        orphan_tail_tokens,
        [
            {"display_text": "我坐在堆积如山的面膜", "source_indices": [0, 9]},
            {"display_text": "仓库", "source_indices": [10, 11]},
        ],
    )
    assert any(
        issue["category"] == "short_fragment"
        for issue in orphan_tail_risks["actionable_issues"]
    )
    particle_tail_tokens = tokens_from_text(
        "被压制住很多年呢", 0.0, 1.8, prefix="particle-tail-risk"
    )
    particle_tail_risks = detect_caption_sequence_risks(
        particle_tail_tokens,
        [
            {"display_text": "被压制住很多年", "source_indices": [0, 6]},
            {"display_text": "呢", "source_indices": [7, 7]},
        ],
    )
    assert any(
        issue["category"] == "short_fragment"
        and issue["left"] == "呢"
        for issue in particle_tail_risks["actionable_issues"]
    )
    natural_particle_tail = detect_caption_sequence_risks(
        particle_tail_tokens,
        [
            {"display_text": "被压制住很多年呢", "source_indices": [0, 7]},
        ],
    )
    assert not natural_particle_tail["actionable_issues"], natural_particle_tail
    adverb_chain_tokens = tokens_from_text(
        "但是我必定一定要负责", 0.0, 2.0, prefix="adverb-chain-risk"
    )
    adverb_chain_end = len("但是我必定") - 1
    adverb_chain_risks = detect_caption_sequence_risks(
        adverb_chain_tokens,
        [
            {"display_text": "但是我必定", "source_indices": [0, adverb_chain_end]},
            {
                "display_text": "一定要负责",
                "source_indices": [adverb_chain_end + 1, len(adverb_chain_tokens) - 1],
            },
        ],
    )
    assert adverb_chain_risks["actionable_issues"][0]["category"] == "dangling_function"
    pronoun_attribute_tokens = tokens_from_text(
        "能够给他们解决他们最真实的问题", 0.0, 3.0, prefix="pronoun-attribute-risk"
    )
    pronoun_attribute_end = len("能够给他们解决他们") - 1
    pronoun_attribute_risks = detect_caption_sequence_risks(
        pronoun_attribute_tokens,
        [
            {
                "display_text": "能够给他们解决他们",
                "source_indices": [0, pronoun_attribute_end],
            },
            {
                "display_text": "最真实的问题",
                "source_indices": [pronoun_attribute_end + 1, len(pronoun_attribute_tokens) - 1],
            },
        ],
    )
    assert pronoun_attribute_risks["actionable_issues"][0]["category"] == "forced_misread"
    short_head_tokens = tokens_from_text(
        "今年有一批从来不敢出镜的老板",
        0.0,
        3.0,
        prefix="short-head-risk",
    )
    short_head_risks = detect_caption_sequence_risks(
        short_head_tokens,
        [
            {"display_text": "今年", "source_indices": [0, 1]},
            {
                "display_text": "有一批从来不敢出镜的老板",
                "source_indices": [2, len(short_head_tokens) - 1],
            },
        ],
    )
    assert any(
        issue["category"] == "short_fragment"
        for issue in short_head_risks["actionable_issues"]
    )
    dangling_attribute_tokens = tokens_from_text(
        "让AI彻底的搞懂你的业务",
        0.0,
        2.0,
        prefix="dangling-attribute-risk",
    )
    dangling_attribute_end = next(
        index
        for index in range(len(dangling_attribute_tokens))
        if "".join(
            token["text"] for token in dangling_attribute_tokens[: index + 1]
        )
        == "让AI彻底的"
    )
    dangling_attribute_risks = detect_caption_sequence_risks(
        dangling_attribute_tokens,
        [
            {
                "display_text": "让AI彻底的",
                "source_indices": [0, dangling_attribute_end],
            },
            {
                "display_text": "搞懂你的业务",
                "source_indices": [
                    dangling_attribute_end + 1,
                    len(dangling_attribute_tokens) - 1,
                ],
            },
        ],
    )
    assert (
        dangling_attribute_risks["actionable_issues"][0]["category"]
        == "dangling_function"
    )
    modal_ba_tokens = tokens_from_text(
        "你只需要把你自己的产品信息",
        0.0,
        2.0,
        prefix="modal-ba-safe",
    )
    modal_ba_end = next(
        index
        for index in range(len(modal_ba_tokens))
        if "".join(token["text"] for token in modal_ba_tokens[: index + 1])
        == "你只需要"
    )
    modal_ba_risks = detect_caption_sequence_risks(
        modal_ba_tokens,
        [
            {"display_text": "你只需要", "source_indices": [0, modal_ba_end]},
            {
                "display_text": "把你自己的产品信息",
                "source_indices": [modal_ba_end + 1, len(modal_ba_tokens) - 1],
            },
        ],
    )
    assert not modal_ba_risks["actionable_issues"], modal_ba_risks
    short_middle_end = next(
        index
        for index in range(len(modal_ba_tokens))
        if "".join(token["text"] for token in modal_ba_tokens[: index + 1])
        == "你只需要把你"
    )
    short_middle_captions = [
        {"display_text": "你只需要", "source_indices": [0, modal_ba_end]},
        {
            "display_text": "把你",
            "source_indices": [modal_ba_end + 1, short_middle_end],
        },
        {
            "display_text": "自己的产品信息",
            "source_indices": [
                short_middle_end + 1,
                len(modal_ba_tokens) - 1,
            ],
        },
    ]
    short_middle_risks = detect_caption_sequence_risks(
        modal_ba_tokens,
        short_middle_captions,
    )
    assert any(
        issue["category"] == "short_fragment"
        for issue in short_middle_risks["actionable_issues"]
    )

    def choose_short_middle_candidate(*_args, **kwargs):
        request = kwargs["user_payload"]
        selected_candidate = next(
            candidate
            for candidate in request["source"]["candidates"]
            if [segment["text"] for segment in candidate["segments"]]
            == ["你只需要", "把你自己的产品信息"]
        )
        return {
            "version": CAPTION_SEQUENCE_REPAIR_VERSION,
            "repair_id": request["repair_id"],
            "choice_id": selected_candidate["choice_id"],
            "confidence": 0.99,
            "reason": "保留完整情态框架，把两字残片与右侧宾语合并",
        }, {
            "attempt_count": 1,
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }

    with patch(
        "caption_planner._call_json_with_retry",
        side_effect=choose_short_middle_candidate,
    ):
        short_middle_repair = repair_caption_sequence(
            modal_ba_tokens,
            short_middle_captions,
            short_middle_risks["actionable_issues"],
            base_url="https://example.test/v1",
            api_key="secret",
            model="flash",
            timeout=30.0,
        )
    short_middle_result = apply_caption_sequence_repairs(
        modal_ba_tokens,
        short_middle_captions,
        short_middle_repair,
        layout={"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
    )
    assert [row["display_text"] for row in short_middle_result] == [
        "你只需要",
        "把你自己的产品信息",
    ]
    choices = _build_caption_sequence_choices(
        risk_tokens,
        global_start_i=0,
        current_internal_ends={3},
        forbidden_end_indices={3},
        required_internal_ranges=[],
    )
    assert choices and all(
        3 not in {int(segment["end_i"]) for segment in choice["segments"][:-1]}
        for choice in choices
    )
    prosody_tokens = tokens_from_text(
        "这才是今年获客效率最高的打法",
        0.0,
        2.8,
        prefix="prosody-choice",
    )
    prosody_tokens[4]["prosody_after"] = {
        "prosody_score": 0.643,
        "prosody_strength": "medium",
    }
    prosody_choices = _build_caption_sequence_choices(
        prosody_tokens,
        global_start_i=0,
        current_internal_ends=set(),
        forbidden_end_indices=set(),
        required_internal_ranges=[],
    )
    assert prosody_choices
    assert int(prosody_choices[0]["segments"][0]["end_i"]) == 4
    assert prosody_choices[0]["segments"][0]["prosody_strength"] == "medium"
    selected = _normalize_caption_sequence_choice({
        "version": CAPTION_SEQUENCE_REPAIR_VERSION,
        "choice_id": choices[0]["choice_id"],
        "confidence": 0.99,
        "reason": "功能词不再悬空",
    }, choices)
    assert selected["choice_id"] == choices[0]["choice_id"]
    try:
        _normalize_caption_sequence_choice({
            "version": CAPTION_SEQUENCE_REPAIR_VERSION,
            "choice_id": "KEEP_CURRENT",
            "confidence": 1.0,
            "reason": "保持原样",
        }, choices, must_change=True)
    except ValueError as exc:
        assert "不能是 KEEP_CURRENT" in str(exc)
    else:
        raise AssertionError("确定性风险的局部重选不得保持已拒绝边界")
    try:
        _normalize_caption_sequence_choice({
            "version": CAPTION_SEQUENCE_REPAIR_VERSION,
            "repair_id": "R9999-split",
            "choice_id": choices[0]["choice_id"],
            "confidence": 0.99,
            "reason": "返回了其他任务的答案",
        }, choices, must_change=True, expected_repair_id="R0001-split")
    except ValueError as exc:
        assert "repair_id 必须逐字等于" in str(exc)
    else:
        raise AssertionError("局部重选答案不得冒充另一个 repair_id")
    connector_tokens = tokens_from_text(
        "不会那么高所以2015年", 0.0, 3.0, prefix="connector-repair"
    )
    connector_captions = [
        {"display_text": "不会那么高所以", "source_indices": [0, 6]},
        {
            "display_text": "2015年",
            "source_indices": [7, len(connector_tokens) - 1],
        },
    ]
    connector_risks = detect_caption_sequence_risks(
        connector_tokens, connector_captions
    )
    def choose_connector_candidate(*_args, **kwargs):
        source = kwargs["user_payload"]["source"]
        assert source["must_change"] is True
        assert source["context_before"] == []
        assert source["context_after"] == []
        selected_candidate = next(
            candidate
            for candidate in source["candidates"]
            if [segment["text"] for segment in candidate["segments"]]
            == ["不会那么高", "所以2015年"]
        )
        return {
            "version": CAPTION_SEQUENCE_REPAIR_VERSION,
            "repair_id": kwargs["user_payload"]["repair_id"],
            "choice_id": selected_candidate["choice_id"],
            "confidence": 0.99,
            "reason": "原边界把连接词所以悬空；新断法保留完整转折关系",
        }, {
            "attempt_count": 1,
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }

    with patch(
        "caption_planner._call_json_with_retry",
        side_effect=choose_connector_candidate,
    ) as local_repair_call:
        connector_repair = repair_caption_sequence(
            connector_tokens,
            connector_captions,
            connector_risks["actionable_issues"],
            base_url="https://example.test/v1",
            api_key="secret",
            model="flash",
            timeout=30.0,
        )
    local_repair_call.assert_called_once()
    assert connector_repair["repairs"][0]["decision_source"] == "ai_local_risk_reselection"
    repaired_connector_captions = apply_caption_sequence_repairs(
        connector_tokens,
        connector_captions,
        connector_repair,
        layout={"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
    )
    repaired_connector_texts = [row["display_text"] for row in repaired_connector_captions]
    assert repaired_connector_texts == [
        "不会那么高", "所以2015年",
    ], repaired_connector_texts
    first_overflow_text = "一二三四五六七八九十甲乙"
    second_overflow_text = "丙丁戊己庚辛壬癸子丑寅卯"
    multi_overflow_tokens = tokens_from_text(
        first_overflow_text + second_overflow_text,
        0.0,
        4.0,
        prefix="multi-overflow",
    )
    first_overflow_end = len(first_overflow_text) - 1
    multi_overflow_captions = [
        {
            "display_text": first_overflow_text,
            "source_indices": [0, first_overflow_end],
        },
        {
            "display_text": second_overflow_text,
            "source_indices": [
                first_overflow_end + 1,
                len(multi_overflow_tokens) - 1,
            ],
        },
    ]
    multi_overflow_risks = detect_caption_sequence_risks(
        multi_overflow_tokens,
        multi_overflow_captions,
    )
    overflow_task_ids = {
        issue["repair_id"]
        for issue in multi_overflow_risks["actionable_issues"]
        if issue["category"] == "hard_overflow"
    }
    assert overflow_task_ids == {"R0001-split", "R0002-split"}

    def choose_first_scoped_candidate(*_args, **kwargs):
        request = kwargs["user_payload"]
        candidate = request["source"]["candidates"][0]
        return {
            "version": CAPTION_SEQUENCE_REPAIR_VERSION,
            "repair_id": request["repair_id"],
            "choice_id": candidate["choice_id"],
            "confidence": 0.99,
            "reason": "当前任务的第一项候选满足全部硬约束",
        }, {
            "attempt_count": 1,
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }

    with patch(
        "caption_planner._call_json_with_retry",
        side_effect=choose_first_scoped_candidate,
    ) as multi_repair_call:
        multi_overflow_repair = repair_caption_sequence(
            multi_overflow_tokens,
            multi_overflow_captions,
            [
                issue
                for issue in multi_overflow_risks["actionable_issues"]
                if issue["category"] == "hard_overflow"
            ],
            base_url="https://example.test/v1",
            api_key="secret",
            model="flash",
            timeout=30.0,
        )
    assert multi_repair_call.call_count == 2
    assert {
        repair["repair_id"]
        for repair in multi_overflow_repair["repairs"]
    } == {"R0001-split", "R0002-split"}
    repaired_multi_captions = apply_caption_sequence_repairs(
        multi_overflow_tokens,
        multi_overflow_captions,
        multi_overflow_repair,
        layout={"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
    )
    assert not [
        issue
        for issue in detect_caption_sequence_risks(
            multi_overflow_tokens,
            repaired_multi_captions,
        )["actionable_issues"]
        if issue["category"] == "hard_overflow"
    ]
    assert "segments 按原文顺序拼接后" in CAPTION_WINDOW_PROMPT
    assert "source.plain_text" in CAPTION_WINDOW_PROMPT
    assert "主谓、动宾、定中或介词结构必要时可以跨" in CAPTION_WINDOW_PROMPT
    caption_windows = _build_caption_windows(readable_tokens := tokens_from_text(
        "今年有一批从来不敢出镜的老板", 0.0, 3.0, prefix="readable"
    ))
    owned_indices = [
        index
        for window in caption_windows
        for index in range(window["target_start_i"], window["target_end_i"] + 1)
    ]
    assert owned_indices == list(range(len(readable_tokens) - 1))
    assert len(owned_indices) == len(set(owned_indices))
    utterance_tokens = [
        {"id": "u0001-w0001", "text": "企", "start": 0.0, "end": 0.2},
        {"id": "u0001-w0002", "text": "微", "start": 0.2, "end": 0.4},
        {"id": "u0002-w0001", "text": "客", "start": 0.4, "end": 0.6},
        {"id": "u0002-w0002", "text": "户", "start": 0.6, "end": 0.8},
    ]
    utterance_readable = _build_caption_windows(utterance_tokens)[0]["public"]["readable_transcript"]
    assert "企微<UTTERANCE>客户" in utterance_readable.replace("<TARGET>", "").replace("</TARGET>", "")

    overflow_tokens = tokens_from_text("这是一个超过十一字的字幕微块", 0.0, 2.0, prefix="overflow")
    overflow_text = "这是一个超过十一字的字幕微块"
    overflow_rows = normalize_caption_window_response(
        {
            "version": "caption-boundary-ratings-v4",
            "segments": [
                {"text": overflow_text[:12], "grade": "acceptable"},
                {"text": overflow_text[12:], "grade": "acceptable"},
            ],
        },
        overflow_tokens,
        anchors={},
        allowed_range=(0, len(overflow_tokens) - 1),
        window_id="W001",
    )
    assert overflow_rows[0]["planning_overflow"] is True

    # The compiler chooses only among AI-rated semantic boundaries and must
    # prefer the minimal readable unit over the shorter but broken fragment.
    readable_result = _materialize_holistic_index_result(
        {
            "corrections": [],
            "deletions": [],
            "caption_ends": [len(readable_tokens) - 1],
            "allowed_breaks": [
                {"after_i": 2, "grade": "emergency", "score": 1},
                {"after_i": 4, "grade": "preferred", "score": 3},
            ],
        },
        readable_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=False,
    )
    assert [row["display_text"] for row in readable_result["captions"]] == [
        "今年有一批", "从来不敢出镜的老板",
    ]
    mandatory_tokens = tokens_from_text("先报名再咨询", 0.0, 1.0, prefix="mandatory")
    mandatory_result = _materialize_holistic_index_result(
        {
            "corrections": [],
            "deletions": [],
            "caption_ends": [len(mandatory_tokens) - 1],
            "allowed_breaks": [
                {"after_i": 2, "grade": "mandatory", "score": 4},
            ],
        },
        mandatory_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=False,
    )
    assert [row["display_text"] for row in mandatory_result["captions"]] == ["先报名", "再咨询"]

    long_pause_tokens = tokens_from_text("真正快起来你呢", 0.0, 1.0, prefix="long-pause")
    split_at = len("真正快起来") - 1
    for index, token in enumerate(long_pause_tokens):
        token["id"] = f"u{1 if index <= split_at else 2:04d}-w{index + 1:04d}"
    long_pause_tokens[split_at]["end"] = 1.0
    long_pause_tokens[split_at + 1]["start"] = 2.0
    long_pause_result = _materialize_holistic_index_result(
        {
            "corrections": [], "deletions": [],
            "caption_ends": [len(long_pause_tokens) - 1], "allowed_breaks": [],
        },
        long_pause_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=False,
    )
    assert [row["display_text"] for row in long_pause_result["captions"]] == ["真正快起来", "你呢"]
    repeated_ascii_breaks, _ = _lexical_protected_breaks(["告", "诉", "AI", "AI", "能"])
    assert 2 not in repeated_ascii_breaks, "独立的 AI / AI token 必须允许字幕断开"
    business_phrase_breaks, _ = _lexical_protected_breaks(["AI", "获", "客", "落", "地", "跑", "通"])
    assert 2 in business_phrase_breaks, "AI获客落地 不得在获客/落地之间断开"
    ai_system_breaks, _ = _lexical_protected_breaks(["AI", "获", "客", "系", "统"])
    assert {0, 1, 2, 3}.issubset(ai_system_breaks), "AI获客系统 不得从中间断开"
    awareness_breaks, _ = _lexical_protected_breaks(list("我突然意识到问题"))
    assert 4 in awareness_breaks, "意识到 不得在 意识/到 之间断开"
    negation_tokens = tokens_from_text(
        "有时候承认自己不懂比瞎折腾更重要", 0.0, 2.0, prefix="negation-tail"
    )
    negation_end = len("有时候承认自己不") - 1
    negation_result = _materialize_holistic_index_result(
        {
            "corrections": [], "deletions": [],
            "caption_ends": [negation_end, len(negation_tokens) - 1],
            "allowed_breaks": [
                {"after_i": negation_end, "grade": "preferred", "score": 3},
            ],
        },
        negation_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=True,
    )
    assert negation_end not in {
        row["source_indices"][1] for row in negation_result["captions"][:-1]
    }
    assert all(
        not row["display_text"].endswith("比") for row in negation_result["captions"][:-1]
    )
    parallel_text = "我见过太多人倒在了自我努力跟自我摸索的道路上"
    parallel_tokens = tokens_from_text(
        parallel_text, 0.0, 3.0, prefix="self-parallel"
    )
    self_end = len("我见过太多人倒在了自我") - 1
    parallel_result = _materialize_holistic_index_result(
        {
            "corrections": [], "deletions": [],
            "caption_ends": [len(parallel_tokens) - 1],
            "allowed_breaks": [
                {"after_i": self_end, "grade": "preferred", "score": 3},
            ],
        },
        parallel_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=True,
    )
    assert self_end not in {
        row["source_indices"][1] for row in parallel_result["captions"][:-1]
    }

    ground_result_text = "让我瞬间瘫软在地您的信用卡已经用完额度"
    ground_result_tokens = tokens_from_text(
        ground_result_text, 0.0, 3.0, prefix="ground-result-boundary"
    )
    ground_result_end = len("让我瞬间瘫软在地") - 1
    ground_result = _materialize_holistic_index_result(
        {
            "corrections": [], "deletions": [],
            "caption_ends": [len(ground_result_tokens) - 1],
            "allowed_breaks": [{
                "after_i": ground_result_end, "grade": "mandatory", "score": 4,
            }],
        },
        ground_result_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=True,
    )
    assert [row["display_text"] for row in ground_result["captions"]] == [
        "让我瞬间瘫软在地", "您的信用卡已经用完额度",
    ]

    pronoun_age_text = "最终实现了你7岁时的梦想"
    pronoun_age_tokens = tokens_from_text(
        pronoun_age_text, 0.0, 2.0, prefix="pronoun-age-modifier"
    )
    pronoun_age_bad_end = len("最终实现了你") - 1
    pronoun_age_result = _materialize_holistic_index_result(
        {
            "corrections": [], "deletions": [],
            "caption_ends": [pronoun_age_bad_end, len(pronoun_age_tokens) - 1],
            "allowed_breaks": [
                {"after_i": pronoun_age_bad_end, "grade": "preferred", "score": 3},
            ],
        },
        pronoun_age_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=True,
    )
    assert pronoun_age_bad_end not in {
        row["source_indices"][1] for row in pronoun_age_result["captions"][:-1]
    }, [row["display_text"] for row in pronoun_age_result["captions"]]

    domain_direction_text = "船舶与海洋工程方向但学的是西装板块"
    domain_direction_tokens = tokens_from_text(
        domain_direction_text, 0.0, 3.0, prefix="domain-direction"
    )
    domain_direction_bad_end = len("船舶与海洋工程") - 1
    domain_direction_good_end = len("船舶与海洋工程方向") - 1
    domain_direction_result = _materialize_holistic_index_result(
        {
            "corrections": [], "deletions": [],
            "caption_ends": [domain_direction_bad_end, len(domain_direction_tokens) - 1],
            "allowed_breaks": [
                {"after_i": domain_direction_bad_end, "grade": "preferred", "score": 3},
                {"after_i": domain_direction_good_end, "grade": "preferred", "score": 3},
            ],
        },
        domain_direction_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=True,
    )
    assert domain_direction_bad_end not in {
        row["source_indices"][1] for row in domain_direction_result["captions"][:-1]
    }, [row["display_text"] for row in domain_direction_result["captions"]]

    short_tail_text = "我坐在堆积如山的面膜仓库"
    short_tail_tokens = tokens_from_text(
        short_tail_text, 0.0, 2.0, prefix="short-caption-tail"
    )
    short_tail_result = _materialize_holistic_index_result(
        {
            "corrections": [], "deletions": [],
            "caption_ends": [len(short_tail_tokens) - 1],
            "allowed_breaks": [
                {"after_i": len("我坐在") - 1, "grade": "acceptable", "score": 2},
                {"after_i": len("我坐在堆积如山的面膜") - 1, "grade": "acceptable", "score": 2},
            ],
        },
        short_tail_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=True,
    )
    short_tail_captions = [row["display_text"] for row in short_tail_result["captions"]]
    assert short_tail_captions == [
        "我坐在", "堆积如山的面膜仓库",
    ], short_tail_captions

    repeated_predicate_text = "画了4年的图画的都是船舱零部件"
    repeated_predicate_tokens = tokens_from_text(
        repeated_predicate_text, 0.0, 3.0, prefix="repeated-predicate-clause"
    )
    repeated_predicate_good_end = len("画了4年的图") - 1
    repeated_predicate_bad_end = len("画了4年的图画的都是") - 1
    repeated_predicate_result = _materialize_holistic_index_result(
        {
            "corrections": [], "deletions": [],
            "caption_ends": [len(repeated_predicate_tokens) - 1],
            "allowed_breaks": [
                {"after_i": repeated_predicate_bad_end, "grade": "preferred", "score": 3},
            ],
        },
        repeated_predicate_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=True,
    )
    assert repeated_predicate_good_end in {
        row["source_indices"][1] for row in repeated_predicate_result["captions"][:-1]
    }, [row["display_text"] for row in repeated_predicate_result["captions"]]
    unsafe_outer_text = "我突然想到也突然意识到如果我十年二十年"
    unsafe_outer_tokens = tokens_from_text(
        unsafe_outer_text, 0.0, 3.0, prefix="unsafe-outer-boundary"
    )
    unsafe_outer_end = len("我突然想到也突然意识") - 1
    repaired_outer = _materialize_holistic_index_result(
        {
            "corrections": [], "deletions": [],
            "caption_ends": [unsafe_outer_end, len(unsafe_outer_tokens) - 1],
            "allowed_breaks": [
                {"after_i": unsafe_outer_end, "grade": "preferred", "score": 3},
            ],
        },
        unsafe_outer_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=True,
    )
    assert unsafe_outer_end not in {
        row["source_indices"][1] for row in repaired_outer["captions"][:-1]
    }
    assert "".join(row["display_text"] for row in repaired_outer["captions"]) == unsafe_outer_text
    numeric_unit_text = "而有人三个月就开始逐步盈利了"
    numeric_unit_tokens = tokens_from_text(
        numeric_unit_text, 0.0, 2.0, prefix="numeric-unit-boundary"
    )
    numeric_unit_bad_end = len("而有人三个") - 1
    numeric_unit_result = _materialize_holistic_index_result(
        {
            "corrections": [], "deletions": [],
            "caption_ends": [numeric_unit_bad_end, len(numeric_unit_tokens) - 1],
            "allowed_breaks": [
                {"after_i": numeric_unit_bad_end, "grade": "preferred", "score": 3},
            ],
        },
        numeric_unit_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=True,
    )
    assert numeric_unit_bad_end not in {
        row["source_indices"][1] for row in numeric_unit_result["captions"][:-1]
    }
    assert "".join(row["display_text"] for row in numeric_unit_result["captions"]) == numeric_unit_text
    action_text = "怎么跑通点左下角"
    action_breaks, _ = _lexical_protected_breaks(list(action_text))
    assert len("怎么跑通") - 1 not in action_breaks, (action_breaks, "未知词组不得覆盖真实动作切换")

    question_tokens = tokens_from_text(
        "你是谁你的客户是谁你解决了什么问题", 0.0, 3.0, prefix="parallel-question"
    )
    question_result = _materialize_holistic_index_result(
        {
            "corrections": [],
            "deletions": [],
            "caption_ends": [len(question_tokens) - 1],
            "allowed_breaks": [
                {"after_i": len("你是谁") - 1, "grade": "acceptable", "score": 2},
                {"after_i": len("你是谁你的客户是谁") - 1, "grade": "preferred", "score": 3},
            ],
        },
        question_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=False,
    )
    assert [row["display_text"] for row in question_result["captions"]] == [
        "你是谁", "你的客户是谁", "你解决了什么问题",
    ]
    transition_tokens = tokens_from_text("定位歪了后面全都是无用功", 0.0, 2.0, prefix="topic-transition")
    transition_result = _materialize_holistic_index_result(
        {
            "corrections": [],
            "deletions": [],
            "caption_ends": [len(transition_tokens) - 1],
            "allowed_breaks": [
                {"after_i": len("定位歪了") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("定位歪了后面") - 1, "grade": "preferred", "score": 3},
            ],
        },
        transition_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=False,
    )
    assert [row["display_text"] for row in transition_result["captions"]] == [
        "定位歪了", "后面全都是无用功",
    ]

    # A pause or two agreeing AI windows must not promote a syntactically
    # incomplete boundary into a mandatory caption break.
    for text, allowed_breaks, forbidden_suffix in (
        (
            "现在的视频号是三个平台里最好做的一个",
            [
                {"after_i": len("现在的视频号") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("现在的视频号是三个") - 1, "grade": "mandatory", "score": 4},
                {"after_i": len("现在的视频号是三个平台里") - 1, "grade": "preferred", "score": 3},
            ],
            "三个",
        ),
        (
            "你的视频号不是做不起来是没有用这套方法",
            [
                {"after_i": len("你的视频号不是做不起来") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("你的视频号不是做不起来是没有用") - 1, "grade": "mandatory", "score": 4},
            ],
            "用",
        ),
        (
            "第四步找到一条验证过的爆款视频",
            [
                {"after_i": len("第四步找到") - 1, "grade": "mandatory", "score": 4},
                {"after_i": len("第四步找到一条") - 1, "grade": "preferred", "score": 3},
            ],
            "找到",
        ),
        (
            "第三步用AI批量产出精准的获客视频",
            [
                {"after_i": 2, "grade": "preferred", "score": 3},
                {"after_i": 6, "grade": "mandatory", "score": 4},
                {"after_i": 8, "grade": "preferred", "score": 3},
            ],
            "批量",
        ),
        (
            "想知道怎么落地左下角找我",
            [
                {"after_i": len("想知道怎么落地") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("想知道怎么落地左下角找") - 1, "grade": "mandatory", "score": 4},
            ],
            "找",
        ),
    ):
        syntax_tokens = tokens_from_text(text, 0.0, 3.0, prefix="syntax-boundary")
        syntax_result = _materialize_holistic_index_result(
            {
                "corrections": [],
                "deletions": [],
                "caption_ends": [len(syntax_tokens) - 1],
                "allowed_breaks": allowed_breaks,
            },
            syntax_tokens,
            {"hard_width_px": 2000},
            style=None,
            width=None,
            height=None,
            allow_local_pixel_repair=False,
        )
        syntax_captions = [row["display_text"] for row in syntax_result["captions"]]
        assert "".join(syntax_captions) == text
        assert not any(row.endswith(forbidden_suffix) for row in syntax_captions[:-1]), syntax_captions
        assert all(len(row) <= 11 for row in syntax_captions)

    modal_ba_text = "你只需要把你自己的产品信息你的工厂你的服务"
    modal_ba_tokens = tokens_from_text(modal_ba_text, 0.0, 3.0, prefix="modal-ba")
    modal_ba_result = _materialize_holistic_index_result(
        {
            "corrections": [],
            "deletions": [],
            "caption_ends": [len(modal_ba_tokens) - 1],
            "allowed_breaks": [
                {"after_i": len("你只需要") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("你只需要把你自己的产品信息") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("你只需要把你自己的产品信息你的工厂") - 1, "grade": "preferred", "score": 3},
            ],
        },
        modal_ba_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=False,
    )
    modal_ba_captions = [row["display_text"] for row in modal_ba_result["captions"]]
    assert modal_ba_captions == ["你只需要", "把你自己的产品信息", "你的工厂", "你的服务"], modal_ba_captions

    adverb_text = "现在已经完全不需要老板亲自出镜了"
    adverb_tokens = tokens_from_text(adverb_text, 0.0, 3.0, prefix="adverb-predicate")
    adverb_result = _materialize_holistic_index_result(
        {
            "corrections": [],
            "deletions": [],
            "caption_ends": [len(adverb_tokens) - 1],
            "allowed_breaks": [
                {"after_i": len("现在已经完全") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("现在已经完全不需要老板") - 1, "grade": "acceptable", "score": 2},
            ],
        },
        adverb_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=False,
    )
    adverb_captions = [row["display_text"] for row in adverb_result["captions"]]
    assert adverb_captions == ["现在已经完全不需要老板", "亲自出镜了"], adverb_captions

    action_tokens = tokens_from_text(action_text, 0.0, 2.0, prefix="action-transition")
    action_result = _materialize_holistic_index_result(
        {
            "corrections": [],
            "deletions": [],
            "caption_ends": [len(action_tokens) - 1],
            "allowed_breaks": [
                {"after_i": len("怎么跑通") - 1, "grade": "preferred", "score": 3},
            ],
        },
        action_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=False,
    )
    assert [row["display_text"] for row in action_result["captions"]] == ["怎么跑通", "点左下角"]

    negative_action_text = "不用进主页点一下3秒钟直接跟你对话"
    negative_action_tokens = tokens_from_text(
        negative_action_text, 0.0, 3.0, prefix="negative-action-transition"
    )
    negative_action_result = _materialize_holistic_index_result(
        {
            "corrections": [],
            "deletions": [],
            "caption_ends": [len(negative_action_tokens) - 1],
            "allowed_breaks": [
                {"after_i": len("不用进主页") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("不用进主页点一下3秒钟") - 1, "grade": "preferred", "score": 3},
            ],
        },
        negative_action_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=False,
    )
    assert [row["display_text"] for row in negative_action_result["captions"]] == [
        "不用进主页", "点一下3秒钟", "直接跟你对话",
    ]

    action_result_text = "发布的时候点左下角挂载企微客户刷到感兴趣点一下3秒加好友完全没有流失"
    action_result_tokens = tokens_from_text(
        action_result_text, 0.0, 5.0, prefix="action-result-sequence"
    )
    action_result_plan = _materialize_holistic_index_result(
        {
            "corrections": [],
            "deletions": [],
            "caption_ends": [len(action_result_tokens) - 1],
            "allowed_breaks": [
                {"after_i": len("发布的时候") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("发布的时候点左下角挂载企微") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("发布的时候点左下角挂载企微客户刷到感兴趣") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("发布的时候点左下角挂载企微客户刷到感兴趣点一下3秒加好友") - 1, "grade": "preferred", "score": 3},
            ],
        },
        action_result_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=False,
    )
    assert [row["display_text"] for row in action_result_plan["captions"]] == [
        "发布的时候", "点左下角挂载企微", "客户刷到感兴趣", "点一下3秒加好友", "完全没有流失",
    ]

    superlative_text = "这才是今年获客效率最高的打法"
    superlative_tokens = tokens_from_text(superlative_text, 0.0, 2.0, prefix="superlative")
    superlative_result = _materialize_holistic_index_result(
        {
            "corrections": [],
            "deletions": [],
            "caption_ends": [len(superlative_tokens) - 1],
            "allowed_breaks": [
                {"after_i": len("这才是今年") - 1, "grade": "acceptable", "score": 2},
                {"after_i": len("这才是今年获客效率") - 1, "grade": "preferred", "score": 3},
            ],
        },
        superlative_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=False,
    )
    assert [row["display_text"] for row in superlative_result["captions"]] == [
        "这才是今年", "获客效率最高的打法",
    ]

    explicit_topic_text = "加上其他的负债过百万很多人说"
    explicit_topic_tokens = tokens_from_text(explicit_topic_text, 0.0, 2.0, prefix="explicit-topic")
    explicit_topic_result = _materialize_holistic_index_result(
        {
            "corrections": [],
            "deletions": [],
            "caption_ends": [len(explicit_topic_tokens) - 1],
            "allowed_breaks": [
                {"after_i": len("加上其他的负债") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("加上其他的负债过百万") - 1, "grade": "preferred", "score": 3},
            ],
        },
        explicit_topic_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=False,
    )
    assert [row["display_text"] for row in explicit_topic_result["captions"]] == [
        "加上其他的负债过百万", "很多人说",
    ]

    nominalized_text = "可能才真的是我想要的在深圳待过"
    nominalized_tokens = tokens_from_text(nominalized_text, 0.0, 2.0, prefix="nominalized")
    nominalized_result = _materialize_holistic_index_result(
        {
            "corrections": [],
            "deletions": [],
            "caption_ends": [len(nominalized_tokens) - 1],
            "allowed_breaks": [
                {"after_i": len("可能才真的是我") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("可能才真的是我想要的") - 1, "grade": "preferred", "score": 3},
            ],
        },
        nominalized_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=False,
    )
    assert [row["display_text"] for row in nominalized_result["captions"]] == [
        "可能才真的是我想要的", "在深圳待过",
    ]

    from_to_text = "现在四年过去了从一家店到现在的23家店"
    from_to_tokens = tokens_from_text(from_to_text, 0.0, 3.0, prefix="from-to")
    from_to_result = _materialize_holistic_index_result(
        {
            "corrections": [],
            "deletions": [],
            "caption_ends": [len(from_to_tokens) - 1],
            "allowed_breaks": [
                {"after_i": len("现在四年过去了") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("现在四年过去了从一家店") - 1, "grade": "preferred", "score": 3},
            ],
        },
        from_to_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=False,
    )
    assert [row["display_text"] for row in from_to_result["captions"]] == [
        "现在四年过去了", "从一家店", "到现在的23家店",
    ]

    coordinated_text = "系统能直接用你的声音你的形象自动生成一批你的专属视频"
    coordinated_tokens = tokens_from_text(coordinated_text, 0.0, 3.0, prefix="coordinated-objects")
    coordinated_result = _materialize_holistic_index_result(
        {
            "corrections": [],
            "deletions": [],
            "caption_ends": [len(coordinated_tokens) - 1],
            "allowed_breaks": [
                {"after_i": len("系统能直接用你的声音") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("系统能直接用你的声音你的形象") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("系统能直接用你的声音你的形象自动生成一批") - 1, "grade": "preferred", "score": 3},
            ],
        },
        coordinated_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=False,
    )
    coordinated_captions = [row["display_text"] for row in coordinated_result["captions"]]
    assert coordinated_captions == [
        "系统能直接用你的声音", "你的形象", "自动生成一批", "你的专属视频",
    ], coordinated_captions

    # General grammar classes observed in long-form audits: never strand a
    # demonstrative before its classifier, an adverb before its predicate, or
    # a pronoun before a following relationship noun.
    for text, breaks, expected in (
        (
            "毅然决然地踏上了这片土地",
            [
                {"after_i": len("毅然决然地踏上了") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("毅然决然地踏上了这") - 1, "grade": "mandatory", "score": 4},
            ],
            ["毅然决然地踏上了", "这片土地"],
        ),
        (
            "每一步都是稳扎稳打的走过来的",
            [
                {"after_i": len("每一步都") - 1, "grade": "mandatory", "score": 4},
                {"after_i": len("每一步都是") - 1, "grade": "preferred", "score": 3},
            ],
            ["每一步都是", "稳扎稳打的走过来的"],
        ),
        (
            "是稳扎稳打的走过来的我朋友问我",
            [
                {"after_i": len("是稳扎稳打的走过来的") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("是稳扎稳打的走过来的我") - 1, "grade": "mandatory", "score": 4},
            ],
            ["是稳扎稳打的走过来的", "我朋友问我"],
        ),
        (
            "你呢有没有愿意为梦想慢下来呢",
            [
                {"after_i": len("你呢") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("你呢有没有愿意") - 1, "grade": "mandatory", "score": 4},
                {"after_i": len("你呢有没有愿意为梦想") - 1, "grade": "preferred", "score": 3},
            ],
            ["你呢有没有愿意为梦想", "慢下来呢"],
        ),
        (
            "而我也是之前的工作稳定自由",
            [
                {"after_i": len("而我也是") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("而我也是之前的工作") - 1, "grade": "preferred", "score": 3},
            ],
            ["而我也是", "之前的工作稳定自由"],
        ),
        (
            "很多人因为疫情改变了他们的一生",
            [
                {"after_i": len("很多人因为疫情") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("很多人因为疫情改变了") - 1, "grade": "mandatory", "score": 4},
            ],
            ["很多人因为疫情", "改变了他们的一生"],
        ),
        (
            "但是我并没有选择北上广深",
            [
                {"after_i": len("但是") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("但是我") - 1, "grade": "mandatory", "score": 4},
                {"after_i": len("但是我并没有选择") - 1, "grade": "preferred", "score": 3},
            ],
            ["但是我并没有选择", "北上广深"],
        ),
        (
            "从2019年到2021年",
            [
                {"after_i": 3, "grade": "preferred", "score": 3},
                {"after_i": 2, "grade": "acceptable", "score": 2},
            ],
            ["从2019年", "到2021年"],
        ),
        (
            "而是选择2016年就来过的城市南宁",
            [
                {"after_i": 3, "grade": "acceptable", "score": 2},
                {"after_i": 5, "grade": "preferred", "score": 3},
                {"after_i": 11, "grade": "preferred", "score": 3},
            ],
            ["而是选择", "2016年就来过的城市", "南宁"],
        ),
        (
            "感觉如果8点钟还没有起来就会有罪恶感",
            [
                {"after_i": len("感觉如果8点钟") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("感觉如果8点钟还") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("感觉如果8点钟还没有") - 1, "grade": "mandatory", "score": 4},
                {"after_i": len("感觉如果8点钟还没有起来") - 1, "grade": "preferred", "score": 3},
            ],
            ["感觉如果8点钟", "还没有起来", "就会有罪恶感"],
        ),
        (
            "从一家店到现在的23家店",
            [
                {"after_i": 2, "grade": "preferred", "score": 3},
                {"after_i": 3, "grade": "acceptable", "score": 2},
            ],
            ["从一家店", "到现在的23家店"],
        ),
        (
            "因为南宁教会了我慢不是懒而是稳",
            [
                {"after_i": 3, "grade": "preferred", "score": 3},
                {"after_i": 7, "grade": "acceptable", "score": 2},
                {"after_i": 8, "grade": "preferred", "score": 3},
            ],
            ["因为南宁教会了我", "慢不是懒而是稳"],
        ),
        (
            "有时候慢下来才能真正快起来",
            [
                {"after_i": 2, "grade": "preferred", "score": 3},
                {"after_i": 5, "grade": "acceptable", "score": 2},
                {"after_i": 7, "grade": "preferred", "score": 3},
                {"after_i": 9, "grade": "preferred", "score": 3},
            ],
            ["有时候慢下来", "才能真正快起来"],
        ),
        (
            "100块钱可以买好多好多的水果",
            [
                {"after_i": 2, "grade": "acceptable", "score": 2},
                {"after_i": 5, "grade": "preferred", "score": 3},
            ],
            ["100块钱", "可以买好多好多的水果"],
        ),
        (
            "我朋友问我你当年后悔不如果你再次去到深圳可能你早都已经翻本了",
            [
                {"after_i": len("我朋友问我你当年") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("我朋友问我你当年后悔不如果你再次去到深圳可能你") - 1, "grade": "preferred", "score": 3},
            ],
            ["我朋友问我", "你当年后悔不", "如果你再次去到深圳", "可能你早都已经翻本了"],
        ),
        (
            "从来不敢出镜的老板生意反而做起来了不是他们突然变勇敢了",
            [
                {"after_i": len("从来不敢出镜的老板生意") - 1, "grade": "preferred", "score": 3},
                {"after_i": len("从来不敢出镜的老板生意反而做起来了不是他们") - 1, "grade": "preferred", "score": 3},
            ],
            ["从来不敢出镜的老板", "生意反而做起来了", "不是他们突然变勇敢了"],
        ),
    ):
        grammar_tokens = tokens_from_text(text, 0.0, 3.0, prefix="grammar-class")
        grammar_result = _materialize_holistic_index_result(
            {
                "corrections": [], "deletions": [],
                "caption_ends": [len(grammar_tokens) - 1], "allowed_breaks": breaks,
            },
            grammar_tokens,
            {"hard_width_px": 2000},
            style=None,
            width=None,
            height=None,
            allow_local_pixel_repair=False,
        )
        grammar_captions = [row["display_text"] for row in grammar_result["captions"]]
        assert grammar_captions == expected, (text, grammar_captions)

    unsafe_mandatory_tokens = tokens_from_text(
        "这是一个完整的表达继续说明", 0.0, 2.0, prefix="unsafe-mandatory"
    )
    unsafe_mandatory_result = _materialize_holistic_index_result(
        {
            "corrections": [],
            "deletions": [],
            "caption_ends": [len(unsafe_mandatory_tokens) - 1],
            "allowed_breaks": [
                {"after_i": 6, "grade": "mandatory", "score": 4},
                {"after_i": 8, "grade": "preferred", "score": 3},
            ],
        },
        unsafe_mandatory_tokens,
        {"hard_width_px": 2000},
        style=None,
        width=None,
        height=None,
        allow_local_pixel_repair=False,
    )
    assert [row["display_text"] for row in unsafe_mandatory_result["captions"]] == [
        "这是一个完整的表达", "继续说明",
    ]
    merged_repair = merge_caption_plans(readable_tokens, [
        {"allowed_breaks": [{"after_i": 4, "grade": "preferred", "score": 3}]},
        {"allowed_breaks": [{"after_i": 2, "grade": "emergency", "score": 1}]},
    ])
    assert merged_repair["status"] == "ok"
    assert [row["after_i"] for row in merged_repair["allowed_breaks"]] == [2, 4]
    consensus_boundary = merge_caption_plans(readable_tokens, [
        {
            "allowed_breaks": [{
                "after_i": 4, "grade": "mandatory", "score": 4,
                "support_count": 1, "mandatory_votes": 1,
            }],
        },
        {
            "allowed_breaks": [{
                "after_i": 4, "grade": "preferred", "score": 3,
                "support_count": 1, "mandatory_votes": 0,
            }],
        },
    ])
    assert consensus_boundary["allowed_breaks"][0]["grade"] == "mandatory"

    numeric_tokens = tokens_from_text("别人用9万8买系统买经验", 0.0, 2.0, prefix="number")
    try:
        _materialize_holistic_index_result(
            {
                "corrections": [],
                "deletions": [],
                "caption_ends": [len(numeric_tokens) - 1],
                "allowed_breaks": [{"after_i": 4, "grade": "preferred", "score": 3}],
            },
            numeric_tokens,
            {"hard_width_px": 2000},
            style=None,
            width=None,
            height=None,
            allow_local_pixel_repair=False,
        )
    except ValueError as exc:
        assert "本地编译器不会新增" in str(exc)
    else:
        raise AssertionError("9万8 不得在中文数字和 ASCII 数字之间断开")

    cross_anchor_tokens = tokens_from_text("甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥天地玄黄宇宙洪荒", 0.0, 6.0, prefix="cross-anchor")
    cross_window = build_semantic_windows(cross_anchor_tokens, [])[0]
    cross_text = "".join(token["text"] for token in cross_anchor_tokens[22:28])
    cross_response = normalize_candidate_response({
        "version": "semantic-edit-candidates-v2",
        "corrections": [],
        "deletions": [{
            "anchor": "W001-A001",
            "source_text": cross_text,
            "occurrence": 1,
            "type": "false_start",
            "confidence": 0.96,
            "reason": "跨锚点失败表达",
            "preferred_take": "保留后文",
        }],
    }, cross_anchor_tokens, anchors=cross_window["anchor_map"], allowed_range=(0, len(cross_anchor_tokens) - 1), window_id="W001")
    assert cross_response["deletions"][0]["source_indices"] == [22, 27]

    recovered_anchor_response = normalize_candidate_response({
        "version": "semantic-edit-candidates-v2",
        "corrections": [],
        "deletions": [{
            "anchor": "W001-A002",
            "source_text": "甲乙丙丁",
            "occurrence": 1,
            "type": "false_start",
            "confidence": 0.96,
            "reason": "模型选择了短语之后的锚点",
            "preferred_take": "保留后文",
        }],
    }, cross_anchor_tokens, anchors=cross_window["anchor_map"], allowed_range=(0, len(cross_anchor_tokens) - 1), window_id="W001")
    assert recovered_anchor_response["deletions"][0]["source_indices"] == [0, 3]

    partial_candidate_response = normalize_candidate_response({
        "version": "semantic-edit-candidates-v2",
        "corrections": [],
        "deletions": [
            {
                "anchor": "W001-A999",
                "source_text": "不存在",
                "occurrence": 1,
                "type": "false_start",
                "confidence": 0.96,
                "reason": "无效候选不得连坐",
                "preferred_take": "",
            },
            {
                "anchor": "W001-A001",
                "source_text": "甲乙",
                "occurrence": 1,
                "type": "false_start",
                "confidence": 0.96,
                "reason": "有效候选应保留",
                "preferred_take": "保留后文",
            },
        ],
    }, cross_anchor_tokens, anchors=cross_window["anchor_map"], allowed_range=(0, len(cross_anchor_tokens) - 1), window_id="W001", skip_invalid_operations=True)
    assert len(partial_candidate_response["deletions"]) == 1
    assert partial_candidate_response["deletions"][0]["source_text"] == "甲乙"

    long_tokens = [
        {
            "id": f"long-{index:04d}",
            "text": f"词{index}",
            "start": float(index),
            "end": float(index) + 0.5,
            "asr_confidence": None,
        }
        for index in range(600)
    ]
    long_windows = build_semantic_windows(long_tokens, [])
    assert len(long_windows) == 1
    assert all(window["end_i"] > window["start_i"] for window in long_windows)
    empty_candidates = ({"version": "semantic-edit-candidates-v2", "corrections": [], "deletions": []}, {
        "model": "pro", "usage": {}, "latency_ms": 1,
    })
    with patch("semantic_edit._call_json", return_value=empty_candidates) as long_call:
        long_result = analyze_semantic_edits(
            long_tokens,
            base_url="https://example.test/v1",
            api_key="secret",
            fast_model="flash",
            reasoning_model="pro",
        )
    assert long_result["status"] == "ok", long_result
    assert long_result["source"]["window_count"] == 1
    assert long_result["api_calls"] == 2
    assert long_call.call_count == 2

    def one_bad_window(*_args, **kwargs):
        window_id = kwargs["user_payload"]["source"]["window_id"]
        if window_id == "W001":
            return ({"version": "bad", "corrections": "not-an-array", "deletions": []}, {
                "model": "pro", "usage": {}, "latency_ms": 1,
            })
        return empty_candidates

    with patch("semantic_edit._call_json", side_effect=one_bad_window):
        isolated_result = analyze_semantic_edits(
            long_tokens,
            base_url="https://example.test/v1",
            api_key="secret",
            fast_model="flash",
            reasoning_model="pro",
        )
    assert isolated_result["status"] == "ok", isolated_result
    assert isolated_result["semantic_quality_status"] == "safe_output"
    assert isolated_result["window_failures"][0]["window_id"] == "W001"
    assert isolated_result["api_calls"] == 4

    caption_windows = _build_caption_windows(long_tokens)
    caption_window_by_id = {window["window_id"]: window for window in caption_windows}

    def complete_caption_window(*_args, **kwargs):
        source = kwargs["user_payload"]["source"]
        window = caption_window_by_id[source["window_id"]]
        token_start = int(window["target_start_i"])
        token_stop = min(len(long_tokens), int(window["target_end_i"]) + 2)
        segments = [
            {
                "text": "".join(
                    token["text"]
                    for token in long_tokens[index : min(index + 2, token_stop)]
                ),
                "grade": "acceptable",
            }
            for index in range(token_start, token_stop, 2)
        ]
        return ({"version": CAPTION_WINDOW_VERSION, "segments": segments}, {
            "model": "pro", "usage": {}, "latency_ms": 1,
        })

    with patch("semantic_edit._call_json", side_effect=complete_caption_window) as caption_calls:
        long_caption_plan = plan_caption_windows(
            long_tokens,
            layout={"recommended_max_units": 10, "absolute_max_units": 12, "hard_width_px": 874},
            base_url="https://example.test/v1",
            api_key="secret",
            model="flash",
            timeout=10,
        )
    assert long_caption_plan["status"] == "ok", long_caption_plan
    assert long_caption_plan["window_count"] == len(caption_windows)
    assert long_caption_plan["caption_ends"] == [len(long_tokens) - 1]
    assert caption_calls.call_count == len(caption_windows)

    payment_error = urllib.error.HTTPError(
        "https://example.test/v1/chat/completions", 402, "Payment Required", {}, None
    )
    with patch("semantic_edit._call_json", side_effect=payment_error) as payment_calls:
        payment_plan = plan_caption_windows(
            readable_tokens,
            layout={"recommended_max_units": 10, "absolute_max_units": 12, "hard_width_px": 874},
            base_url="https://example.test/v1",
            api_key="secret",
            model="flash",
            timeout=10,
        )
    assert payment_plan["status"] == "failed"
    assert payment_plan["failure_kind"] == "external_dependency"
    assert "额度不足" in payment_plan["reason"]
    assert payment_calls.call_count == 1

    def one_bad_caption_window(*_args, **kwargs):
        window_id = kwargs["user_payload"]["source"]["window_id"]
        if window_id == "W004":
            return ({"version": CAPTION_WINDOW_VERSION, "segments": "bad"}, {
                "model": "flash", "usage": {}, "latency_ms": 1,
            })
        return complete_caption_window(*_args, **kwargs)

    with patch("semantic_edit._call_json", side_effect=one_bad_caption_window):
        isolated_caption_plan = plan_caption_windows(
            long_tokens,
            layout={"recommended_max_units": 10, "absolute_max_units": 12, "hard_width_px": 874},
            base_url="https://example.test/v1",
            api_key="secret",
            model="flash",
            timeout=10,
        )
    assert isolated_caption_plan["status"] == "failed"
    assert "合法路径" in isolated_caption_plan["reason"]
    assert isolated_caption_plan["window_failures"][0]["window_id"] == "W004"
    assert isolated_caption_plan["api_calls"] >= len(caption_windows) + 1

    assert _same_pronunciation("货客", "获客")
    assert not _same_pronunciation("传播", "传销")

    correction_tokens = tokens_from_text("货客", 0.0, 0.5, prefix="correction")
    correction_candidate = normalize_candidate_response({
        "version": "semantic-edit-candidates-v1",
        "corrections": [{
            "start_token_id": correction_tokens[0]["id"],
            "end_token_id": correction_tokens[1]["id"],
            "source_text": "货客",
            "replacement": "获客",
            "confidence": 0.99,
            "reason": "同音业务词纠错",
        }],
        "deletions": [],
    }, correction_tokens)["corrections"][0]
    correction_compiled = compile_semantic_decisions(
        correction_tokens,
        candidates=[],
        corrections=[correction_candidate],
        reviews={correction_candidate["candidate_id"]: {
            "candidate_id": correction_candidate["candidate_id"],
            "verdict": "approve",
            "confidence": 0.99,
        }},
        pro_reviews={},
        business_terms=[],
    )
    assert correction_compiled["corrections"][0]["replacement_token_texts"] == ["获", "客"]
    assert correction_compiled["validation"]["valid"]

    repeated_ai_tokens = [
        {"id": f"repeat-ai-{index}", "text": text, "start": index * 0.2, "end": (index + 1) * 0.2}
        for index, text in enumerate(["告", "诉", "AI", "AI"])
    ]
    repeated_ai_correction = normalize_candidate_response({
        "version": "semantic-edit-candidates-v2",
        "corrections": [{
            "start_token_id": repeated_ai_tokens[0]["id"],
            "end_token_id": repeated_ai_tokens[-1]["id"],
            "source_text": "告诉AIAI",
            "replacement": "告诉AI",
            "confidence": 0.99,
            "reason": "重复 AI",
        }],
        "deletions": [],
    }, repeated_ai_tokens)["corrections"][0]
    repeated_ai_deletion = correction_to_repeat_deletion(repeated_ai_correction, repeated_ai_tokens)
    assert repeated_ai_deletion is not None
    assert repeated_ai_deletion["source_text"] == "AI"
    assert repeated_ai_deletion["type"] == "exact_repeat"

    tokens = tokens_from_text("每天每天几十个精准客资进来", 0.0, 3.0, prefix="semantic")
    local = detect_local_candidates(tokens)
    assert len(local) == 1
    assert local[0]["source_text"] == "每天"
    assert local[0]["source_indices"] == [0, 1]
    assert local[0]["confidence"] == 0.5
    assert local[0]["type"] == "exact_repeat"
    local_review_with_quote = compile_semantic_decisions(
        tokens,
        candidates=[{**local[0], "candidate_id": "d0001"}],
        corrections=[],
        reviews={"d0001": {
            "candidate_id": "d0001", "verdict": "approve", "confidence": 0.95,
            "preferred_take": "保留“每天”后一遍", "proof": lossless_proof(),
        }},
        pro_reviews={},
        business_terms=[],
    )
    assert local_review_with_quote["verified_deletions"][0]["source_text"] == "每天"

    prefix_repeat_tokens = tokens_from_text("3秒加好3秒加好友", 0.0, 2.0, prefix="prefix-repeat")
    prefix_local = detect_local_candidates(prefix_repeat_tokens)
    assert prefix_local[0]["source_text"] == "3秒加好"
    retained_span = prefix_local[0]["comparison_span"]
    wrong_ai_side = {
        **prefix_local[0],
        "source": "deepseek_candidate",
        "start_i": retained_span["start_i"],
        "end_i": retained_span["end_i"],
        "start_token_id": retained_span["start_token_id"],
        "end_token_id": retained_span["end_token_id"],
        "source_text": retained_span["source_text"],
        "confidence": 0.99,
    }
    merged_prefix_repeat = merge_candidates(prefix_local, [wrong_ai_side])
    assert len(merged_prefix_repeat) == 1
    assert merged_prefix_repeat[0]["source_indices"] == prefix_local[0]["source_indices"]
    prefix_local[0]["candidate_id"] = "d0001"
    compiled_numeric_repeat = compile_semantic_decisions(
        prefix_repeat_tokens,
        candidates=prefix_local,
        corrections=[],
        reviews={"d0001": {
            "candidate_id": "d0001", "verdict": "approve", "confidence": 0.95,
            "preferred_take": "保留后一遍3秒加好并接好友", "proof": lossless_proof(),
        }},
        pro_reviews={},
        business_terms=[],
    )
    assert compiled_numeric_repeat["verified_deletions"][0]["source_text"] == "3秒加好"

    grammar_pattern_tokens = tokens_from_text("不能急越急越乱", 0.0, 2.0, prefix="grammar-pattern")
    grammar_pattern_candidates = detect_local_candidates(grammar_pattern_tokens)
    assert not any(row["source_text"] == "急越" for row in grammar_pattern_candidates)

    single_restart_text = "货源不用操心有专门人来来负责客户"
    single_restart_tokens = tokens_from_text(
        single_restart_text, 0.0, 3.0, prefix="single-restart"
    )
    single_restart_candidates = detect_local_candidates(single_restart_tokens)
    single_restart = next(
        row for row in single_restart_candidates
        if row.get("source") == "local_repeat_detector" and row["source_text"] == "来"
    )
    single_restart["candidate_id"] = "d0001"
    oversized_start = single_restart_text.index("专门人来")
    oversized_end = oversized_start + len("专门人来") - 1
    oversized_single_restart = {
        **single_restart,
        "candidate_id": "d0002",
        "source": "deepseek_candidate",
        "type": "stutter",
        "confidence": 0.99,
        "start_i": oversized_start,
        "end_i": oversized_end,
        "start_token_id": single_restart_tokens[oversized_start]["id"],
        "end_token_id": single_restart_tokens[oversized_end]["id"],
        "token_ids": [
            row["id"] for row in single_restart_tokens[oversized_start : oversized_end + 1]
        ],
        "source_text": "专门人来",
        "source_indices": [oversized_start, oversized_end],
        "comparison_span": {"source_text": "来"},
        "preferred_take": "保留后一个来",
        "risk_flags": [],
    }
    exact_repeat_review = {
        "candidate_id": "d0001", "verdict": "approve", "confidence": 0.95,
        "reason": "只删除重复的一个来", "preferred_take": "保留后一个来",
        "proof": lossless_proof(),
    }
    oversized_repeat_review = {
        **exact_repeat_review,
        "candidate_id": "d0002",
        "confidence": 0.99,
    }
    single_restart_compiled = compile_semantic_decisions(
        single_restart_tokens,
        candidates=[oversized_single_restart, single_restart],
        corrections=[],
        reviews={
            "d0001": exact_repeat_review,
            "d0002": oversized_repeat_review,
        },
        pro_reviews={},
        business_terms=[],
    )
    assert single_restart_compiled["verified_deletions"][0]["source_text"] == "来"

    homophone_tokens = tokens_from_text(
        "这样的人生太清晰清晰的我很害怕", 0.0, 3.0, prefix="homophone-grammar"
    )
    homophone_candidates = detect_local_correction_candidates(homophone_tokens)
    assert len(homophone_candidates) == 1
    assert homophone_candidates[0]["source_text"] == "的"
    assert homophone_candidates[0]["replacement"] == "得"
    homophone_candidates[0]["candidate_id"] = "c0001"
    homophone_review = {
        "candidate_id": "c0001", "verdict": "approve", "confidence": 0.99,
        "reason": "重复谓语后的程度补语使用得",
        "preferred_take": "清晰得我很害怕", "proof": {},
    }
    homophone_compiled = compile_semantic_decisions(
        homophone_tokens,
        candidates=[],
        corrections=homophone_candidates,
        reviews={"c0001": homophone_review},
        pro_reviews={"c0001": homophone_review},
        business_terms=[],
    )
    assert homophone_compiled["corrections"][0]["replacement"] == "得"

    for text in (
        "播放量从来不是重点重点是客户",
        "服务告诉系统系统能直接工作",
    ):
        boundary_tokens = tokens_from_text(text, 0.0, 2.0, prefix="boundary")
        assert not detect_local_candidates(boundary_tokens)

    question_text = "你的视频号是不是做不起来"
    statement_text = "你的视频号不是做不起来"
    question_tokens = tokens_from_text(
        question_text + statement_text + "是没有用这套方法", 0.0, 4.0, prefix="question-answer"
    )
    question_candidate = {
        "candidate_id": "d0001",
        "operation": "deletion",
        "source": "pro_span_repair",
        "parent_candidate_id": "d0000",
        "type": "false_start",
        "confidence": 0.99,
        "start_i": 0,
        "end_i": len(question_text) - 1,
        "start_token_id": question_tokens[0]["id"],
        "end_token_id": question_tokens[len(question_text) - 1]["id"],
        "token_ids": [row["id"] for row in question_tokens[:len(question_text)]],
        "source_text": question_text,
        "source_indices": [0, len(question_text) - 1],
        "preferred_take": statement_text,
        "comparison_span": {"source_text": statement_text},
        "risk_flags": ["negation"],
    }
    assert deletion_changes_question_to_statement(question_candidate)
    question_compiled = compile_semantic_decisions(
        question_tokens,
        candidates=[question_candidate],
        corrections=[],
        reviews={"d0001": {
            "candidate_id": "d0001", "verdict": "approve", "confidence": 1.0,
            "preferred_take": statement_text, "proof": lossless_proof(),
        }},
        pro_reviews={},
        business_terms=[],
    )
    assert not question_compiled["verified_deletions"]
    assert question_compiled["rejected_operations"][0]["rejection_reason"] == (
        "question_answer_discourse_role_conflict"
    )

    inverted_restart_tokens = tokens_from_text(
        "发布的时候点左下角挂载企微刷到客户刷到感兴趣",
        0.0,
        4.0,
        prefix="inverted-restart",
    )
    inverted_candidates = detect_local_candidates(inverted_restart_tokens)
    inverted = next(row for row in inverted_candidates if row["source_text"] == "刷到")
    assert inverted["type"] == "false_start"
    inverted["candidate_id"] = "d0001"
    inverted_compiled = compile_semantic_decisions(
        inverted_restart_tokens,
        candidates=[inverted],
        corrections=[],
        reviews={"d0001": {
            "candidate_id": "d0001", "verdict": "approve", "confidence": 0.96,
            "preferred_take": "保留客户刷到感兴趣", "proof": lossless_proof(),
        }},
        pro_reviews={},
        business_terms=[],
    )
    assert inverted_compiled["verified_deletions"], inverted_compiled
    assert inverted_compiled["verified_deletions"][0]["source_text"] == "刷到"

    question_restart_text = "是不是有一个企业是不是也有一个企业微信的按钮"
    question_restart_tokens = tokens_from_text(
        question_restart_text, 0.0, 4.0, prefix="question-restart"
    )
    question_restart_candidates = detect_local_candidates(question_restart_tokens)
    question_restart = next(
        row for row in question_restart_candidates if row["source_text"] == "是不是有一个企业"
    )
    assert not deletion_changes_question_to_statement(question_restart)
    question_restart["candidate_id"] = "d0001"
    question_restart_compiled = compile_semantic_decisions(
        question_restart_tokens,
        candidates=[question_restart],
        corrections=[],
        reviews={"d0001": {
            "candidate_id": "d0001", "verdict": "approve", "confidence": 0.95,
            "preferred_take": "保留是不是也有一个企业微信的按钮", "proof": lossless_proof(),
        }},
        pro_reviews={},
        business_terms=[],
    )
    assert question_restart_compiled["verified_deletions"][0]["source_text"] == "是不是有一个企业"

    distinct_questions_text = "你是谁你的客户是谁你解决了什么问题"
    distinct_question_tokens = tokens_from_text(
        distinct_questions_text, 0.0, 3.0, prefix="distinct-questions"
    )
    distinct_question = {
        "candidate_id": "d0001", "operation": "deletion", "source": "deepseek_candidate",
        "type": "false_start", "confidence": 0.99, "start_i": 0, "end_i": 2,
        "start_token_id": distinct_question_tokens[0]["id"],
        "end_token_id": distinct_question_tokens[2]["id"],
        "token_ids": [row["id"] for row in distinct_question_tokens[:3]],
        "source_text": "你是谁", "source_indices": [0, 2],
        "comparison_span": {"source_text": "你的客户是谁"},
        "preferred_take": "保留你的客户是谁", "risk_flags": [],
    }
    assert deletion_removes_unique_complete_question(distinct_question)
    distinct_question_compiled = compile_semantic_decisions(
        distinct_question_tokens,
        candidates=[distinct_question],
        corrections=[],
        reviews={"d0001": {
            "candidate_id": "d0001", "verdict": "approve", "confidence": 0.99,
            "preferred_take": "保留你的客户是谁", "proof": lossless_proof(),
        }},
        pro_reviews={},
        business_terms=[],
    )
    assert not distinct_question_compiled["verified_deletions"]
    assert distinct_question_compiled["rejected_operations"][0]["rejection_reason"] == (
        "unique_question_information_loss"
    )

    instruction_tokens = tokens_from_text(
        "第一步先定位你是谁你的客户是谁", 0.0, 2.0, prefix="instruction-frame"
    )
    instruction_candidate = {
        "candidate_id": "d0001", "operation": "deletion", "source": "pro_span_repair",
        "parent_candidate_id": "d0000", "type": "false_start", "confidence": 0.95,
        "start_i": 3, "end_i": 5,
        "start_token_id": instruction_tokens[3]["id"],
        "end_token_id": instruction_tokens[5]["id"],
        "token_ids": [row["id"] for row in instruction_tokens[3:6]],
        "source_text": "先定位", "source_indices": [3, 5],
        "comparison_span": {"source_text": "你是谁你的客户是谁"},
        "preferred_take": "保留你是谁你的客户是谁", "risk_flags": [],
    }
    assert deletion_removes_unique_instruction_frame(instruction_candidate)
    instruction_compiled = compile_semantic_decisions(
        instruction_tokens,
        candidates=[instruction_candidate], corrections=[],
        reviews={"d0001": {
            "candidate_id": "d0001", "verdict": "approve", "confidence": 0.95,
            "preferred_take": "保留你是谁你的客户是谁", "proof": lossless_proof(),
        }},
        pro_reviews={}, business_terms=[],
    )
    assert not instruction_compiled["verified_deletions"]
    assert instruction_compiled["rejected_operations"][0]["rejection_reason"] == (
        "unique_instruction_information_loss"
    )

    subject_restart_tokens = tokens_from_text(
        "每一步都是稳扎稳打的走过来的人们问我我朋友问我你后悔不",
        0.0,
        5.0,
        prefix="subject-restart",
    )
    subject_restart_candidates = detect_local_candidates(subject_restart_tokens)
    assert any(row["source_text"] == "问我" for row in subject_restart_candidates)
    utterance_restart_tokens = tokens_from_text(
        "人们问我我朋友问我", 0.0, 2.0, prefix="utterance-subject-restart"
    )
    for index, token in enumerate(utterance_restart_tokens):
        token["id"] = f"u{1 if index < 4 else 2:04d}-w{index + 1:04d}"
    utterance_restart_candidates = detect_local_candidates(utterance_restart_tokens)
    assert any(row["source_text"] == "人们问我" for row in utterance_restart_candidates)

    acoustic_restart_text = "在广我们在广西做获客系统我们在广西做AI获客系统帮了客户"
    acoustic_restart_tokens = tokens_from_text(
        acoustic_restart_text, 0.0, 6.0, prefix="acoustic-restart"
    )
    prefix_cursor = ""
    fragment_end = first_take_end = -1
    for index, token in enumerate(acoustic_restart_tokens):
        token["id"] = f"u0001-w{index + 1:04d}"
        prefix_cursor += str(token["text"])
        if prefix_cursor == "在广":
            fragment_end = index
        if prefix_cursor == "在广我们在广西做获客系统":
            first_take_end = index
    assert fragment_end >= 0 and first_take_end > fragment_end
    for index, token in enumerate(acoustic_restart_tokens):
        shift = (1.0 if index > fragment_end else 0.0) + (0.8 if index > first_take_end else 0.0)
        token["start"] = float(token["start"]) + shift
        token["end"] = float(token["end"]) + shift
    acoustic_restart_candidates = detect_local_candidates(acoustic_restart_tokens)
    acoustic_restart = next(
        row for row in acoustic_restart_candidates
        if row["source_text"] == "在广我们在广西做获客系统"
    )
    assert acoustic_restart["comparison_span"]["source_text"] == "我们在广西做AI获客系统"

    restart_chain_text = (
        "如果当初没有放弃我那日薪2000的"
        "如果当初没有放弃"
        "如果当初没有放弃2000每天的我自己开的美甲店"
    )
    restart_chain_tokens = tokens_from_text(
        restart_chain_text, 0.0, 9.0, prefix="restart-chain"
    )
    restart_chain_candidates = detect_local_candidates(restart_chain_tokens)
    restart_chain = next(
        row
        for row in restart_chain_candidates
        if row.get("source") == "local_restart_chain_detector"
        and row["source_text"] == (
            "如果当初没有放弃我那日薪2000的如果当初没有放弃"
        )
    )
    assert restart_chain["comparison_span"]["source_text"].startswith(
        "如果当初没有放弃2000每天"
    )
    assert restart_chain["risk_flags"] == ["digit", "negation"]
    previous_attempt = "如果没有当初的那段放弃了我自己"
    expanded_chain_tokens = tokens_from_text(
        previous_attempt + restart_chain_text,
        0.0,
        12.0,
        prefix="expanded-restart-chain",
    )
    for index, token in enumerate(expanded_chain_tokens):
        token["id"] = (
            f"u{1 if index < len(previous_attempt) else 2:04d}-w{index + 1:04d}"
        )
    expanded_chain_candidates = detect_local_candidates(expanded_chain_tokens)
    expanded_chain = next(
        row
        for row in expanded_chain_candidates
        if row.get("chain_expansion") == "previous_utterance"
    )
    assert expanded_chain["start_i"] == 0
    assert expanded_chain["source_text"].startswith(previous_attempt)
    assert expanded_chain["source_text"].endswith(
        "如果当初没有放弃我那日薪2000的如果当初没有放弃"
    )
    expanded_chain["candidate_id"] = "d0001"
    repeated_quote_review = {
        "candidate_id": "d0001",
        "verdict": "approve",
        "confidence": 1.0,
        "reason": "前面的失败版本已被后面的完整版本覆盖",
        "preferred_take": "保留“如果当初没有放弃”开始的最后完整版本",
        "proof": lossless_proof(),
    }
    repeated_quote_compiled = compile_semantic_decisions(
        expanded_chain_tokens,
        candidates=[expanded_chain],
        corrections=[],
        reviews={"d0001": repeated_quote_review},
        pro_reviews={"d0001": repeated_quote_review},
        business_terms=[],
    )
    assert repeated_quote_compiled["verified_deletions"][0]["start_i"] == 0

    cumulative_tokens = tokens_from_text(
        "如果当初没有放弃第一遍如果当初没有放弃第二遍最后版本",
        0.0,
        6.0,
        prefix="compiled-audit",
    )
    cumulative_deletions = [
        {
            "candidate_id": "d0001", "operation": "deletion", "type": "false_start",
            "source": "local_restart_detector", "start_i": 0, "end_i": 10,
            "source_text": "".join(row["text"] for row in cumulative_tokens[0:11]),
        },
        {
            "candidate_id": "d0002", "operation": "deletion", "type": "false_start",
            "source": "local_restart_detector", "start_i": 11, "end_i": 21,
            "source_text": "".join(row["text"] for row in cumulative_tokens[11:22]),
        },
    ]
    cumulative_groups = build_compiled_audit_groups(cumulative_tokens, cumulative_deletions)
    assert len(cumulative_groups) == 1
    assert cumulative_groups[0]["operation_ids"] == ["d0001", "d0002"]
    single_deletion_groups = build_compiled_audit_groups(
        cumulative_tokens, [cumulative_deletions[0]]
    )
    assert single_deletion_groups[0]["operation_ids"] == ["d0001"]
    rollback_audits = normalize_compiled_audits({
        "version": "semantic-compiled-audit-v1",
        "audits": [{
            "group_id": "G001", "verdict": "rollback", "confidence": 0.99,
            "reason": "组合后仍不自然",
            "proof": {
                "meaning_preserved": True, "edited_text_fluent": False,
                "one_final_take": True, "no_failed_attempt": True,
            },
        }],
    }, cumulative_groups)
    rolled_back_compiled = rollback_failed_compiled_audits(
        cumulative_tokens,
        {
            "verified_deletions": list(cumulative_deletions),
            "delete_ranges": list(cumulative_deletions),
            "corrections": [],
            "uncertain_operations": [],
            "semantic_quality_status": "passed",
        },
        cumulative_groups,
        rollback_audits,
    )
    assert not rolled_back_compiled["verified_deletions"]
    assert len(rolled_back_compiled["uncertain_operations"]) == 2
    assert rolled_back_compiled["semantic_quality_status"] == "safe_output"
    approved_audits = normalize_compiled_audits({
        "version": "semantic-compiled-audit-v1",
        "audits": [{
            "group_id": "G001", "verdict": "approve", "confidence": 0.95,
            "reason": "组合后只剩一个完整版本",
            "proof": {
                "meaning_preserved": True, "edited_text_fluent": True,
                "one_final_take": True, "no_failed_attempt": True,
            },
        }],
    }, cumulative_groups)
    approved_compiled = rollback_failed_compiled_audits(
        cumulative_tokens,
        {
            "verified_deletions": list(cumulative_deletions),
            "delete_ranges": list(cumulative_deletions),
            "corrections": [],
            "uncertain_operations": [],
            "semantic_quality_status": "passed",
        },
        cumulative_groups,
        approved_audits,
    )
    assert len(approved_compiled["verified_deletions"]) == 2
    assert approved_compiled["compiled_transcript_audits"][0]["executed"] is True
    consensus_review = {
        "candidate_id": "d0001", "verdict": "approve", "confidence": 0.95,
        "reason": "独立复核通过", "proof": lossless_proof(),
    }
    consensus_pro = {**consensus_review, "confidence": 0.90}
    consensus_deletion = {
        **cumulative_deletions[0],
        "independent_review": consensus_review,
        "pro_review": consensus_pro,
    }
    consensus_groups = build_compiled_audit_groups(cumulative_tokens, [consensus_deletion])
    consensus_audits = normalize_compiled_audits({
        "version": "semantic-compiled-audit-v1",
        "audits": [{
            "group_id": "G001", "verdict": "approve", "confidence": 0.90,
            "reason": "三次独立判断一致",
            "proof": {
                "meaning_preserved": True, "edited_text_fluent": True,
                "one_final_take": True, "no_failed_attempt": True,
            },
        }],
    }, consensus_groups)
    consensus_kept = rollback_failed_compiled_audits(
        cumulative_tokens,
        {
            "verified_deletions": [consensus_deletion],
            "delete_ranges": [consensus_deletion],
            "corrections": [], "uncertain_operations": [],
            "semantic_quality_status": "passed",
        },
        consensus_groups,
        consensus_audits,
    )
    assert len(consensus_kept["verified_deletions"]) == 1


    # Nested approved candidates must not be resolved in discovery order.  The
    # complete independently calibrated false start should win over a short
    # stutter occupying its first two characters.
    overlap_text = "疫情疫情的到来让每个人都错不疫情的到来让每个人都措不及防"
    overlap_tokens = tokens_from_text(overlap_text, 0.0, 4.0, prefix="overlap-choice")
    short_repeat = {
        "candidate_id": "d0001", "operation": "deletion", "source": "local_repeat_detector",
        "type": "stutter", "confidence": 0.9, "start_i": 0, "end_i": 1,
        "source_text": "疫情", "source_indices": [0, 1],
        "token_ids": [row["id"] for row in overlap_tokens[0:2]],
        "comparison_span": {"source_text": "疫情"}, "risk_flags": [],
    }
    full_restart_end = len("疫情疫情的到来让每个人都错不") - 1
    full_restart = {
        "candidate_id": "d0002r1", "operation": "deletion", "source": "pro_span_repair",
        "parent_candidate_id": "d0002", "type": "false_start", "confidence": 0.95,
        "start_i": 0, "end_i": full_restart_end,
        "source_text": overlap_text[: full_restart_end + 1],
        "source_indices": [0, full_restart_end],
        "token_ids": [row["id"] for row in overlap_tokens[: full_restart_end + 1]],
        "comparison_span": {"source_text": "疫情的到来让每个人都措不及防"}, "risk_flags": [],
    }
    overlap_compiled = compile_semantic_decisions(
        overlap_tokens,
        candidates=[short_repeat, full_restart],
        corrections=[],
        reviews={
            "d0001": {"candidate_id": "d0001", "verdict": "approve", "confidence": 0.95,
                       "preferred_take": "保留后一遍完整表达", "proof": lossless_proof()},
            "d0002r1": {"candidate_id": "d0002r1", "verdict": "approve", "confidence": 0.98,
                         "preferred_take": "保留后一遍完整表达", "proof": lossless_proof()},
        },
        pro_reviews={},
        business_terms=[],
    )
    assert [row["candidate_id"] for row in overlap_compiled["verified_deletions"]] == ["d0002r1"]

    ai_payload = {
        "version": "semantic-edit-candidates-v1",
        "corrections": [],
        "deletions": [{
            "start_token_id": tokens[0]["id"],
            "end_token_id": tokens[1]["id"],
            "source_text": "每天",
            "type": "false_start",
            "confidence": 0.96,
            "reason": "第一遍未形成独立表达，后一遍接续完整",
            "preferred_take": "保留后一遍完整表达",
        }],
    }
    review_payload = {
        "version": "semantic-edit-reviews-v2",
        "reviews": [
            {
                "candidate_id": "d0001",
                "verdict": "approve",
                "confidence": 0.99,
                "reason": "前一遍是相邻完全重复",
                "preferred_take": "保留后一遍每天",
                "proof": lossless_proof(),
            }
        ],
    }
    invalid_review_payload = {
        "version": "semantic-edit-reviews-v1",
        "reviews": [{
            "candidate_id": "d0001",
            "verdict": "通过",
            "confidence": 0.99,
            "reason": "枚举值不合法，必须触发同阶段重试",
            "preferred_take": "保留后一遍每天",
        }],
    }
    compiled_audit_payload = {
        "version": "semantic-compiled-audit-v1",
        "audits": [{
            "group_id": "G001",
            "verdict": "approve",
            "confidence": 0.95,
            "reason": "删除后只保留一遍完整表达",
            "proof": {
                "meaning_preserved": True,
                "edited_text_fluent": True,
                "one_final_take": True,
                "no_failed_attempt": True,
            },
        }],
    }
    responses = [
        (ai_payload, {"model": "flash", "usage": {}, "latency_ms": 1}),
        (ai_payload, {"model": "flash", "usage": {}, "latency_ms": 1}),
        (invalid_review_payload, {"model": "flash", "usage": {}, "latency_ms": 1}),
        (review_payload, {"model": "flash", "usage": {}, "latency_ms": 1}),
        (review_payload, {"model": "pro", "usage": {}, "latency_ms": 1}),
        (compiled_audit_payload, {"model": "pro", "usage": {}, "latency_ms": 1}),
    ]
    with patch("semantic_edit._call_json", side_effect=responses) as call_json:
        result = analyze_semantic_edits(
            tokens,
            base_url="https://example.test/v1",
            api_key="secret",
            fast_model="flash",
            reasoning_model="pro",
        )
    assert result["status"] == "ok", result
    assert result["semantic_quality_status"] == "passed"
    assert result["verified_deletions"][0]["source_text"] == "每天"
    assert result["verified_deletions"][0]["candidate_types"] == ["exact_repeat", "false_start"]
    assert result["validation"]["token_coverage"] == 1.0
    assert result["api_calls"] == 6
    assert [call.kwargs["model"] for call in call_json.call_args_list] == [
        "flash", "flash", "flash", "flash", "pro", "pro",
    ]
    assert [call.kwargs["reasoning_effort"] for call in call_json.call_args_list] == [
        "disabled", "disabled", "disabled", "disabled", "medium", "medium",
    ]

    class FakeResponse:
        def __init__(self, payload: dict) -> None:
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self) -> bytes:
            return json.dumps(self.payload, ensure_ascii=False).encode("utf-8")

    last_retained_id = tokens[-1]["id"]
    pipeline_responses = iter(responses)

    def complete_pipeline_response(*_args, **kwargs):
        if kwargs["user_payload"].get("version") != CAPTION_WINDOW_VERSION:
            return next(pipeline_responses)
        plain_text = kwargs["user_payload"]["source"]["plain_text"]
        return ({
            "version": CAPTION_WINDOW_VERSION,
            "segments": [
                {"text": plain_text[index : index + 10], "grade": "preferred"}
                for index in range(0, len(plain_text), 10)
            ],
        }, {"model": "flash", "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}, "latency_ms": 1})

    with patch("semantic_edit._call_json", side_effect=complete_pipeline_response) as pipeline_call:
        full = analyze_transcript(
            tokens,
            base_url="https://example.test/v1",
            model="flash",
            fast_model="flash",
            reasoning_model="pro",
            api_key="secret",
            layout={"recommended_max_units": 20, "absolute_max_units": 30, "hard_width_px": 1000},
            width=1080,
            height=1920,
        )
    assert full["status"] == "ok", full
    assert full["pipeline_version"] == "semantic-edit-v1+caption-lossless-segments-v6"
    assert pipeline_call.call_args_list[0].kwargs["model"] == "flash"
    assert pipeline_call.call_args_list[0].kwargs["reasoning_effort"] == "disabled"
    assert pipeline_call.call_args_list[1].kwargs["model"] == "flash"
    assert pipeline_call.call_args_list[1].kwargs["reasoning_effort"] == "disabled"
    assert pipeline_call.call_args_list[2].kwargs["reasoning_effort"] == "disabled"
    assert pipeline_call.call_args_list[3].kwargs["reasoning_effort"] == "disabled"
    assert pipeline_call.call_args_list[4].kwargs["model"] == "pro"
    assert pipeline_call.call_args_list[4].kwargs["reasoning_effort"] == "medium"
    assert pipeline_call.call_args_list[5].kwargs["model"] == "pro"
    assert full["semantic_schema_version"] == "semantic-edit-decisions-v1"
    assert full["delete_ranges"][0]["source_text"] == "每天"
    assert full["captions"][-1]["token_ids"][-1] == last_retained_id
    assert all(len(row["display_text"].replace(" ", "")) <= 11 for row in full["captions"])
    assert full["validation"]["hard_max_characters"] == 11

    comparison_tokens = tokens_from_text("精准进线精准客资进来", 0.0, 3.0, prefix="repeat")
    semantic_candidate_payload = {
        "version": "semantic-edit-candidates-v1",
        "corrections": [],
        "deletions": [
            {
                "start_token_id": comparison_tokens[0]["id"],
                "end_token_id": comparison_tokens[3]["id"],
                "source_text": "精准进线",
                "type": "semantic_repeat",
                "confidence": 0.96,
                "reason": "两次表达近似",
                "preferred_take": "保留精准客资进来",
            }
        ],
    }
    normalized = normalize_candidate_response(semantic_candidate_payload, comparison_tokens)["deletions"]
    candidate = normalized[0]
    flash_review = {"candidate_id": candidate["candidate_id"], "verdict": "approve", "confidence": 0.96}
    pro_review = {"candidate_id": candidate["candidate_id"], "verdict": "uncertain", "confidence": 0.99}
    compiled = compile_semantic_decisions(
        comparison_tokens,
        candidates=normalized,
        corrections=[],
        reviews={candidate["candidate_id"]: flash_review},
        pro_reviews={candidate["candidate_id"]: pro_review},
        business_terms=[],
    )
    assert not compiled["verified_deletions"]
    assert len(compiled["uncertain_operations"]) == 1
    assert compiled["semantic_quality_status"] == "safe_output"

    approved_repeat = compile_semantic_decisions(
        comparison_tokens,
        candidates=normalized,
        corrections=[],
        reviews={candidate["candidate_id"]: {
            "candidate_id": candidate["candidate_id"],
            "verdict": "approve",
            "confidence": 0.97,
            "proof": lossless_proof(),
        }},
        pro_reviews={},
        business_terms=[],
    )
    assert approved_repeat["verified_deletions"][0]["source_text"] == "精准进线"

    protected_tokens = tokens_from_text("不是重点不是重点", 0.0, 2.0, prefix="protected")
    protected = detect_local_candidates(protected_tokens)
    protected[0]["candidate_id"] = "d0001"
    compiled_protected = compile_semantic_decisions(
        protected_tokens,
        candidates=protected,
        corrections=[],
        reviews={"d0001": {"candidate_id": "d0001", "verdict": "uncertain", "confidence": 0.99}},
        pro_reviews={},
        business_terms=[],
    )
    assert compiled_protected["semantic_quality_status"] == "safe_output"
    assert not compiled_protected["verified_deletions"]
    assert len(compiled_protected["uncertain_operations"]) == 1

    approved_protected = compile_semantic_decisions(
        protected_tokens,
        candidates=protected,
        corrections=[],
        reviews={"d0001": {
            "candidate_id": "d0001",
            "verdict": "approve",
            "confidence": 0.98,
            "proof": lossless_proof(),
        }},
        pro_reviews={},
        business_terms=[],
    )
    assert approved_protected["verified_deletions"][0]["source_text"] == "不是重点"

    # A reviewer cannot upgrade a weak AI guess into an executed deletion.
    # Discovery and review are independent gates.
    low_confidence = dict(normalized[0])
    low_confidence["confidence"] = 0.6
    low_confidence["candidate_id"] = "d0001"
    approved_low_confidence = compile_semantic_decisions(
        comparison_tokens,
        candidates=[low_confidence],
        corrections=[],
        reviews={"d0001": {
            "candidate_id": "d0001",
            "verdict": "approve",
            "confidence": 0.99,
            "proof": lossless_proof(),
        }},
        pro_reviews={},
        business_terms=[],
    )
    assert not approved_low_confidence["verified_deletions"]
    assert len(approved_low_confidence["uncertain_operations"]) == 1

    joint_tokens = tokens_from_text("每天每天每天几十个精准进线", 0.0, 3.0, prefix="joint")
    joint_items = [
        {
            "candidate_id": "d0001", "operation": "deletion", "type": "exact_repeat",
            "start_i": 0, "end_i": 1, "source_text": "每天",
        },
        {
            "candidate_id": "d0002", "operation": "deletion", "type": "semantic_repeat",
            "start_i": 2, "end_i": 8, "source_text": "每天每天几十个",
        },
    ]
    joint_review = build_review_items(joint_items, joint_tokens)
    assert all(len(row["related_operations"]) == 2 for row in joint_review)
    assert joint_review[0]["text_after_all_operations"] == "精准进线"

    bigmodel = normalize_bigmodel_response(
        {
            "result": {
                "text": "测试",
                "utterances": [
                    {
                        "start_time": 0,
                        "end_time": 400,
                        "text": "测试",
                        "words": [
                            {"start_time": 0, "end_time": 200, "text": "测", "confidence": 0},
                            {"start_time": 200, "end_time": 400, "text": "试", "confidence": 0.91},
                        ],
                    }
                ],
            }
        }
    )
    words = bigmodel["utterances"][0]["words"]
    assert words[0]["confidence"] is None
    assert words[1]["confidence"] == 0.91

    captured_request = {}
    class FlashResponse(FakeResponse):
        headers = {"X-Api-Status-Code": "20000000", "X-Api-Message": "OK"}

    def capture_flash(request, timeout):
        captured_request["headers"] = dict(request.header_items())
        captured_request["payload"] = json.loads(request.data.decode("utf-8"))
        captured_request["timeout"] = timeout
        return FlashResponse({"result": {"text": "测试", "utterances": []}})

    with tempfile.TemporaryDirectory() as temporary:
        audio = Path(temporary) / "flash.wav"
        audio.write_bytes(b"RIFF-test")
        with patch("urllib.request.urlopen", side_effect=capture_flash):
            recognize_bigmodel_flash(
                audio,
                appid="app-key",
                token="access-key",
                boosting_table_name="业务热词",
            )
    headers = {key.casefold(): value for key, value in captured_request["headers"].items()}
    assert headers["x-api-resource-id"] == "volc.bigasr.auc_turbo"
    assert headers["x-api-access-key"] == "access-key"
    assert "x-api-key" not in headers
    assert captured_request["payload"]["request"]["boosting_table_name"] == "业务热词"

    standard_requests = []

    class StandardResponse(FakeResponse):
        def __init__(self, payload: dict, status: str) -> None:
            super().__init__(payload)
            self.headers = {
                "X-Api-Status-Code": status,
                "X-Api-Message": "OK",
                "X-Tt-Logid": "log-1",
            }

    def capture_standard(request, timeout):
        standard_requests.append({
            "url": request.full_url,
            "headers": {key.casefold(): value for key, value in request.header_items()},
            "payload": json.loads(request.data.decode("utf-8")),
            "timeout": timeout,
        })
        if request.full_url.endswith("/submit"):
            return StandardResponse({}, "20000000")
        if len(standard_requests) == 2:
            return StandardResponse({}, "20000001")
        return StandardResponse(
            {"result": {"text": "测试", "utterances": []}},
            "20000000",
        )

    with tempfile.TemporaryDirectory() as temporary:
        audio = Path(temporary) / "standard.wav"
        audio.write_bytes(b"RIFF-standard")
        with patch("urllib.request.urlopen", side_effect=capture_standard), patch("asr_provider.time.sleep"):
            standard = recognize_bigmodel_standard(
                audio,
                appid="",
                token="",
                api_key="new-api-key",
                resource_id="volc.bigasr.auc_turbo",
                poll_interval=0.2,
            )
    assert standard["result"]["text"] == "测试"
    assert [row["url"].rsplit("/", 1)[-1] for row in standard_requests] == ["submit", "query", "query"]
    assert standard_requests[0]["payload"]["audio"]["format"] == "wav"
    assert standard_requests[0]["payload"]["audio"]["data"]
    assert standard_requests[0]["headers"]["x-api-resource-id"] == "volc.bigasr.auc_turbo"
    assert standard_requests[0]["headers"]["x-api-key"] == "new-api-key"
    assert "x-api-access-key" not in standard_requests[0]["headers"]
    assert len({row["headers"]["x-api-request-id"] for row in standard_requests}) == 1

    with tempfile.TemporaryDirectory() as temporary:
        audio = Path(temporary) / "standard.wav"
        audio.write_bytes(b"RIFF-standard")
        standard_raw = {"result": {"text": "测试", "utterances": []}}
        with patch("asr_provider.recognize_bigmodel_standard", return_value=standard_raw) as recognize:
            standard_result = transcribe_audio(
                audio,
                appid="app",
                token="token",
                mode="bigmodel_standard",
                resource_id="volc.bigasr.auc_turbo",
            )
        assert standard_result["provider"] == "bigmodel_standard"
        assert recognize.call_args.kwargs["resource_id"] == "volc.seedasr.auc"

    with tempfile.TemporaryDirectory() as temporary:
        audio = Path(temporary) / "test.wav"
        audio.write_bytes(b"RIFF-test")
        legacy_response = {
            "utterances": [{
                "start_time": 0,
                "end_time": 200,
                "text": "好",
                "words": [{"start_time": 0, "end_time": 200, "text": "好"}],
            }]
        }
        with patch("asr_provider.recognize_bigmodel_flash", side_effect=RuntimeError("permission denied")), patch(
            "asr_provider.submit_audio", return_value="task-1"
        ), patch("asr_provider.query_until_done", return_value=legacy_response):
            fallback = transcribe_audio(audio, appid="app", token="token", mode="bigmodel_flash")
        assert fallback["provider"] == "legacy_subtitle"
        assert "permission denied" in fallback["fallback_reason"]
        assert fallback["items"][0]["text"] == "好"
    print("Semantic edit checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

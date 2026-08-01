from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from markdown_edit import (  # noqa: E402
    CAPTION_MARKDOWN_PROMPT,
    MARKDOWN_CAPTION_PROMPT_VERSION,
    MARKDOWN_SEMANTIC_PROMPT_VERSION,
    SEMANTIC_MARKDOWN_PROMPT,
    SEMANTIC_LINE_CAPACITY_SLACK,
    SEMANTIC_LINE_SPLIT_PAUSE_MS,
    SEMANTIC_PAUSE_MARKER_MS,
    EmptyMarkedTranscriptError,
    build_caption_boundary_source,
    build_markdown_lines,
    call_markdown_model,
    detect_semantic_markup_risks,
    markdown_source,
    parse_caption_boundary_ids,
    parse_caption_markdown,
    parse_semantic_markdown,
)
from llm_analysis import (  # noqa: E402
    _lexical_protected_breaks,
    analyze_transcript,
    apply_high_confidence_corrections,
    plan_verified_captions,
)
from caption_prompt_policy import CAPTION_DEPENDENCY_PRINCIPLES  # noqa: E402
from caption_planner import (  # noqa: E402
    CAPTION_SEQUENCE_BATCH_REPAIR_PROMPT,
    CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
    _build_caption_sequence_choices,
    apply_caption_sequence_repairs,
    detect_caption_sequence_risks,
    repair_caption_sequence_batch,
)
from main import (  # noqa: E402
    _ai_removal_segments,
    _merge_removed_segments,
    _retained_dead_air_segments,
)
from cut_silence import Segment  # noqa: E402
from make_subtitle import TimingSegment  # noqa: E402
from subtitle_layout import build_layout_capacity  # noqa: E402


def _tokens(pieces: list[str], *, gaps: dict[int, float] | None = None) -> list[dict]:
    gaps = gaps or {}
    cursor = 0.0
    rows: list[dict] = []
    for index, piece in enumerate(pieces):
        start = cursor
        end = start + 0.12
        rows.append(
            {
                "id": f"u0001-w{index + 1:04d}",
                "text": piece,
                "original_text": piece,
                "start": round(start, 3),
                "end": round(end, 3),
            }
        )
        cursor = end + gaps.get(index, 0.0)
    return rows


def _choose_batched_caption_candidates(
    preferred_segments: list[list[str]] | None = None,
):
    preferred_segments = preferred_segments or []

    def choose(*_args, **kwargs):
        source = kwargs["user_payload"]["source"]
        decisions = []
        for task in source["tasks"]:
            candidates = list(task["candidates"])
            selected = next(
                (
                    candidate
                    for candidate in candidates
                    if [segment["text"] for segment in candidate["segments"]]
                    in preferred_segments
                ),
                candidates[0],
            )
            decisions.append({
                "repair_id": task["repair_id"],
                "choice_id": selected["choice_id"],
                "confidence": 0.99,
                "reason": "批量检查后选择左右语义和口播节奏最自然的候选",
            })
        payload = {
            "version": CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
            "decisions": decisions,
        }
        return payload, {
            "attempt_count": 1,
            "latency_ms": 10,
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 10,
                "total_tokens": 20,
            },
            "raw_response": json.dumps(payload, ensure_ascii=False),
        }

    return choose


def _line(prefix: str, tokens: list[dict], start_i: int, end_i: int, number: int) -> dict:
    return {
        "line_id": f"{prefix}{number:04d}",
        "start_i": start_i,
        "end_i": end_i,
        "text": "".join(str(row["text"]) for row in tokens[start_i : end_i + 1]),
        "inline_text": "".join(str(row["text"]) for row in tokens[start_i : end_i + 1]),
        "token_ids": [str(row["id"]) for row in tokens[start_i : end_i + 1]],
    }


def check_pause_serialization() -> None:
    tokens = _tokens(["这", "是", "原", "文"], gaps={1: 0.4})
    lines = build_markdown_lines(
        tokens,
        prefix="M",
        max_characters=36,
        pause_marker_ms=80,
    )
    rendered = markdown_source(lines)
    assert rendered == "@M0001 这是[0.4s]原文", rendered


def check_semantic_pause_evidence_is_denoised() -> None:
    pieces = list("这是为了填满技术锚点而加入的一段正常口播内容发布的时候点左下角挂载企微刷到客户刷到")
    index_by_prefix: dict[str, int] = {}
    rendered = ""
    for index, piece in enumerate(pieces):
        rendered += piece
        index_by_prefix[rendered] = index
    gaps = {
        index_by_prefix["这是为了填满技术锚点而加入的一段正常口播内容发布的时候点左下角挂载"]: 0.36,
        index_by_prefix["这是为了填满技术锚点而加入的一段正常口播内容发布的时候点左下角挂载企"]: 0.28,
        index_by_prefix["这是为了填满技术锚点而加入的一段正常口播内容发布的时候点左下角挂载企微"]: 1.9,
        index_by_prefix["这是为了填满技术锚点而加入的一段正常口播内容发布的时候点左下角挂载企微刷到"]: 0.48,
    }
    tokens = _tokens(pieces, gaps=gaps)
    lines = build_markdown_lines(
        tokens,
        prefix="M",
        max_characters=120,
        pause_marker_ms=SEMANTIC_PAUSE_MARKER_MS,
        split_on_utterance=False,
        split_on_long_pause=True,
        pause_split_ms=SEMANTIC_LINE_SPLIT_PAUSE_MS,
        min_characters_before_pause_break=20,
        include_terminal_pause_marker=True,
    )
    source = markdown_source(lines)
    assert "挂载企微[1.9s]" in source, source
    assert "企[0.3s]微" not in source, source
    assert "挂载[0.4s]企微" not in source, source
    assert lines[0]["text"].endswith("挂载企微"), lines

    capacity_tokens = _tokens(
        [*(["前"] * 119), "企", "微", "刷", "到"],
        gaps={120: 1.9},
    )
    capacity_lines = build_markdown_lines(
        capacity_tokens,
        prefix="M",
        max_characters=120,
        pause_marker_ms=SEMANTIC_PAUSE_MARKER_MS,
        split_on_utterance=False,
        split_on_long_pause=True,
        pause_split_ms=SEMANTIC_LINE_SPLIT_PAUSE_MS,
        min_characters_before_pause_break=48,
        include_terminal_pause_marker=True,
        capacity_slack_characters=SEMANTIC_LINE_CAPACITY_SLACK,
    )
    assert capacity_lines[0]["text"].endswith("企微"), capacity_lines[0]
    assert capacity_lines[0]["inline_text"].endswith("企微[1.9s]"), capacity_lines[0]


def check_semantic_risk_detector_catches_wrong_restart_spans() -> None:
    pieces = list("挂载企微刷到客户刷到你看左下角是不是有一个企业是不是也有一个企业微信")
    gaps = {
        3: 1.9,
        22: 1.21,
    }
    tokens = _tokens(pieces, gaps=gaps)
    lines = [_line("M", tokens, 0, len(tokens) - 1, 1)]
    wrong = parse_semantic_markdown(
        "@M0001 挂载[-企-][-微-][-刷到-]客户刷到"
        "你看左下角是不是有一个[-企业-]是不是也有一个企业微信",
        lines,
        tokens,
    )
    risks = detect_semantic_markup_risks(wrong, tokens)
    assert {
        row["code"] for row in risks
    } == {
        "deletion_crosses_strong_pause",
        "incomplete_restart_left_behind",
    }, risks

    corrected = parse_semantic_markdown(
        "@M0001 挂载企微[-刷到-]客户刷到"
        "你看左下角[-是不是有一个企业-]是不是也有一个企业微信",
        lines,
        tokens,
    )
    assert not detect_semantic_markup_risks(corrected, tokens), corrected


def check_ai_occurrences_are_not_borrowed() -> None:
    tokens = _tokens(
        ["你", "的", "工", "厂", "你", "的", "服", "务", "告", "诉", "AI", "AI", "能", "直", "接", "用"]
    )
    lines = [
        _line("M", tokens, 0, 3, 1),
        _line("M", tokens, 4, 10, 2),
        _line("M", tokens, 11, 15, 3),
    ]
    parsed = parse_semantic_markdown(
        "\n".join(
            [
                "@M0001 你的工厂",
                "@M0002 你的服务告诉AI",
                "@M0003 AI能直接用",
            ]
        ),
        lines,
        tokens,
    )
    assert not parsed["line_failures"], parsed
    assert not parsed["deletions"], parsed
    assert "".join(row["text"] for row in tokens[4:11]) == "你的服务告诉AI"
    assert tokens[10]["id"] != tokens[11]["id"]


def check_separator_only_correction_preserves_original_tokens() -> None:
    tokens = _tokens(["告诉", "AI", "AI", "能", "直接", "用"])
    lines = [_line("M", tokens, 0, len(tokens) - 1, 1)]
    parsed = parse_semantic_markdown(
        "@M0001 [告诉AIAI=>告诉AI AI]能直接用",
        lines,
        tokens,
    )
    assert not parsed["line_failures"], parsed
    assert not parsed["corrections"], parsed
    assert parsed["normalized_operations"][0]["type"] == (
        "separator_only_correction_ignored"
    ), parsed
    assert tokens[1]["id"] != tokens[2]["id"]


def check_exact_span_deletion_and_correction() -> None:
    tokens = _tokens(["每", "天", "每", "天", "选传销", "开", "店"])
    lines = [_line("M", tokens, 0, 6, 1)]
    parsed = parse_semantic_markdown(
        "@M0001 每天[-每天-][选传销=>学传播]开店",
        lines,
        tokens,
    )
    assert not parsed["line_failures"], parsed
    deletion = parsed["deletions"][0]
    assert deletion["source_indices"] == [2, 3], deletion
    assert deletion["source_text"] == "每天", deletion
    correction = parsed["corrections"][0]
    assert correction["source_indices"] == [4, 4], correction
    assert correction["replacement"] == "学传播", correction


def check_invalid_line_is_isolated() -> None:
    tokens = _tokens(["保", "留", "原", "话", "另", "一", "行"])
    lines = [_line("M", tokens, 0, 3, 1), _line("M", tokens, 4, 6, 2)]
    parsed = parse_semantic_markdown(
        "@M0001 保留错话\n@M0002 另一行",
        lines,
        tokens,
    )
    assert len(parsed["line_failures"]) == 1, parsed
    assert parsed["line_failures"][0]["line_id"] == "M0001", parsed
    assert not parsed["deletions"] and not parsed["corrections"], parsed


def check_anchor_relocation_is_lossless() -> None:
    tokens = _tokens(["你", "的工厂", "继续"])
    lines = [_line("M", tokens, 0, 0, 1), _line("M", tokens, 1, 2, 2)]
    parsed = parse_semantic_markdown(
        "@M0001 [-你-]\n@M0002 [的工厂=>你的工厂]继续",
        lines,
        tokens,
    )
    assert not parsed["line_failures"], parsed
    assert not parsed["deletions"] and not parsed["corrections"], parsed
    assert parsed["normalized_operations"][0]["type"] == "anchor_text_relocation", parsed


def check_caption_boundaries() -> None:
    tokens = _tokens(
        ["今", "年", "有", "一", "批", "从", "来", "不", "敢", "出", "镜", "的", "老", "板", "AI"]
    )
    lines = [_line("C", tokens, 0, 14, 1)]
    parsed = parse_caption_markdown(
        "@C0001 今年有一批/从来不敢出镜的老板/AI/",
        lines,
        tokens,
    )
    assert not parsed["line_failures"], parsed
    assert parsed["caption_ends"] == [4, 13], parsed

    invalid = parse_caption_markdown(
        "@C0001 今年有一批从来不敢出镜的老板A/I",
        lines,
        tokens,
    )
    assert invalid["line_failures"], invalid
    assert "token 内部" in invalid["line_failures"][0]["reason"], invalid


def check_boundary_id_protocol_is_immutable() -> None:
    tokens = _tokens(
        ["让", "AI", "彻底", "的", "搞懂", "你的", "业", "务"],
        gaps={2: 0.4},
    )
    source, boundary_map = build_caption_boundary_source(tokens)
    assert source == (
        "让<B1>AI<B2>彻底<B3|pause=0.4s>的<B4>搞懂<B5>你的<B6>业<B7>务"
    ), source
    parsed = parse_caption_boundary_ids(
        '{"caption_ends":["B3","B7"]}',
        boundary_map,
    )
    assert not parsed["line_failures"], parsed
    assert parsed["caption_ends"] == [2, 6], parsed
    rewritten = parse_caption_boundary_ids(
        '{"caption_ends":["让AI彻底搞懂你的业务"]}',
        boundary_map,
    )
    assert rewritten["line_failures"], rewritten
    assert "只允许边界编号" in rewritten["line_failures"][0]["reason"], rewritten
    unknown = parse_caption_boundary_ids(
        '{"caption_ends":["B999"]}',
        boundary_map,
    )
    assert unknown["line_failures"], unknown
    assert "允许集合" in unknown["line_failures"][0]["reason"], unknown
    duplicate = parse_caption_boundary_ids(
        '{"caption_ends":["B3","B3"]}',
        boundary_map,
    )
    assert any("重复" in row["reason"] for row in duplicate["line_failures"])
    unordered = parse_caption_boundary_ids(
        '{"caption_ends":["B7","B3"]}',
        boundary_map,
    )
    assert any("时间顺序" in row["reason"] for row in unordered["line_failures"])
    no_break = parse_caption_boundary_ids('{"caption_ends":[]}', boundary_map)
    assert not no_break["line_failures"] and not no_break["caption_ends"], no_break
    missing_brace = parse_caption_boundary_ids(
        '{"caption_ends":["B3","B7"]',
        boundary_map,
    )
    assert not missing_brace["line_failures"], missing_brace
    assert missing_brace["caption_ends"] == [2, 6], missing_brace
    assert (
        missing_brace["protocol_normalization"]
        == "missing_final_object_brace"
    ), missing_brace
    protected_source, protected_map = build_caption_boundary_source(
        tokens,
        forbidden_after_indices={5, 6},
    )
    assert "<B6>" not in protected_source and "<B7>" not in protected_source
    assert "B6" not in protected_map and "B7" not in protected_map
    phrase_tokens = _tokens(list("别再说视频号做不起来了"))
    protected_breaks, _ = _lexical_protected_breaks(
        [str(token["text"]) for token in phrase_tokens]
    )
    phrase_source, phrase_map = build_caption_boundary_source(
        phrase_tokens,
        forbidden_after_indices=protected_breaks,
    )
    assert "<B4>" not in phrase_source and "<B5>" not in phrase_source
    assert "B4" not in phrase_map and "B5" not in phrase_map


def check_caption_prompt_is_context_first_without_syntax_deadlock() -> None:
    assert MARKDOWN_CAPTION_PROMPT_VERSION.endswith("caption-boundaries-v14-verified-choices")
    assert MARKDOWN_SEMANTIC_PROMPT_VERSION.endswith("semantic-v9")
    assert "独立口头填充词" in SEMANTIC_MARKDOWN_PROMPT
    assert "嗯，我同意" in SEMANTIC_MARKDOWN_PROMPT
    assert "pause 和 prosody 是声音证据" in CAPTION_MARKDOWN_PROMPT
    assert "动词与必要宾语" in CAPTION_MARKDOWN_PROMPT
    assert "短停顿不能凌驾于语法和语义" in CAPTION_MARKDOWN_PROMPT
    assert "孤字、悬空成分、回读误解或无必要碎片" in CAPTION_MARKDOWN_PROMPT
    assert "每条字幕最多 11 个可见字符" in CAPTION_MARKDOWN_PROMPT
    assert "真实像素宽度" not in CAPTION_MARKDOWN_PROMPT
    assert '{"caption_ends"' in CAPTION_MARKDOWN_PROMPT
    assert "不得改字、删字、补字" in CAPTION_MARKDOWN_PROMPT


def check_semantic_prompt_keeps_last_successful_repeat() -> None:
    assert MARKDOWN_SEMANTIC_PROMPT_VERSION.endswith("v9")
    assert "识别“重复表达链”" in SEMANTIC_MARKDOWN_PROMPT
    assert "删除链中此前的所有版本，只保留最后一个成功版本" in SEMANTIC_MARKDOWN_PROMPT
    assert "它的下一句已经不再重复或近似表达同一个意思" in SEMANTIC_MARKDOWN_PROMPT
    assert "语义、事实和上下文上仍然完整通畅" in SEMANTIC_MARKDOWN_PROMPT


def check_retained_dead_air_is_compressed_once() -> None:
    tokens = (
        {
            "id": "u0001-w0001",
            "text": "给你",
            "start": 0.0,
            "end": 0.1,
        },
        {
            "id": "u0001-w0002",
            "text": "一套方案",
            "start": 2.5,
            "end": 2.7,
        },
    )
    segments = [TimingSegment(0.0, 2.7, "给你一套方案", tokens)]
    removed, compiled = _retained_dead_air_segments(segments, set())
    assert len(removed) == 1, removed
    assert abs(removed[0].start - 0.18) < 0.001, removed
    assert abs(removed[0].end - 2.42) < 0.001, removed
    assert compiled[0]["source_gap_ms"] == 2400, compiled
    assert compiled[0]["preserved_gap_ms"] == 160, compiled

    short_tokens = (
        {**tokens[0]},
        {**tokens[1], "start": 0.4, "end": 0.6},
    )
    short_segments = [TimingSegment(0.0, 1.45, "给你一套方案", short_tokens)]
    assert _retained_dead_air_segments(short_segments, set()) == ([], [])

    deleted_middle = (
        tokens[0],
        {
            "id": "u0001-w0002",
            "text": "哎",
            "start": 1.0,
            "end": 1.1,
        },
        {
            "id": "u0001-w0003",
            "text": "一套方案",
            "start": 2.5,
            "end": 2.7,
        },
    )
    deleted_segments = [TimingSegment(0.0, 2.7, "给你哎一套方案", deleted_middle)]
    assert _retained_dead_air_segments(
        deleted_segments, {"u0001-w0002"}
    ) == ([], [])

    merged = _merge_removed_segments(
        [removed[0], Segment(0.5, 1.0)],
        2.7,
    )
    assert len(merged) == 1, merged
    assert abs(merged[0].start - 0.18) < 0.001, merged
    assert abs(merged[0].end - 2.42) < 0.001, merged

    edge_tokens = (
        {
            "id": "u0001-w0001",
            "text": "开",
            "start": 1.0,
            "end": 1.1,
        },
        {
            "id": "u0001-w0002",
            "text": "始",
            "start": 1.2,
            "end": 2.0,
        },
    )
    edge_segments = [TimingSegment(1.0, 2.0, "开始", edge_tokens)]
    edge_removed, edge_compiled = _retained_dead_air_segments(
        edge_segments,
        set(),
        duration=3.0,
    )
    assert edge_removed == [Segment(0.0, 0.84), Segment(2.16, 3.0)], edge_removed
    assert [row["source"] for row in edge_compiled] == [
        "leading_retained_token_gap",
        "trailing_retained_token_gap",
    ], edge_compiled


class _FakeResponse:
    def __init__(self, value: dict) -> None:
        self.value = value

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self.value, ensure_ascii=False).encode("utf-8")


def _completion(
    content: str,
    *,
    reasoning_content: str = "",
    finish_reason: str = "stop",
    tokens: int = 10,
) -> _FakeResponse:
    return _FakeResponse(
        {
            "choices": [
                {
                    "finish_reason": finish_reason,
                    "message": {
                        "content": content,
                        "reasoning_content": reasoning_content,
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": tokens,
                "total_tokens": tokens + 3,
            },
        }
    )


def check_empty_caption_response_retries_without_thinking() -> None:
    with patch(
        "markdown_edit.urllib.request.urlopen",
        side_effect=[
            _completion("", reasoning_content="内部思考", finish_reason="length"),
            _completion("@C0001 完整字幕/"),
        ],
    ) as mocked:
        raw, trace = call_markdown_model(
            "https://example.invalid/v1",
            api_key="test-key",
            model="deepseek-v4-flash",
            system_prompt="只插入斜杠",
            source_text="@C0001 完整字幕",
            timeout=1,
            reasoning_effort="disabled",
            stage="字幕断句",
            empty_retries=1,
        )
    assert raw == "@C0001 完整字幕/", raw
    assert trace["attempt_count"] == 2, trace
    assert trace["empty_response_retries"] == 1, trace
    assert trace["request_attempts"][0]["finish_reason"] == "length", trace
    assert trace["usage"]["total_tokens"] == 26, trace
    for call in mocked.call_args_list:
        request = call.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        assert payload["thinking"] == {"type": "disabled"}, payload


def check_empty_response_error_identifies_stage() -> None:
    with patch(
        "markdown_edit.urllib.request.urlopen",
        side_effect=[
            _completion("", reasoning_content="第一次思考", finish_reason="length"),
            _completion("", finish_reason="stop"),
        ],
    ):
        try:
            call_markdown_model(
                "https://example.invalid/v1",
                api_key="test-key",
                model="deepseek-v4-flash",
                system_prompt="只插入斜杠",
                source_text="@C0001 完整字幕",
                timeout=1,
                reasoning_effort="disabled",
                stage="字幕断句",
                empty_retries=1,
            )
        except EmptyMarkedTranscriptError as exc:
            assert "字幕断句阶段" in str(exc), exc
            assert exc.trace["attempt_count"] == 2, exc.trace
            assert exc.trace["request_attempts"][0]["reasoning_content_length"] == 5
        else:
            raise AssertionError("连续空响应必须抛出带阶段信息的异常")


def _trace(stage: str, raw: str) -> dict:
    return {
        "stage": stage,
        "model": "test-model",
        "latency_ms": 10,
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 10,
            "total_tokens": 20,
        },
        "raw_response": raw,
        "finish_reason": "stop",
        "attempt_count": 1,
        "request_attempts": [
            {
                "attempt": 1,
                "thinking": stage.startswith("语义"),
                "reasoning_effort": "medium" if stage.startswith("语义") else "disabled",
                "finish_reason": "stop",
                "content_length": len(raw),
                "reasoning_content_length": 0,
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 10,
                    "total_tokens": 20,
                },
            }
        ],
        "empty_response_retries": 0,
    }


def _analysis_style() -> dict:
    return {
        "font_family": "Microsoft YaHei",
        "font_size": 42,
        "bold": True,
        "outline_enabled": False,
        "margin_x": 80,
    }


def check_semantic_format_failure_is_repaired_by_ai_then_executed() -> None:
    tokens = _tokens(["企", "微", "刷到", "客户", "刷到", "感兴趣"])
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    malformed = "@M0001 [-企=>企业-][-微=>微信-][-刷到-]客户刷到感兴趣"
    repaired = "@M0001 [企=>企业][微=>微信][-刷到-]客户刷到感兴趣"
    caption = "B2"
    responses = [
        (malformed, _trace("语义编辑", malformed)),
        (repaired, _trace("语义编辑格式修复", repaired)),
        (caption, _trace("字幕断句", caption)),
    ]
    with patch("llm_analysis.call_markdown_model", side_effect=responses) as mocked:
        result = analyze_transcript(
            tokens,
            base_url="https://example.invalid/v1",
            model="deepseek-v4-flash",
            api_key="test-key",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            protocol="anchored-markdown-v2",
            include_debug=True,
        )
    assert result["status"] == "ok", result
    assert mocked.call_count == 3, mocked.call_count
    assert result["api_calls"] == 3, result
    assert result["semantic_quality_status"] == "passed", result
    assert result["semantic_decisions"]["structure_repair_count"] == 1, result
    assert [row["display_text"] for row in result["captions"]] == [
        "企业微信",
        "客户刷到感兴趣",
    ], result
    deletion = result["delete_ranges"][0]
    assert deletion["source_text"] == "刷到", deletion
    assert deletion["verification"]["status"] == "model_decision", deletion
    corrected_tokens = [dict(row) for row in tokens]
    apply_high_confidence_corrections(corrected_tokens, result)
    assert corrected_tokens[0]["text"] == "企业", corrected_tokens
    assert corrected_tokens[1]["text"] == "微信", corrected_tokens
    assert corrected_tokens[0]["correction_confidence"] is None, corrected_tokens
    segment = TimingSegment(
        start=float(tokens[0]["start"]),
        end=float(tokens[-1]["end"]),
        text="".join(str(row["text"]) for row in tokens),
        tokens=tuple(tokens),
    )
    _, removed_ids = _ai_removal_segments([segment], result, "conservative")
    assert removed_ids == {str(tokens[2]["id"])}, (removed_ids, result)
    assert result["applied_delete_ranges"][0]["verification"]["status"] == "executed"
    assert result["applied_delete_ranges"][0]["verification"]["candidate_confidence"] is None


def check_semantic_warning_never_vetoes_exact_pro_deletion() -> None:
    pieces = list(
        "疫情疫情的到来让每个人都措不疫情的到来让每个人都措不及防"
    )
    tokens = _tokens(pieces, gaps={1: 0.92})
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    semantic = (
        "@M0001 [-疫情-][-疫情的到来让每个人都措不-]"
        "疫情的到来让每个人都措不及防"
    )
    responses = [
        (semantic, _trace("语义编辑", semantic)),
        ("B10", _trace("字幕断句", "B10")),
    ]
    with (
        patch("llm_analysis.call_markdown_model", side_effect=responses) as mocked,
        patch(
            "llm_analysis._lexical_protected_breaks",
            return_value=(set(), "test"),
        ),
        patch(
            "llm_analysis.detect_caption_sequence_risks",
            return_value={"actionable_issues": []},
        ),
    ):
        result = analyze_transcript(
            tokens,
            base_url="https://example.invalid/v1",
            model="deepseek-v4-flash",
            api_key="test-key",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            protocol="anchored-markdown-v2",
            include_debug=True,
        )
    assert result["status"] == "ok", result
    assert mocked.call_count == 2, mocked.call_count
    assert [row["source_text"] for row in result["delete_ranges"]] == [
        "疫情",
        "疫情的到来让每个人都措不",
    ], result
    assert result["validation"]["semantic_risk_repairs"] == 0, result
    assert not result["validation"]["semantic_risk_fallbacks"], result
    assert result["validation"]["rejected_risky_deletions"] == 0, result
    assert {
        row["code"] for row in result["validation"]["semantic_risk_warnings"]
    } == {"deletion_crosses_strong_pause"}, result
    assert [row["display_text"] for row in result["captions"]] == [
        "疫情的到来让每个人都",
        "措不及防",
    ], result
    assert [row["stage"] for row in result["debug_request"]["stages"][:2]] == [
        "Pro · 语义编辑",
        "Pro · 字幕断句",
    ], result


def check_cached_semantic_text_rebinds_to_current_token_ids() -> None:
    first_tokens = _tokens(["前", "错", "误", "正", "确", "后"])
    second_tokens = [dict(token) for token in first_tokens]
    for index, token in enumerate(second_tokens, start=1):
        token["id"] = f"u0002-w{index:04d}"
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    semantic = "@M0001 前[-错误-]正确后"
    with tempfile.TemporaryDirectory(prefix="ai-cutting-semantic-cache-") as tmp:
        with patch(
            "llm_analysis.call_markdown_model",
            side_effect=[
                (semantic, _trace("语义编辑", semantic)),
                ("NO_BREAK", _trace("字幕断句", "NO_BREAK")),
            ],
        ):
            first = analyze_transcript(
                first_tokens,
                base_url="https://example.invalid/v1",
                model="deepseek-v4-flash",
                api_key="test-key",
                timeout=1,
                cache_dir=tmp,
                layout=layout,
                style=style,
                width=1920,
                height=1080,
                fast_model="deepseek-v4-flash",
                reasoning_model="deepseek-v4-pro",
                protocol="anchored-markdown-v2",
                include_debug=True,
            )
        assert first["delete_ranges"][0]["token_ids"] == [
            "u0001-w0002",
            "u0001-w0003",
        ], first
        with patch(
            "llm_analysis.call_markdown_model",
            return_value=("NO_BREAK", _trace("字幕断句", "NO_BREAK")),
        ) as second_call:
            second = analyze_transcript(
                second_tokens,
                base_url="https://example.invalid/v1",
                model="deepseek-v4-flash",
                api_key="test-key",
                timeout=1,
                cache_dir=tmp,
                layout=layout,
                style=style,
                width=1920,
                height=1080,
                fast_model="deepseek-v4-flash",
                reasoning_model="deepseek-v4-pro",
                protocol="anchored-markdown-v2",
                include_debug=True,
            )
        assert second_call.call_count == 1, second_call.call_count
        assert second["delete_ranges"][0]["source_indices"] == [1, 2], second
        assert second["delete_ranges"][0]["source_text"] == "错误", second
        assert second["delete_ranges"][0]["token_ids"] == [
            "u0002-w0002",
            "u0002-w0003",
        ], second
        segment = TimingSegment(
            start=0.0,
            end=float(second_tokens[-1]["end"]),
            text="前错误正确后",
            tokens=tuple(second_tokens),
        )
        _, removed_ids = _ai_removal_segments([segment], second, "standard")
        assert removed_ids == {"u0002-w0002", "u0002-w0003"}, second


def check_delete_compiler_rejects_cross_run_token_ids() -> None:
    tokens = _tokens(["上", "了", "我", "们"])
    segment = TimingSegment(
        start=0.0,
        end=float(tokens[-1]["end"]),
        text="上了我们",
        tokens=tuple(tokens),
    )
    analysis = {
        "pipeline_version": "anchored-markdown-v2",
        "delete_ranges": [
            {
                "source_indices": [0, 1],
                "source_text": "上了",
                "token_ids": [tokens[2]["id"], tokens[3]["id"]],
                "type": "ai_deletion",
            }
        ],
    }
    removed, removed_ids = _ai_removal_segments([segment], analysis, "standard")
    assert removed == [], removed
    assert removed_ids == set(), removed_ids
    assert analysis["skipped_delete_ranges"][0]["skip_reason"] == "token_identity_mismatch"
    assert (
        analysis["skipped_delete_ranges"][0]["identity_error"]
        == "token_ids_do_not_match_source_indices"
    )


def check_caption_overflow_becomes_one_global_ai_repair() -> None:
    pieces = list("一二三四五六七八九十甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉")
    tokens = _tokens(pieces)
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    semantic = "@M0001 " + "".join(pieces)
    overflow = "B3\nB18"
    responses = [
        (semantic, _trace("语义编辑", semantic)),
        (overflow, _trace("字幕断句", overflow)),
    ]
    with (
        patch("llm_analysis.call_markdown_model", side_effect=responses) as mocked,
        patch(
            "caption_planner._call_json_with_retry",
            side_effect=_choose_batched_caption_candidates([
                ["一二三", "四五六七八九", "十甲乙丙丁戊"],
                ["己庚辛壬癸子", "丑寅卯辰巳午", "未申酉"],
            ]),
        ) as batched,
        patch(
            "llm_analysis._lexical_protected_breaks",
            return_value=(set(), "test"),
        ),
    ):
        result = analyze_transcript(
            tokens,
            base_url="https://example.invalid/v1",
            model="deepseek-v4-flash",
            api_key="test-key",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            protocol="anchored-markdown-v2",
            include_debug=True,
        )
    assert result["status"] == "ok", result
    assert mocked.call_count == 2, mocked.call_count
    batched.assert_called_once()
    assert result["api_calls"] == 3, result
    assert all(
        len(str(row["display_text"])) <= 11
        for row in result["captions"]
    ), result
    assert result["layout_decision"]["source"] == "anchored_markdown_ai_boundaries", result
    assert result["validation"]["local_boundary_repairs"] == 0, result
    assert result["validation"]["global_boundary_repairs"] == 0, result
    assert result["validation"]["batched_boundary_repairs"] >= 1, result
    assert result["validation"]["global_boundary_issue_count"] == 2, result
    assert result["decision_traces"][1].get("structure_repair_count", 0) == 0, result
    assert mocked.call_args_list[1].kwargs.get("model") == "deepseek-v4-flash"
    assert mocked.call_args_list[1].kwargs.get("reasoning_effort") == "disabled"
    repair_source = batched.call_args.kwargs["user_payload"]["source"]
    assert any(
        "R0002-split" in task["repair_ids"]
        for task in repair_source["tasks"]
    ), repair_source
    assert repair_source["full_transcript"], repair_source
    assert result["debug_request"]["stages"][2]["stage"].startswith(
        "Flash · 全片问题批量重选"
    )


def check_caption_rewrite_is_rejected_then_repaired_with_boundary_id() -> None:
    pieces = ["让", "AI", "彻底", "的", "搞懂", "你的", "业", "务"]
    tokens = _tokens(pieces)
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    semantic = "@M0001 " + "".join(pieces)
    rewritten_transcript = "让AI彻底搞懂你的业务"
    responses = [
        (semantic, _trace("语义编辑", semantic)),
        (rewritten_transcript, _trace("字幕断句", rewritten_transcript)),
        ("B5", _trace("字幕断句结构修复", "B5")),
    ]
    with patch("llm_analysis.call_markdown_model", side_effect=responses) as mocked:
        result = analyze_transcript(
            tokens,
            base_url="https://example.invalid/v1",
            model="deepseek-v4-flash",
            api_key="test-key",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            protocol="anchored-markdown-v2",
            include_debug=True,
        )
    assert result["status"] == "ok", result
    assert mocked.call_count == 3, mocked.call_count
    assert [row["display_text"] for row in result["captions"]] == [
        "让AI彻底的搞懂",
        "你的业务",
    ], result
    trace = result["decision_traces"][1]
    assert trace["structure_repair_count"] == 1, trace
    assert "只允许返回边界编号" in trace["structure_repair_reasons"][0], trace
    assert result["validation"]["boundary_source"] == "ai_global_validation_retry", result
    assert result["validation"]["local_boundary_repairs"] == 0, result


def check_dangling_caption_boundary_is_repaired_globally() -> None:
    pieces = ["让", "AI", "彻底", "的", "搞懂", "你的", "业务"]
    tokens = _tokens(pieces)
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    semantic = "@M0001 " + "".join(pieces)
    responses = [
        (semantic, _trace("语义编辑", semantic)),
        (
            '{"caption_ends":["B4"]}',
            _trace("Flash · 字幕断句", '{"caption_ends":["B4"]}'),
        ),
        (
            '{"caption_ends":["B4"]}',
            _trace("Flash · 字幕断句完整重试", '{"caption_ends":["B4"]}'),
        ),
    ]
    with (
        patch("llm_analysis.call_markdown_model", side_effect=responses) as mocked,
        patch(
            "caption_planner._call_json_with_retry",
            side_effect=_choose_batched_caption_candidates(
                [["让AI彻底的搞懂", "你的业务"]]
            ),
        ) as batched,
    ):
        result = analyze_transcript(
            tokens,
            base_url="https://example.invalid/v1",
            model="deepseek-v4-flash",
            api_key="test-key",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            protocol="anchored-markdown-v2",
            include_debug=True,
        )
    assert result["status"] == "ok", result
    assert mocked.call_count == 2, mocked.call_count
    batched.assert_called_once()
    assert [row["display_text"] for row in result["captions"]] == [
        "让AI彻底的搞懂",
        "你的业务",
    ], result
    repair_source = batched.call_args.kwargs["user_payload"]["source"]
    assert "dangling_function" in json.dumps(repair_source, ensure_ascii=False)
    assert "让AI彻底的" in json.dumps(repair_source, ensure_ascii=False)
    assert result["validation"]["local_boundary_repairs"] == 0, result
    assert result["validation"]["global_boundary_repairs"] == 0, result
    assert result["validation"]["batched_boundary_repairs"] == 1, result
    assert (
        result["validation"]["boundary_source"]
        == "ai_batched_validation_repair"
    ), result
    global_debug_stage = result["debug_request"]["stages"][2]
    assert global_debug_stage["stage"].startswith("Flash · 全片问题批量重选")
    assert "让AI彻底的" in global_debug_stage["user_message"]


def check_dependent_caption_head_is_rejected_with_nearby_vetoes() -> None:
    pieces = list("你的工厂你的服务告诉AI")
    tokens = _tokens(pieces)
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    semantic = "@M0001 " + "".join(pieces)
    responses = [
        (semantic, _trace("语义编辑", semantic)),
        ("B6", _trace("字幕断句", "B6")),
    ]
    with (
        patch("llm_analysis.call_markdown_model", side_effect=responses) as mocked,
        patch(
            "caption_planner._call_json_with_retry",
            side_effect=_choose_batched_caption_candidates(
                [["你的工厂", "你的服务告诉AI"]]
            ),
        ) as batched,
        patch(
            "llm_analysis._lexical_protected_breaks",
            return_value=(set(), "test"),
        ),
    ):
        result = analyze_transcript(
            tokens,
            base_url="https://example.invalid/v1",
            model="deepseek-v4-flash",
            api_key="test-key",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            protocol="anchored-markdown-v2",
            include_debug=True,
        )
    assert result["status"] == "ok", result
    assert [row["display_text"] for row in result["captions"]] == [
        "你的工厂",
        "你的服务告诉AI",
    ], result
    assert mocked.call_count == 2, mocked.call_count
    batched.assert_called_once()
    repair_source = json.dumps(
        batched.call_args.kwargs["user_payload"]["source"],
        ensure_ascii=False,
    )
    assert "你的工厂你的" in repair_source
    assert "服务告诉AI" in repair_source
    assert result["validation"]["local_boundary_repairs"] == 0, result
    assert result["validation"]["global_boundary_repairs"] == 0, result
    assert result["validation"]["batched_boundary_repairs"] == 1, result


def check_closed_de_word_is_not_rejected_by_deterministic_guard() -> None:
    pieces = ["这", "次", "调整", "的", "目的", "是", "帮助", "客户"]
    tokens = _tokens(pieces)
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    semantic = "@M0001 " + "".join(pieces)
    responses = [
        (semantic, _trace("语义编辑", semantic)),
        ("B5", _trace("字幕断句", "B5")),
    ]
    with patch("llm_analysis.call_markdown_model", side_effect=responses) as mocked:
        result = analyze_transcript(
            tokens,
            base_url="https://example.invalid/v1",
            model="deepseek-v4-flash",
            api_key="test-key",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            protocol="anchored-markdown-v2",
            include_debug=True,
        )
    assert result["status"] == "ok", result
    assert mocked.call_count == 2, mocked.call_count


    assert [row["display_text"] for row in result["captions"]] == [
        "这次调整的目的",
        "是帮助客户",
    ], result
    assert result["validation"]["local_boundary_repairs"] == 0, result


def _one_caption(tokens: list[dict]) -> list[dict]:
    text = "".join(str(token["text"]) for token in tokens)
    return [{
        "token_ids": [str(token["id"]) for token in tokens],
        "text": text,
        "display_text": text,
        "source_indices": [0, len(tokens) - 1],
        "width_px": 999.0,
    }]


def check_physical_candidates_survive_soft_semantic_risks() -> None:
    for text in (
        "所以我们自己的销售的方式也变了",
        "目前我们的AI加文案的板块的知识库的体系",
    ):
        tokens = _tokens(list(text))
        captions = _one_caption(tokens)
        issues = detect_caption_sequence_risks(
            tokens, captions, hard_width_px=374.0
        )["actionable_issues"]
        with (
            patch(
                "caption_planner._call_json_with_retry",
                side_effect=_choose_batched_caption_candidates(),
            ),
            patch(
                "llm_analysis._lexical_protected_breaks",
                return_value=(set(), "test"),
            ),
        ):
            result = repair_caption_sequence_batch(
                tokens,
                captions,
                issues,
                base_url="https://example.invalid/v1",
                api_key="test-key",
                model="deepseek-v4-flash",
                reasoning_model="deepseek-v4-pro",
                timeout=1,
                layout={"hard_width_px": 374.0},
            )
        diagnostics = result["diagnostics"]
        assert result["complete"], result
        assert diagnostics["original_candidate_count"] > 0, diagnostics
        assert diagnostics["physical_valid_candidate_count"] > 0, diagnostics
        assert result["repairs"], result
        repaired = apply_caption_sequence_repairs(
            tokens,
            captions,
            result,
            layout={"hard_width_px": 374.0},
            style=None,
            width=None,
            height=None,
        )
        assert all(len(row["display_text"]) <= 11 for row in repaired), repaired


def check_soft_risk_can_keep_current_plan() -> None:
    tokens = _tokens(["让", "AI", "彻底", "的", "搞懂", "你的", "业务"])
    captions = [
        {
            "token_ids": [row["id"] for row in tokens[:4]],
            "text": "让AI彻底的",
            "display_text": "让AI彻底的",
            "source_indices": [0, 3],
            "width_px": 100.0,
        },
        {
            "token_ids": [row["id"] for row in tokens[4:]],
            "text": "搞懂你的业务",
            "display_text": "搞懂你的业务",
            "source_indices": [4, 6],
            "width_px": 100.0,
        },
    ]
    issues = detect_caption_sequence_risks(tokens, captions)["actionable_issues"]

    def keep_current(*_args, **kwargs):
        task = kwargs["user_payload"]["source"]["tasks"][0]
        payload = {
            "version": CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
            "decisions": [{
                "repair_id": task["repair_id"],
                "choice_id": "KEEP_CURRENT",
                "confidence": 0.98,
                "reason": "连续播放时语义自然，当前断法可以保留",
            }],
        }
        return payload, {
            "attempt_count": 1,
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "raw_response": json.dumps(payload, ensure_ascii=False),
        }

    with patch("caption_planner._call_json_with_retry", side_effect=keep_current):
        result = repair_caption_sequence_batch(
            tokens,
            captions,
            issues,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            timeout=1,
        )
    assert result["complete"], result
    assert not result["repairs"], result
    assert result["rejections"][0]["choice_id"] == "KEEP_CURRENT", result


def check_flash_protocol_failure_escalates_only_unresolved_to_pro() -> None:
    caption_texts = [
        "甲乙丙丁戊己庚辛壬癸子丑",
        "中间内容一",
        "中间内容二",
        "中间内容三",
        "中间内容四",
        "中间内容五",
        "天地玄黄宇宙洪荒日月盈昃",
    ]
    tokens = _tokens(list("".join(caption_texts)))
    captions = []
    cursor = 0
    for text in caption_texts:
        end_i = cursor + len(text) - 1
        captions.append({
            "token_ids": [row["id"] for row in tokens[cursor : end_i + 1]],
            "text": text,
            "display_text": text,
            "source_indices": [cursor, end_i],
            "width_px": 999.0 if len(text) > 11 else 100.0,
        })
        cursor = end_i + 1
    issues = detect_caption_sequence_risks(tokens, captions)["actionable_issues"]
    seen_models: list[str] = []
    seen_task_counts: list[int] = []

    def choose_on_pro(*_args, **kwargs):
        seen_models.append(str(kwargs["model"]))
        tasks = kwargs["user_payload"]["source"]["tasks"]
        seen_task_counts.append(len(tasks))
        decisions = []
        if len(seen_models) == 1:
            task = tasks[0]
            decisions = [{
                "repair_id": task["repair_id"],
                "choice_id": task["candidates"][0]["choice_id"],
                "confidence": 0.99,
                "reason": "首个任务合法，另一个任务故意遗漏",
            }]
        elif kwargs["model"] == "deepseek-v4-pro":
            decisions = [{
                "repair_id": task["repair_id"],
                "choice_id": task["candidates"][0]["choice_id"],
                "confidence": 0.99,
                "reason": "Pro 从物理合法候选中完成疑难选择",
            } for task in tasks]
        payload = {
            "version": CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
            "decisions": decisions,
        }
        return payload, {
            "attempt_count": 1,
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "raw_response": json.dumps(payload, ensure_ascii=False),
            "model": kwargs["model"],
        }

    with (
        patch("caption_planner._call_json_with_retry", side_effect=choose_on_pro),
        patch("llm_analysis._lexical_protected_breaks", return_value=(set(), "test")),
    ):
        result = repair_caption_sequence_batch(
            tokens,
            captions,
            issues,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            timeout=1,
        )
    assert result["complete"], result
    assert seen_models == [
        "deepseek-v4-flash",
        "deepseek-v4-flash",
        "deepseek-v4-pro",
    ], seen_models
    assert seen_task_counts == [2, 1, 1], seen_task_counts
    assert result["diagnostics"]["flash_retry_count"] == 1, result
    assert result["diagnostics"]["pro_escalation_count"] == 1, result


def check_protected_phrase_can_break_before_or_after() -> None:
    tokens = _tokens(["这", "是", "一", "段", "不可", "拆", "词组", "演示"])
    with patch(
        "llm_analysis._lexical_protected_breaks",
        return_value=({4, 5}, "test"),
    ):
        candidates = _build_caption_sequence_choices(
            tokens,
            global_start_i=0,
            current_internal_ends=set(),
            forbidden_end_indices=set(),
            required_internal_ranges=[],
            limit=32,
        )
    assert candidates, candidates
    internal_end_sets = [
        {int(segment["end_i"]) for segment in candidate["segments"][:-1]}
        for candidate in candidates
    ]
    assert all(not ({4, 5} & ends) for ends in internal_end_sets), internal_end_sets
    assert any(3 in ends or 6 in ends for ends in internal_end_sets), internal_end_sets


def check_pro_protocol_failure_blocks_with_specific_error() -> None:
    tokens = _tokens(list("这是一个超过限制需要重新断开的字幕"))
    captions = _one_caption(tokens)
    issues = detect_caption_sequence_risks(tokens, captions)["actionable_issues"]

    def empty_decisions(*_args, **_kwargs):
        payload = {
            "version": CAPTION_SEQUENCE_BATCH_REPAIR_VERSION,
            "decisions": [],
        }
        return payload, {
            "attempt_count": 1,
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "raw_response": json.dumps(payload, ensure_ascii=False),
        }

    with (
        patch("caption_planner._call_json_with_retry", side_effect=empty_decisions),
        patch("llm_analysis._lexical_protected_breaks", return_value=(set(), "test")),
    ):
        result = repair_caption_sequence_batch(
            tokens,
            captions,
            issues,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            timeout=1,
        )
    assert not result["complete"], result
    assert result["failures"][0]["error_type"] == "pro_escalation_failure", result


def check_only_true_unbreakable_overflow_is_physical_failure() -> None:
    tokens = _tokens(["ABCDEFGHIJKL"])
    captions = _one_caption(tokens)
    issues = detect_caption_sequence_risks(tokens, captions)["actionable_issues"]
    result = repair_caption_sequence_batch(
        tokens,
        captions,
        issues,
        base_url="https://example.invalid/v1",
        api_key="test-key",
        model="deepseek-v4-flash",
        reasoning_model="deepseek-v4-pro",
        timeout=1,
    )
    assert not result["complete"], result
    failure = result["failures"][0]
    assert failure["error_type"] == "physical_path_unavailable", failure
    assert "单个不可拆单元" in failure["reason"], failure
    assert result["api_calls"] == 0, result


def check_final_caption_plan_cache_is_reused() -> None:
    tokens = _tokens(list("这是一个完整句子"))
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    semantic = "@M0001 " + "".join(token["text"] for token in tokens)
    responses = [
        (semantic, _trace("语义编辑", semantic)),
        (
            '{"caption_ends":["B4"]}',
            _trace("Flash · 字幕断句", '{"caption_ends":["B4"]}'),
        ),
    ]
    with tempfile.TemporaryDirectory() as temp_dir:
        with patch(
            "llm_analysis.call_markdown_model", side_effect=responses
        ) as mocked:
            first = analyze_transcript(
                tokens,
                base_url="https://example.invalid/v1",
                model="deepseek-v4-flash",
                api_key="test-key",
                timeout=1,
                layout=layout,
                style=style,
                width=1920,
                height=1080,
                fast_model="deepseek-v4-flash",
                reasoning_model="deepseek-v4-pro",
                protocol="anchored-markdown-v2",
                cache_dir=temp_dir,
            )
            second = analyze_transcript(
                tokens,
                base_url="https://example.invalid/v1",
                model="deepseek-v4-flash",
                api_key="test-key",
                timeout=1,
                layout=layout,
                style=style,
                width=1920,
                height=1080,
                fast_model="deepseek-v4-flash",
                reasoning_model="deepseek-v4-pro",
                protocol="anchored-markdown-v2",
                cache_dir=temp_dir,
            )
    assert first["status"] == "ok", first
    assert second["status"] == "ok", second
    assert mocked.call_count == 2, mocked.call_count
    assert second["validation"]["final_plan_cache_hit"] is True, second


def check_ten_minute_caption_only_uses_one_full_text_call() -> None:
    tokens = _tokens(["字"] * 900)
    for index, token in enumerate(tokens):
        token["start"] = round(index * (2 / 3), 3)
        token["end"] = round(token["start"] + 0.2, 3)
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    boundary_ids = json.dumps(
        {"caption_ends": [f"B{index}" for index in range(8, 900, 8)]},
        ensure_ascii=False,
    )
    with (
        patch(
            "llm_analysis.call_markdown_model",
            return_value=(boundary_ids, _trace("字幕断句", boundary_ids)),
        ) as mocked,
        patch(
            "llm_analysis._lexical_protected_breaks",
            return_value=(set(), "test"),
        ),
    ):
        result = plan_verified_captions(
            tokens,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            fast_model="deepseek-v4-flash",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
        )
    assert result["status"] == "ok", result
    assert mocked.call_count == 1, mocked.call_count
    covered_ids = [
        token_id
        for caption in result["captions"]
        for token_id in caption["token_ids"]
    ]
    assert covered_ids == [token["id"] for token in tokens], len(covered_ids)
    assert all(len(row["display_text"]) <= 11 for row in result["captions"]), result


def check_oversized_transcript_chunks_at_global_boundaries() -> None:
    tokens = _tokens(["字"] * 80)
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)

    def answer_chunk(*_args, **kwargs):
        source = str(kwargs.get("source_text") or "")
        owned = source.split("本块负责正文：", 1)[1].split(
            "\n只读后文", 1
        )[0]
        ids = re.findall(r"<(B\d+)(?:\||>)", owned)
        selected = ids[5::6]
        required = re.search(r"必须把 (B\d+) 作为本块最后", source)
        if required and (not selected or selected[-1] != required.group(1)):
            selected.append(required.group(1))
        raw = json.dumps({"caption_ends": selected}, ensure_ascii=False)
        return raw, _trace("Flash · 字幕断句（长文块）", raw)

    with (
        patch(
            "llm_analysis.CAPTION_SINGLE_REQUEST_MAX_CHARS",
            100,
        ),
        patch(
            "llm_analysis.CAPTION_CHUNK_TARGET_CHARS",
            320,
        ),
        patch(
            "llm_analysis.call_markdown_model",
            side_effect=answer_chunk,
        ) as mocked,
        patch(
            "llm_analysis._lexical_protected_breaks",
            return_value=(set(), "test"),
        ),
    ):
        result = plan_verified_captions(
            tokens,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
        )
    assert result["status"] == "ok", result
    assert result["validation"]["caption_chunk_count"] > 1, result
    assert mocked.call_count == result["validation"]["caption_chunk_count"], result
    covered_ids = [
        token_id
        for caption in result["captions"]
        for token_id in caption["token_ids"]
    ]
    assert covered_ids == [token["id"] for token in tokens], result
    assert all(len(row["display_text"]) <= 11 for row in result["captions"]), result


def check_caption_only_reflow_never_calls_semantic_model() -> None:
    tokens = _tokens(["你的", "工厂", "你的", "服务", "告诉", "AI"])
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    with (
        patch(
            "llm_analysis.call_markdown_model",
            return_value=(
                '{"caption_ends":["B2"]}',
                _trace("Flash · 字幕断句", '{"caption_ends":["B2"]}'),
            ),
        ) as mocked,
    ):
        result = plan_verified_captions(
            tokens,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
            include_debug=True,
        )
    assert result["status"] == "ok", result
    assert mocked.call_count == 1, mocked.call_count
    assert mocked.call_args.kwargs["stage"] == "Pro · 字幕断句"
    assert mocked.call_args.kwargs["model"] == "deepseek-v4-pro"
    assert result["semantic_decisions"]["api_calls"] == 0, result
    assert result["corrections"] == [], result
    assert result["delete_ranges"] == [], result
    assert [row["display_text"] for row in result["captions"]] == [
        "你的工厂",
        "你的服务告诉AI",
    ], result
    assert [
        row["stage"] for row in result["debug_request"]["stages"]
    ] == ["Pro · 字幕断句"], result


def check_caption_v1_does_not_repair_semantic_advisories_locally() -> None:
    tokens = _tokens(
        ["你的", "工厂", "你的", "服务", "告诉", "AI", "AI", "能直接用你的声音"]
    )
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    initial = '{"caption_ends":["B2","B4","B6","B7"]}'
    with patch(
        "llm_analysis.call_markdown_model",
        return_value=(initial, _trace("Flash · 字幕断句", initial)),
    ) as mocked:
        result = plan_verified_captions(
            tokens,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
            include_debug=True,
        )
    assert result["status"] == "ok", result
    assert mocked.call_count == 1, mocked.call_count
    assert [row["display_text"] for row in result["captions"]] == [
        "你的工厂",
        "你的服务",
        "告诉AI",
        "AI",
        "能直接用你的声音",
    ], result
    assert result["validation"]["full_retry_count"] == 0, result
    assert result["validation"]["batched_boundary_repairs"] == 0, result
    assert result["validation"]["local_boundary_repairs"] == 0, result
    assert [
        row["stage"] for row in result["debug_request"]["stages"]
    ] == ["Pro · 字幕断句"], result


def check_caption_atomic_units_hide_unsafe_boundaries() -> None:
    unit_tokens = _tokens(["3", "秒", "钟", "直接", "跟你对话"])
    unit_breaks, _ = _lexical_protected_breaks(
        [str(token["text"]) for token in unit_tokens]
    )
    assert 0 in unit_breaks and 1 in unit_breaks, unit_breaks

    particle_tokens = _tokens(["重塑", "了", "他们的", "获客体系"])
    particle_breaks, _ = _lexical_protected_breaks(
        [str(token["text"]) for token in particle_tokens]
    )
    assert 0 in particle_breaks, particle_breaks

    adverb_tokens = _tokens(["亲", "自", "出镜"])
    adverb_breaks, _ = _lexical_protected_breaks(
        [str(token["text"]) for token in adverb_tokens]
    )
    assert 0 in adverb_breaks, adverb_breaks

    possessive_tokens = _tokens(["你的", "工厂", "你的", "服务"])
    possessive_breaks, _ = _lexical_protected_breaks(
        [str(token["text"]) for token in possessive_tokens]
    )
    assert 0 in possessive_breaks and 2 in possessive_breaks, possessive_breaks

    split_possessive_tokens = _tokens(["他们", "的", "获客体系"])
    split_possessive_breaks, _ = _lexical_protected_breaks(
        [str(token["text"]) for token in split_possessive_tokens]
    )
    assert 1 in split_possessive_breaks, split_possessive_breaks
    character_possessive_tokens = _tokens(["他", "们", "的", "获", "客", "体", "系"])
    character_possessive_breaks, _ = _lexical_protected_breaks(
        [str(token["text"]) for token in character_possessive_tokens]
    )
    assert 2 in character_possessive_breaks, character_possessive_breaks

    modal_tokens = _tokens(["被压制很多年", "呢"])
    modal_breaks, _ = _lexical_protected_breaks(
        [str(token["text"]) for token in modal_tokens]
    )
    assert 0 in modal_breaks, modal_breaks


def check_caption_v1_repairs_overflow_with_ai_additions() -> None:
    tokens = _tokens(list("这是前面的字幕AI已经完成行业测试马上结束"))
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    initial = '{"caption_ends":["B7","B19"]}'
    repaired = '{"R0002":"P001"}'
    with patch(
        "llm_analysis.call_markdown_model",
        side_effect=[
            (initial, _trace("Flash · 字幕断句", initial)),
            (repaired, _trace("Pro · 字幕11字补断点", repaired)),
        ],
    ) as mocked:
        result = plan_verified_captions(
            tokens,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
            include_debug=True,
        )
    assert result["status"] == "ok", result
    assert mocked.call_count == 2, mocked.call_count
    assert all(
        len(row["display_text"]) <= 11 for row in result["captions"]
    ), result
    assert result["validation"]["full_retry_count"] == 0, result
    assert result["validation"]["overflow_repair_count"] == 1, result
    assert result["validation"]["batched_boundary_repairs"] == 0, result
    repair_payload = json.loads(mocked.call_args_list[1].kwargs["source_text"])
    assert repair_payload["protocol"] == "caption-overflow-batch-v1", repair_payload
    assert [row["repair_id"] for row in repair_payload["repair_tasks"]] == [
        "R0002"
    ], repair_payload
    assert all(
        len(caption) <= 11
        for choice in repair_payload["repair_tasks"][0]["choices"]
        for caption in choice["captions"]
    ), repair_payload
    assert "完整原文" not in mocked.call_args_list[1].kwargs["source_text"]


def check_caption_v1_pixel_width_is_diagnostic_only() -> None:
    tokens = _tokens(list("一二三四五六七八九十"))
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    layout["hard_width_px"] = 1.0
    response = '{"caption_ends":[]}'
    with patch(
        "llm_analysis.call_markdown_model",
        return_value=(response, _trace("Pro · 字幕断句", response)),
    ) as mocked:
        result = plan_verified_captions(
            tokens,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
            include_debug=True,
        )
    assert result["status"] == "ok", result
    assert mocked.call_count == 1, mocked.call_count
    assert result["captions"][0]["width_px"] > 1.0, result
    assert result["validation"]["pixel_overflows"] == 0, result
    assert "真实像素" not in mocked.call_args.kwargs["source_text"]


def check_caption_v1_does_not_reject_by_global_boundary_count() -> None:
    tokens = _tokens(list("一二三四五六七八九十甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申"))
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    initial = '{"caption_ends":["B15"]}'
    additions = '{"R0001":"P001","R0002":"P001"}'
    with (
        patch(
            "llm_analysis.call_markdown_model",
            side_effect=[
                (initial, _trace("Pro · 字幕断句", initial)),
                (additions, _trace("Pro · 字幕11字补断点", additions)),
            ],
        ) as mocked,
        patch(
            "llm_analysis._lexical_protected_breaks",
            return_value=(set(), "test"),
        ),
    ):
        result = plan_verified_captions(
            tokens,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
            include_debug=True,
        )
    assert result["status"] == "ok", result
    assert mocked.call_count == 2, mocked.call_count
    assert result["validation"]["full_retry_count"] == 0, result
    assert result["validation"]["overflow_repair_count"] == 1, result
    assert all(len(row["display_text"]) <= 11 for row in result["captions"]), result
    repair_payload = json.loads(mocked.call_args_list[1].kwargs["source_text"])
    assert len(repair_payload["repair_tasks"]) == 2, repair_payload
    assert [row["repair_id"] for row in repair_payload["repair_tasks"]] == [
        "R0001",
        "R0002",
    ], repair_payload


def check_caption_v1_reports_missing_compact_repair_and_real_call_count() -> None:
    tokens = _tokens(list("一二三四五六七八九十甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申"))
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    initial = '{"caption_ends":["B15"]}'
    incomplete = '{"R0001":"P001"}'
    with (
        patch(
            "llm_analysis.call_markdown_model",
            side_effect=[
                (initial, _trace("Pro · 字幕断句", initial)),
                (incomplete, _trace("Pro · 字幕11字补断点", incomplete)),
            ],
        ) as mocked,
        patch(
            "llm_analysis._lexical_protected_breaks",
            return_value=(set(), "test"),
        ),
    ):
        result = plan_verified_captions(
            tokens,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
            include_debug=True,
        )
        assert result["status"] == "failed", result
        assert "字幕批量补断任务不完整" in result["reason"], result
        assert "R0002" in result["reason"], result
        assert result["validation"]["caption_request_count"] == 2, result
        assert any(
            "caption-overflow-batch-v1" in str(row.get("overflow_repair_source") or "")
            for row in result["decision_traces"]
        ), result
    assert mocked.call_count == 2, mocked.call_count


def check_caption_v1_verified_choices_cannot_leave_overlong_remainder() -> None:
    tokens = _tokens(list("企业AI入企其实是有一条很清晰的路径的"))
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    initial = '{"caption_ends":[]}'

    def choose_first_verified(*args, **kwargs):
        stage = str(kwargs.get("stage") or "")
        if "11字补断点" not in stage:
            return initial, _trace("Pro · 字幕断句", initial)
        source = json.loads(kwargs["source_text"])
        task = source["repair_tasks"][0]
        assert task["visible_characters"] > 11, task
        assert task["choices"], task
        assert all(
            len(caption) <= 11
            for choice in task["choices"]
            for caption in choice["captions"]
        ), task
        assert all(
            "其实是有一条很清晰的路径的" not in choice["captions"]
            for choice in task["choices"]
        ), task
        response = json.dumps(
            {task["repair_id"]: task["choices"][0]["choice_id"]},
            ensure_ascii=False,
        )
        return response, _trace("Pro · 字幕11字补断点", response)

    with patch(
        "llm_analysis.call_markdown_model",
        side_effect=choose_first_verified,
    ) as mocked:
        result = plan_verified_captions(
            tokens,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
            include_debug=True,
        )
    assert result["status"] == "ok", result
    assert mocked.call_count == 2, mocked.call_count
    assert all(len(row["display_text"]) <= 11 for row in result["captions"]), result


def check_caption_v1_retries_once_with_complete_replacement() -> None:
    tokens = _tokens(list("这是一段很长的口播字幕需要重新断句"))
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    invalid = '{"caption_ends":["B999"]}'
    repaired = '{"caption_ends":["B6","B12"]}'
    with (
        patch(
            "llm_analysis.call_markdown_model",
            side_effect=[
                (invalid, _trace("Flash · 字幕断句", invalid)),
                (repaired, _trace("Flash · 字幕断句完整重试", repaired)),
            ],
        ) as mocked,
        patch(
            "llm_analysis.repair_caption_sequence_batch",
            side_effect=AssertionError("旧候选修复链路不得被调用"),
        ),
        patch(
            "llm_analysis._lexical_protected_breaks",
            return_value=(set(), "test"),
        ),
    ):
        result = plan_verified_captions(
            tokens,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
            include_debug=True,
        )
    assert result["status"] == "ok", result
    assert result["caption_protocol"] == "caption-boundaries-v1", result
    assert mocked.call_count == 2, mocked.call_count
    assert result["validation"]["full_retry_count"] == 1, result
    assert all(
        len(row["display_text"]) <= 11 for row in result["captions"]
    ), result
    assert "完整原输入" in result["debug_request"]["stages"][-1]["user_message"]


def check_caption_v1_second_invalid_result_blocks() -> None:
    tokens = _tokens(list("这是一段很长的口播字幕需要重新断句"))
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    invalid = '{"caption_ends":["B999"]}'
    with (
        patch(
            "llm_analysis.call_markdown_model",
            side_effect=[
                (invalid, _trace("Flash · 字幕断句", invalid)),
                (invalid, _trace("Flash · 字幕断句完整重试", invalid)),
            ],
        ) as mocked,
        patch(
            "llm_analysis._lexical_protected_breaks",
            return_value=(set(), "test"),
        ),
    ):
        result = plan_verified_captions(
            tokens,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            fast_model="deepseek-v4-flash",
            reasoning_model="deepseek-v4-pro",
            timeout=1,
            layout=layout,
            style=style,
            width=1920,
            height=1080,
        )
    assert result["status"] == "failed", result
    assert result["quality_status"] == "blocked", result
    assert mocked.call_count == 2, mocked.call_count
    assert "完整重试后仍未通过" in result["reason"], result


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    check_pause_serialization()
    check_ai_occurrences_are_not_borrowed()
    check_separator_only_correction_preserves_original_tokens()
    check_exact_span_deletion_and_correction()
    check_invalid_line_is_isolated()
    check_anchor_relocation_is_lossless()
    check_caption_boundaries()
    check_boundary_id_protocol_is_immutable()
    check_caption_prompt_is_context_first_without_syntax_deadlock()
    check_semantic_prompt_keeps_last_successful_repeat()
    check_retained_dead_air_is_compressed_once()
    check_empty_caption_response_retries_without_thinking()
    check_empty_response_error_identifies_stage()
    check_delete_compiler_rejects_cross_run_token_ids()
    check_caption_v1_retries_once_with_complete_replacement()
    check_caption_v1_second_invalid_result_blocks()
    check_final_caption_plan_cache_is_reused()
    check_ten_minute_caption_only_uses_one_full_text_call()
    check_oversized_transcript_chunks_at_global_boundaries()
    check_caption_only_reflow_never_calls_semantic_model()
    check_caption_v1_does_not_repair_semantic_advisories_locally()
    check_caption_atomic_units_hide_unsafe_boundaries()
    check_caption_v1_repairs_overflow_with_ai_additions()
    check_caption_v1_pixel_width_is_diagnostic_only()
    check_caption_v1_does_not_reject_by_global_boundary_count()
    check_caption_v1_reports_missing_compact_repair_and_real_call_count()
    check_caption_v1_verified_choices_cannot_leave_overlong_remainder()
    print("Anchored Markdown edit checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

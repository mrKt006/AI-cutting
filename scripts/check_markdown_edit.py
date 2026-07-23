from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from markdown_edit import (  # noqa: E402
    EmptyMarkedTranscriptError,
    build_caption_boundary_source,
    build_markdown_lines,
    call_markdown_model,
    markdown_source,
    parse_caption_boundary_ids,
    parse_caption_markdown,
    parse_semantic_markdown,
)
from llm_analysis import (  # noqa: E402
    _lexical_protected_breaks,
    analyze_transcript,
    apply_high_confidence_corrections,
)
from main import _ai_removal_segments  # noqa: E402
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
        "让<B1>AI<B2>彻底<B3|0.4s>的<B4>搞懂<B5>你的<B6>业<B7>务"
    ), source
    parsed = parse_caption_boundary_ids("B3\nB7", boundary_map)
    assert not parsed["line_failures"], parsed
    assert parsed["caption_ends"] == [2, 6], parsed
    rewritten = parse_caption_boundary_ids("让AI彻底搞懂你的业务", boundary_map)
    assert rewritten["line_failures"], rewritten
    assert "只允许返回边界编号" in rewritten["line_failures"][0]["reason"], rewritten
    unknown = parse_caption_boundary_ids("B999", boundary_map)
    assert unknown["line_failures"], unknown
    assert "允许集合" in unknown["line_failures"][0]["reason"], unknown
    no_break = parse_caption_boundary_ids("NO_BREAK", boundary_map)
    assert not no_break["line_failures"] and not no_break["caption_ends"], no_break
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


def check_caption_overflow_is_returned_to_ai_not_locally_split() -> None:
    pieces = list("一二三四五六七八九十甲乙丙丁戊")
    tokens = _tokens(pieces)
    style = _analysis_style()
    layout = build_layout_capacity(style, 1920, 1080)
    semantic = "@M0001 " + "".join(pieces)
    overflow = "B3"
    repaired = "B3\nB9"
    responses = [
        (semantic, _trace("语义编辑", semantic)),
        (overflow, _trace("字幕断句", overflow)),
        (repaired, _trace("字幕断句结构修复", repaired)),
    ]
    with (
        patch("llm_analysis.call_markdown_model", side_effect=responses) as mocked,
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
    assert mocked.call_count == 3, mocked.call_count
    assert result["api_calls"] == 3, result
    assert [row["display_text"] for row in result["captions"]] == [
        "一二三",
        "四五六七八九",
        "十甲乙丙丁戊",
    ], result
    assert result["layout_decision"]["source"] == "anchored_markdown_ai_boundaries", result
    assert result["validation"]["local_boundary_repairs"] == 0, result
    assert result["decision_traces"][1]["structure_repair_count"] == 1, result
    assert mocked.call_args_list[1].kwargs.get("model") == "deepseek-v4-flash"
    assert mocked.call_args_list[1].kwargs.get("reasoning_effort") == "disabled"
    repair_source = str(mocked.call_args_list[2].kwargs.get("source_text") or "")
    assert "只返回需要新增的 B 编号" in repair_source, repair_source
    assert "[B4、B5、B6、B7、B8、B9、B10、B11、B12、B13、B14]" in repair_source, repair_source
    assert "语义最自然的编号" in repair_source, repair_source
    assert "禁止按字数平均切分" in repair_source, repair_source
    assert mocked.call_args_list[2].kwargs.get("reasoning_effort") == "medium"
    assert result["decision_traces"][1]["repair_mode"] == "additional_boundaries", result
    assert result["decision_traces"][1]["repair_additions"] == ["B9"], result
    assert result["decision_traces"][1]["repair_repeated_existing_ids"] == ["B3"], result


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
    assert (
        result["validation"]["boundary_source"]
        == "ai_selected_from_word_safe_candidates"
    ), result
    assert result["validation"]["local_boundary_repairs"] == 0, result


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    check_pause_serialization()
    check_ai_occurrences_are_not_borrowed()
    check_exact_span_deletion_and_correction()
    check_invalid_line_is_isolated()
    check_anchor_relocation_is_lossless()
    check_caption_boundaries()
    check_boundary_id_protocol_is_immutable()
    check_empty_caption_response_retries_without_thinking()
    check_empty_response_error_identifies_stage()
    check_semantic_format_failure_is_repaired_by_ai_then_executed()
    check_caption_overflow_is_returned_to_ai_not_locally_split()
    check_caption_rewrite_is_rejected_then_repaired_with_boundary_id()
    print("Anchored Markdown edit checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

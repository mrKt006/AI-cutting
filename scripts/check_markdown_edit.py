from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from markdown_edit import (  # noqa: E402
    EmptyMarkedTranscriptError,
    build_markdown_lines,
    call_markdown_model,
    markdown_source,
    parse_caption_markdown,
    parse_semantic_markdown,
)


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


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    check_pause_serialization()
    check_ai_occurrences_are_not_borrowed()
    check_exact_span_deletion_and_correction()
    check_invalid_line_is_isolated()
    check_anchor_relocation_is_lossless()
    check_caption_boundaries()
    check_empty_caption_response_retries_without_thinking()
    check_empty_response_error_identifies_stage()
    print("Anchored Markdown edit checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

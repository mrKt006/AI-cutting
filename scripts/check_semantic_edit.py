from __future__ import annotations

import sys
import json
import tempfile
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asr_provider import normalize_bigmodel_response, recognize_bigmodel_flash, transcribe_audio  # noqa: E402
from semantic_edit import (  # noqa: E402
    _same_pronunciation,
    analyze_semantic_edits,
    compile_semantic_decisions,
    detect_local_candidates,
    normalize_candidate_response,
)
from llm_analysis import analyze_transcript  # noqa: E402
from subtitle_layout import tokens_from_text  # noqa: E402


def main() -> int:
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

    tokens = tokens_from_text("每天每天几十个精准客资进来", 0.0, 3.0, prefix="semantic")
    local = detect_local_candidates(tokens)
    assert len(local) == 1
    assert local[0]["source_text"] == "每天"
    assert local[0]["source_indices"] == [0, 1]

    ai_payload = {
        "version": "semantic-edit-candidates-v1",
        "corrections": [],
        "deletions": [],
    }
    review_payload = {
        "version": "model-changed-wrapper-name",
        "reviews": [
            {
                "candidate_id": "d0001",
                "verdict": "approve",
                "confidence": 0.99,
                "reason": "前一遍是相邻完全重复",
                "preferred_take": "保留后一遍每天",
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
    responses = [
        (ai_payload, {"model": "flash", "usage": {}, "latency_ms": 1}),
        (invalid_review_payload, {"model": "flash", "usage": {}, "latency_ms": 1}),
        (review_payload, {"model": "flash", "usage": {}, "latency_ms": 1}),
    ]
    with patch("semantic_edit._call_json", side_effect=responses):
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
    assert result["validation"]["token_coverage"] == 1.0
    assert result["api_calls"] == 3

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
    caption_response = {
        "choices": [{"message": {"content": json.dumps({
            "version": "anchored-edit-plan-v1",
            "corrections": [],
            "deletions": [],
            "caption_ends": [last_retained_id],
        }, ensure_ascii=False)}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }
    with patch("semantic_edit._call_json", side_effect=responses), patch(
        "urllib.request.urlopen", return_value=FakeResponse(caption_response)
    ):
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
    assert full["pipeline_version"] == "semantic-edit-v1+caption-plan-v1"
    assert full["semantic_schema_version"] == "semantic-edit-decisions-v1"
    assert full["delete_ranges"][0]["source_text"] == "每天"
    assert full["captions"][-1]["token_ids"][-1] == last_retained_id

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
    assert compiled_protected["semantic_quality_status"] == "passed"
    assert len(compiled_protected["rejected_operations"]) == 1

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
            fallback = transcribe_audio(audio, appid="app", token="token")
        assert fallback["provider"] == "legacy_subtitle"
        assert "permission denied" in fallback["fallback_reason"]
        assert fallback["items"][0]["text"] == "好"
    print("Semantic edit checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from caption_planner import (  # noqa: E402
    apply_caption_sequence_repairs,
    repair_caption_sequence,
)
@dataclass(frozen=True)
class Case:
    case_id: str
    context_before: str
    target: str
    bad_left: str
    expected: tuple[str, ...]
    context_after: str
    category: str
    reason: str


CASES = (
    Case(
        "short_head",
        "你有没有发现",
        "今年有一批从来不敢出镜的老板",
        "今年",
        ("今年有一批", "从来不敢出镜的老板"),
        "生意反而做起来了",
        "forced_misread",
        "两字前片段没有建立可理解的信息框架",
    ),
    Case(
        "dangling_attribute",
        "你只需要提交产品信息",
        "你的工厂你的服务告诉AI",
        "你的工厂你的",
        ("你的工厂", "你的服务告诉AI"),
        "AI能直接使用你的声音",
        "dangling_function",
        "上一条以开放的“你的”结束",
    ),
    Case(
        "dangling_de",
        "第二步",
        "让AI彻底的搞懂你的业务",
        "让AI彻底的",
        ("让AI彻底的搞懂", "你的业务"),
        "第三步再批量生成视频",
        "dangling_function",
        "上一条以开放的“的”结束",
    ),
    Case(
        "parallel_locations",
        "每天批量发布",
        "每条视频左上角每条视频左下角",
        "每条视频左上角每条",
        ("每条视频左上角", "每条视频左下角"),
        "挂上你的企业微信",
        "forced_misread",
        "并列位置被错误地交叉分组",
    ),
)


def _token_end_for_text(tokens: list[dict[str, Any]], text: str) -> int:
    copied = ""
    for index, token in enumerate(tokens):
        copied += str(token.get("text") or "")
        if copied == text:
            return index
        if not text.startswith(copied):
            break
    raise ValueError(f"无法把文本映射到 token 边界：{text}")


def _caption(tokens: list[dict[str, Any]], start_i: int, end_i: int) -> dict[str, Any]:
    return {
        "display_text": "".join(
            str(token.get("text") or "") for token in tokens[start_i : end_i + 1]
        ),
        "source_indices": [start_i, end_i],
    }


def run_case(case: Case, settings: dict[str, Any]) -> dict[str, Any]:
    full_text = case.context_before + case.target + case.context_after
    token_duration = 6.0 / max(1, len(full_text))
    tokens = [
        {
            "id": f"{case.case_id}-w{index + 1:04d}",
            "text": character,
            "original_text": character,
            "start": round(index * token_duration, 3),
            "end": round((index + 1) * token_duration, 3),
        }
        for index, character in enumerate(full_text)
    ]
    before_end = _token_end_for_text(tokens, case.context_before)
    bad_left_end = _token_end_for_text(
        tokens,
        case.context_before + case.bad_left,
    )
    target_end = _token_end_for_text(
        tokens,
        case.context_before + case.target,
    )
    captions = [
        _caption(tokens, 0, before_end),
        _caption(tokens, before_end + 1, bad_left_end),
        _caption(tokens, bad_left_end + 1, target_end),
        _caption(tokens, target_end + 1, len(tokens) - 1),
    ]
    issue = {
        "type": "misplaced_boundary",
        "category": case.category,
        "caption_number": 2,
        "confidence": 1.0,
        "reason": case.reason,
        "boundary_end_i": bad_left_end,
        "left": captions[1]["display_text"],
        "right": captions[2]["display_text"],
    }
    repair = repair_caption_sequence(
        tokens,
        captions,
        [issue],
        base_url=str(settings.get("llm_base_url") or ""),
        api_key=str(settings.get("llm_api_key") or ""),
        model=str(settings.get("llm_fast_model") or "deepseek-v4-flash"),
        timeout=90.0,
        reasoning_effort="disabled",
    )
    repaired = apply_caption_sequence_repairs(
        tokens,
        captions,
        repair,
        layout={"hard_width_px": 5000},
        style=None,
        width=None,
        height=None,
    )
    target_segments = tuple(
        str(row.get("display_text") or "")
        for row in repaired[1:-1]
    )
    return {
        "case_id": case.case_id,
        "before": [captions[1]["display_text"], captions[2]["display_text"]],
        "expected": list(case.expected),
        "selected": list(target_segments),
        "exact": target_segments == case.expected,
        "api_calls": repair.get("api_calls"),
        "latency_ms": repair.get("latency_ms"),
        "usage": repair.get("usage"),
        "decision": (
            {
                "choice_id": repair["repairs"][0].get("choice_id"),
                "confidence": repair["repairs"][0].get("confidence"),
                "reason": repair["repairs"][0].get("reason"),
            }
            if repair.get("repairs")
            else None
        ),
        "failures": repair.get("failures") or [],
    }


def main() -> int:
    settings = json.loads(
        (ROOT / "web" / "settings.local.json").read_text(encoding="utf-8")
    )
    results = [run_case(case, settings) for case in CASES]
    report = {
        "schema": "local-caption-reselection-calibration-v1",
        "model": str(settings.get("llm_fast_model") or "deepseek-v4-flash"),
        "exact_count": sum(int(row["exact"]) for row in results),
        "case_count": len(results),
        "results": results,
    }
    output = Path(__file__).with_name("local_caption_reselection.latest.json")
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "exact_count": report["exact_count"],
                "case_count": report["case_count"],
                "latency_ms": [row["latency_ms"] for row in results],
                "output": str(output),
            },
            ensure_ascii=True,
        )
    )
    return 0 if report["exact_count"] == report["case_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from markdown_edit import CAPTION_MARKDOWN_PROMPT, call_markdown_model
from llm_analysis import (
    _caption_boundary_repair_source,
    _obvious_boundary_dependency_reason,
    _without_caption_boundary_ids,
)


@dataclass(frozen=True)
class Case:
    case_id: str
    source: str
    gold_left: str
    gold_right: str
    note: str
    context_before: str = ""
    context_after: str = ""
    delivery_hint: str = "无可靠停顿信息"

    @property
    def gold_boundary(self) -> int:
        return len(self.gold_left)


CASES = [
    Case(
        "T01",
        "今年有一批从来不敢出镜的老板",
        "今年有一批",
        "从来不敢出镜的老板",
        "前半句虽未说完对象，但语义骨架完整",
        context_before="你有没有发现",
        context_after="生意反而做起来了",
    ),
    Case(
        "T02",
        "你的工厂你的服务告诉AI",
        "你的工厂",
        "你的服务告诉AI",
        "不能切成“你的工厂你的 / 服务告诉AI”",
        context_before="你只需要把你自己的产品信息",
        context_after="AI能直接用你的声音",
        delivery_hint="“你的”后约0.4秒停顿；停顿可能落在短语内部，只是弱证据",
    ),
    Case(
        "T03",
        "播放量从来不是重点重点是客户",
        "播放量从来不是重点",
        "重点是客户",
        "两个“重点”承担转折对照，不能当重复",
        context_before="每天几十个精准客资进来",
        context_after="如果你也想搞清楚",
    ),
    Case(
        "T04",
        "让AI彻底的搞懂你的业务",
        "让AI彻底的搞懂",
        "你的业务",
        "保留原文中的“的”，只选择边界",
        context_before="第二步",
        context_after="第三步用AI批量产出精准获客视频",
    ),
    Case(
        "T05",
        "每条视频左上角每条视频左下角",
        "每条视频左上角",
        "每条视频左下角",
        "两个并列位置必须各自完整",
        context_before="每天批量发几十上百条",
        context_after="挂上你的企业微信",
    ),
]


COMMON_RULES = """你是中文口播字幕断句专家。
本测试只允许选择字幕边界，不得纠错、删词、增词、换序。
每个测试片段必须拆成恰好两条字幕，每条最多 11 个可见字符。
优先保证每条字幕单独出现时有可理解的语义骨架，并且前后连续播放时自然。
“可理解”不等于语法成分绝对完整：必要时可以把动作和较长对象分到相邻两条，
但不能留下“你的、这个、因为、如果”等明显悬空的半截，也不能为了字数均衡破坏自然表达。
全文上下文决定词语的真实关系；停顿只是弱证据，若停顿落在短语内部，语义优先。
并列项、转折双方、步骤和重新起句优先形成清晰边界。
重复的字不一定是口误；本阶段绝不删除任何字。
只输出要求的答案行，不要解释。"""


def _candidate_rows(case: Case) -> list[tuple[str, int, str]]:
    rows: list[tuple[str, int, str]] = []
    for boundary in range(1, len(case.source)):
        left = case.source[:boundary]
        right = case.source[boundary:]
        if len(left) <= 11 and len(right) <= 11:
            candidate_id = f"P{len(rows) + 1:02d}"
            rows.append((candidate_id, boundary, f"{left} / {right}"))
    return rows


def _build_boundary_id_prompt() -> str:
    blocks: list[str] = [
        "协议 A：字符之间有边界编号。为每个片段选择一个边界编号。",
        "返回格式严格为：T01=B05",
    ]
    for case in CASES:
        marked: list[str] = []
        for index, char in enumerate(case.source):
            marked.append(char)
            if index < len(case.source) - 1:
                marked.append(f"<B{index + 1:02d}>")
        blocks.append(
            f"\n{case.case_id}（每条<=11字）"
            f"\n前文：{case.context_before or '无'}"
            f"\n目标：{''.join(marked)}"
            f"\n后文：{case.context_after or '无'}"
            f"\n口播：{case.delivery_hint}"
        )
    return "\n".join(blocks)


def _build_candidate_prompt() -> tuple[str, dict[str, dict[str, int]]]:
    blocks: list[str] = [
        "协议 B：每个片段已穷举全部满足“两条字幕且每条<=11字”的切法。",
        "只选择读起来最自然、两边都最完整的方案编号。",
        "返回格式严格为：T01=P03",
    ]
    lookup: dict[str, dict[str, int]] = {}
    for case in CASES:
        rows = _candidate_rows(case)
        lookup[case.case_id] = {
            candidate_id: boundary for candidate_id, boundary, _ in rows
        }
        blocks.append(
            f"\n{case.case_id}"
            f"\n前文：{case.context_before or '无'}"
            f"\n目标原文：{case.source}"
            f"\n后文：{case.context_after or '无'}"
            f"\n口播：{case.delivery_hint}"
        )
        blocks.extend(f"{candidate_id}: {text}" for candidate_id, _, text in rows)
    return "\n".join(blocks), lookup


def _parse_answers(
    raw: str,
    *,
    protocol: str,
    candidate_lookup: dict[str, dict[str, int]] | None = None,
) -> tuple[dict[str, int], list[str]]:
    answers: dict[str, int] = {}
    errors: list[str] = []
    for case in CASES:
        match = re.search(
            rf"(?mi)^\s*{re.escape(case.case_id)}\s*[:=]\s*([BP]\d+)\s*$",
            raw,
        )
        if not match:
            errors.append(f"{case.case_id}: missing_or_invalid_answer")
            continue
        answer = match.group(1).upper()
        if protocol == "boundary_id":
            if not answer.startswith("B"):
                errors.append(f"{case.case_id}: expected_boundary_id_got_{answer}")
                continue
            boundary = int(answer[1:])
        else:
            options = (candidate_lookup or {}).get(case.case_id, {})
            if answer not in options:
                errors.append(f"{case.case_id}: unknown_candidate_{answer}")
                continue
            boundary = options[answer]
        if not 1 <= boundary < len(case.source):
            errors.append(f"{case.case_id}: boundary_out_of_range_{boundary}")
            continue
        answers[case.case_id] = boundary
    return answers, errors


def _score(answers: dict[str, int], errors: list[str]) -> dict[str, Any]:
    details: list[dict[str, Any]] = []
    exact_count = 0
    for case in CASES:
        predicted = answers.get(case.case_id)
        exact = predicted == case.gold_boundary
        exact_count += int(exact)
        details.append(
            {
                "case_id": case.case_id,
                "source": case.source,
                "gold": [case.gold_left, case.gold_right],
                "predicted": (
                    [case.source[:predicted], case.source[predicted:]]
                    if predicted is not None
                    else None
                ),
                "exact": exact,
                "note": case.note,
            }
        )
    return {
        "parse_success": not errors and len(answers) == len(CASES),
        "exact_count": exact_count,
        "case_count": len(CASES),
        "exact_rate": exact_count / len(CASES),
        "errors": errors,
        "details": details,
    }


def _run_one(
    *,
    settings: dict[str, Any],
    model: str,
    reasoning_effort: str,
    protocol: str,
    prompt: str,
    candidate_lookup: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    raw, trace = call_markdown_model(
        str(settings.get("llm_base_url") or ""),
        api_key=str(settings.get("llm_api_key") or ""),
        model=model,
        system_prompt=COMMON_RULES,
        source_text=prompt,
        timeout=600,
        reasoning_effort=reasoning_effort,
        stage=f"caption_protocol_ab_{protocol}",
        empty_retries=1,
    )
    answers, errors = _parse_answers(
        raw,
        protocol=protocol,
        candidate_lookup=candidate_lookup,
    )
    return {
        "model": model,
        "reasoning_effort": reasoning_effort,
        "protocol": protocol,
        "score": _score(answers, errors),
        "trace": {
            "latency_ms": trace.get("latency_ms"),
            "usage": trace.get("usage"),
            "attempt_count": trace.get("attempt_count"),
            "finish_reason": trace.get("finish_reason"),
        },
        "raw_response": raw,
    }


def _production_case_source(case: Case) -> str:
    pause_after = 6 if case.case_id == "T02" else -1
    marked: list[str] = []
    for index, char in enumerate(case.source, start=1):
        marked.append(char)
        if index >= len(case.source):
            continue
        suffix = "|0.4s" if index == pause_after else ""
        marked.append(f"<B{index}{suffix}>")
    return (
        "这是字幕断句校准题。前后文只用于消除歧义，不属于目标字幕；"
        "请只把【目标】恰好拆成两条，每条最多11个可见字符，并且只返回一个真实 B 编号。\n"
        f"前文：{case.context_before or '无'}\n"
        f"目标：{''.join(marked)}\n"
        f"后文：{case.context_after or '无'}\n"
        f"口播：{case.delivery_hint}"
    )


def _run_production_prompt(
    settings: dict[str, Any],
    *,
    repeats: int,
) -> dict[str, Any]:
    model = str(settings.get("llm_fast_model") or "deepseek-v4-flash")
    rounds: list[dict[str, Any]] = []
    for round_index in range(1, repeats + 1):
        details: list[dict[str, Any]] = []
        for case in CASES:
            source_text = _production_case_source(case)
            raw, trace = call_markdown_model(
                str(settings.get("llm_base_url") or ""),
                api_key=str(settings.get("llm_api_key") or ""),
                model=model,
                system_prompt=CAPTION_MARKDOWN_PROMPT,
                source_text=source_text,
                timeout=600,
                reasoning_effort="disabled",
                stage="production_caption_prompt_calibration",
                empty_retries=1,
            )
            ids = re.findall(r"(?m)^B([1-9]\d*)$", raw.strip())
            predicted = int(ids[0]) if len(ids) == 1 else None
            initial_predicted = predicted
            repaired = False
            repair_raw = ""
            calibration_tokens = [{"text": char} for char in case.source]
            dependency_reason = (
                _obvious_boundary_dependency_reason(
                    calibration_tokens,
                    predicted - 1,
                )
                if predicted is not None
                else ""
            )
            if predicted is not None and dependency_reason:
                nearby_invalid = [
                    f"B{candidate + 1}"
                    for candidate in range(
                        max(0, predicted - 1 - 4),
                        min(len(calibration_tokens) - 1, predicted - 1 + 5),
                    )
                    if _obvious_boundary_dependency_reason(
                        calibration_tokens,
                        candidate,
                    )
                ]
                error = (
                    f"B{predicted} 断开后结构不完整：{dependency_reason}；"
                    f"当前两条为“{case.source[:predicted]}｜{case.source[predicted:]}”；"
                    f"附近确定不可选边界为 [{'、'.join(nearby_invalid)}]"
                )
                repair_raw, repair_trace = call_markdown_model(
                    str(settings.get("llm_base_url") or ""),
                    api_key=str(settings.get("llm_api_key") or ""),
                    model=model,
                    system_prompt=CAPTION_MARKDOWN_PROMPT,
                    source_text=_caption_boundary_repair_source(
                        original_source=_without_caption_boundary_ids(
                            source_text,
                            set(nearby_invalid),
                        ),
                        previous_response=raw,
                        errors=[error],
                    ),
                    timeout=600,
                    reasoning_effort="disabled",
                    stage="production_caption_prompt_calibration_repair",
                    empty_retries=1,
                )
                repaired_ids = re.findall(
                    r"(?m)^B([1-9]\d*)$",
                    repair_raw.strip(),
                )
                predicted = int(repaired_ids[0]) if len(repaired_ids) == 1 else None
                repaired = True
                trace = {
                    **trace,
                    "latency_ms": int(trace.get("latency_ms") or 0)
                    + int(repair_trace.get("latency_ms") or 0),
                }
            details.append(
                {
                    "case_id": case.case_id,
                    "gold_boundary": case.gold_boundary,
                    "initial_predicted_boundary": initial_predicted,
                    "predicted_boundary": predicted,
                    "exact": predicted == case.gold_boundary,
                    "repaired": repaired,
                    "raw_response": raw,
                    "repair_raw_response": repair_raw,
                    "latency_ms": trace.get("latency_ms"),
                }
            )
        exact_count = sum(int(row["exact"]) for row in details)
        round_result = {
            "round": round_index,
            "exact_count": exact_count,
            "case_count": len(CASES),
            "details": details,
        }
        rounds.append(round_result)
        print(
            json.dumps(
                {
                    "event": "production_round_finished",
                    "round": round_index,
                    "exact_count": exact_count,
                    "case_count": len(CASES),
                },
                ensure_ascii=True,
            ),
            flush=True,
        )
    return {
        "schema": "production-caption-prompt-calibration-v1",
        "model": model,
        "repeats": repeats,
        "exact_count": sum(int(row["exact"]) for run in rounds for row in run["details"]),
        "decision_count": repeats * len(CASES),
        "rounds": rounds,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--production-repeats",
        type=int,
        default=0,
        help="Run only the real production caption prompt for N quick rounds.",
    )
    args = parser.parse_args()
    settings_path = ROOT / "web" / "settings.local.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    if args.production_repeats > 0:
        report = _run_production_prompt(
            settings,
            repeats=max(1, args.production_repeats),
        )
        output_path = Path(__file__).with_name(
            "caption_production_prompt.latest.json"
        )
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            json.dumps(
                {"event": "report_written", "path": str(output_path)},
                ensure_ascii=True,
            ),
            flush=True,
        )
        return 0
    fast_model = str(settings.get("llm_fast_model") or "deepseek-v4-flash")
    reasoning_model = str(
        settings.get("llm_reasoning_model") or "deepseek-v4-pro"
    )
    candidate_prompt, candidate_lookup = _build_candidate_prompt()
    boundary_prompt = _build_boundary_id_prompt()

    coverage_errors = []
    for case in CASES:
        boundaries = set(candidate_lookup.get(case.case_id, {}).values())
        if case.gold_boundary not in boundaries:
            coverage_errors.append(
                f"{case.case_id}: gold boundary {case.gold_boundary} missing"
            )
    if coverage_errors:
        raise RuntimeError("; ".join(coverage_errors))

    runs = []
    matrix = [
        (fast_model, "disabled", "boundary_id", boundary_prompt, None),
        (fast_model, "disabled", "candidate", candidate_prompt, candidate_lookup),
        (reasoning_model, "medium", "boundary_id", boundary_prompt, None),
        (
            reasoning_model,
            "medium",
            "candidate",
            candidate_prompt,
            candidate_lookup,
        ),
    ]
    for model, effort, protocol, prompt, lookup in matrix:
        print(
            json.dumps(
                {
                    "event": "starting",
                    "model": model,
                    "reasoning_effort": effort,
                    "protocol": protocol,
                },
                ensure_ascii=True,
            ),
            flush=True,
        )
        try:
            run = _run_one(
                settings=settings,
                model=model,
                reasoning_effort=effort,
                protocol=protocol,
                prompt=prompt,
                candidate_lookup=lookup,
            )
        except Exception as exc:
            run = {
                "model": model,
                "reasoning_effort": effort,
                "protocol": protocol,
                "error": f"{type(exc).__name__}: {exc}",
            }
        runs.append(run)
        print(
            json.dumps(
                {
                    "event": "finished",
                    "model": model,
                    "protocol": protocol,
                    "score": run.get("score"),
                    "error": run.get("error"),
                    "trace": run.get("trace"),
                },
                ensure_ascii=True,
            ),
            flush=True,
        )

    report = {
        "schema": "caption-protocol-ab-v2-contextual",
        "scope": (
            "Five user-approved calibration cases. This is not a release-quality "
            "accuracy estimate."
        ),
        "constraints": {
            "captions_per_case": 2,
            "max_visible_chars": 11,
            "candidate_gold_coverage": 1.0,
        },
        "runs": runs,
    }
    output_path = Path(__file__).with_name("caption_protocol_ab.latest.json")
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {"event": "report_written", "path": str(output_path)},
            ensure_ascii=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

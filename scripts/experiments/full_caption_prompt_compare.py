from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from llm_analysis import (
    _lexical_protected_breaks,
    _obvious_boundary_dependency_reason,
)
from caption_planner import plan_caption_windows
from markdown_edit import (
    CAPTION_MARKDOWN_PROMPT,
    build_caption_boundary_source,
    call_markdown_model,
    parse_caption_boundary_ids,
)


JOB = "20260723-162953-97db3b"
ITEM = "001"


def _baseline_prompt() -> str:
    result = subprocess.run(
        ["git", "show", "HEAD:src/markdown_edit.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    tree = ast.parse(result.stdout)
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id == "CAPTION_MARKDOWN_PROMPT"
                for target in node.targets
            )
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            return node.value.value
    raise RuntimeError("HEAD 中找不到 CAPTION_MARKDOWN_PROMPT")


def _retained_tokens() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    work = ROOT / "jobs" / JOB / "work" / ITEM
    asr = json.loads((work / "checkpoints" / "asr.json").read_text(encoding="utf-8"))
    analysis = json.loads(
        (work / "checkpoints" / "analysis.json").read_text(encoding="utf-8")
    )
    tokens = [
        dict(token)
        for segment in asr.get("segments") or []
        for token in segment.get("tokens") or []
    ]
    deleted_ids = {
        str(token_id)
        for row in analysis.get("delete_ranges") or []
        for token_id in row.get("token_ids") or []
    }
    replacements: dict[str, str] = {}
    for row in analysis.get("corrections") or []:
        token_ids = [str(value) for value in row.get("token_ids") or []]
        replacement_texts = row.get("replacement_token_texts") or []
        if replacement_texts and len(replacement_texts) == len(token_ids):
            replacements.update(
                {
                    token_id: str(text)
                    for token_id, text in zip(
                        token_ids,
                        replacement_texts,
                        strict=False,
                    )
                }
            )
    retained = []
    for token in tokens:
        token_id = str(token.get("id") or "")
        if token_id in deleted_ids:
            continue
        copied = dict(token)
        if token_id in replacements:
            copied["text"] = replacements[token_id]
        retained.append(copied)
    return retained, analysis


def _run_prompt(
    *,
    settings: dict[str, Any],
    prompt_name: str,
    prompt: str,
    source: str,
    boundary_map: dict[str, int],
    tokens: list[dict[str, Any]],
) -> dict[str, Any]:
    raw, trace = call_markdown_model(
        str(settings.get("llm_base_url") or ""),
        api_key=str(settings.get("llm_api_key") or ""),
        model=str(settings.get("llm_fast_model") or "deepseek-v4-flash"),
        system_prompt=prompt,
        source_text=(
            "以下是已经清理的完整口播。文字不可改写；"
            "只选择其中已有的 B 编号作为最终字幕边界：\n" + source
        ),
        timeout=600,
        reasoning_effort="disabled",
        stage=f"full_caption_compare_{prompt_name}",
        empty_retries=1,
    )
    parsed = parse_caption_boundary_ids(raw, boundary_map)
    failures = list(parsed.get("line_failures") or [])
    ends = [int(value) for value in parsed.get("caption_ends") or []]
    captions: list[str] = []
    start = 0
    for end in [*ends, len(tokens) - 1]:
        captions.append(
            "".join(str(token.get("text") or "") for token in tokens[start : end + 1])
        )
        start = end + 1
    return {
        "prompt": prompt_name,
        "raw_response": raw,
        "parse_failures": failures,
        "caption_count": len(captions),
        "over_11": [
            {"index": index, "text": text, "characters": len(text)}
            for index, text in enumerate(captions, start=1)
            if len(text) > 11
        ],
        "captions": captions,
        "latency_ms": trace.get("latency_ms"),
        "usage": trace.get("usage"),
    }


def _run_window_planner(
    *,
    settings: dict[str, Any],
    tokens: list[dict[str, Any]],
    layout: dict[str, Any],
    use_reasoning_model: bool = False,
) -> dict[str, Any]:
    model = str(
        settings.get(
            "llm_reasoning_model" if use_reasoning_model else "llm_fast_model"
        )
        or ("deepseek-v4-pro" if use_reasoning_model else "deepseek-v4-flash")
    )
    plan = plan_caption_windows(
        tokens,
        layout=layout,
        base_url=str(settings.get("llm_base_url") or ""),
        api_key=str(settings.get("llm_api_key") or ""),
        model=model,
        timeout=600,
        include_debug=True,
        reasoning_effort="medium" if use_reasoning_model else "disabled",
    )
    protected_breaks, _lexical_source = _lexical_protected_breaks(
        [str(token.get("text") or "") for token in tokens]
    )
    rejected_breaks: list[dict[str, Any]] = []
    accepted_ends: set[int] = set()
    for row in plan.get("allowed_breaks") or []:
        after_i = int(row.get("after_i"))
        if after_i >= len(tokens) - 1:
            continue
        reason = ""
        if after_i in protected_breaks:
            reason = "词语或业务词内部"
        else:
            reason = _obvious_boundary_dependency_reason(tokens, after_i)
        if reason:
            rejected_breaks.append(
                {
                    "after_i": after_i,
                    "boundary_id": f"B{after_i + 1}",
                    "reason": reason,
                }
            )
            continue
        accepted_ends.add(after_i)
    ends = sorted(accepted_ends)
    captions: list[str] = []
    start = 0
    for end in [*ends, len(tokens) - 1]:
        captions.append(
            "".join(str(token.get("text") or "") for token in tokens[start : end + 1])
        )
        start = end + 1
    return {
        "prompt": (
            "pro_window_segments_direct"
            if use_reasoning_model
            else "flash_window_segments_direct"
        ),
        "status": plan.get("status"),
        "reason": plan.get("reason"),
        "window_count": plan.get("window_count"),
        "api_calls": plan.get("api_calls"),
        "window_failures": plan.get("window_failures"),
        "rejected_breaks": rejected_breaks,
        "allowed_breaks": plan.get("allowed_breaks"),
        "caption_count": len(captions),
        "over_11": [
            {"index": index, "text": text, "characters": len(text)}
            for index, text in enumerate(captions, start=1)
            if len(text) > 11
        ],
        "captions": captions,
        "latency_ms": plan.get("latency_ms"),
        "usage": plan.get("usage"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-only", action="store_true")
    parser.add_argument("--window-pro", action="store_true")
    args = parser.parse_args()
    settings = json.loads(
        (ROOT / "web" / "settings.local.json").read_text(encoding="utf-8")
    )
    tokens, analysis = _retained_tokens()
    pieces = [str(token.get("text") or "") for token in tokens]
    protected, lexical_source = _lexical_protected_breaks(pieces)
    source, boundary_map = build_caption_boundary_source(
        tokens,
        pause_marker_ms=80,
        forbidden_after_indices=protected,
    )
    runs = []
    if not args.window_only:
        runs.extend(
            [
                _run_prompt(
                    settings=settings,
                    prompt_name="baseline_head",
                    prompt=_baseline_prompt(),
                    source=source,
                    boundary_map=boundary_map,
                    tokens=tokens,
                ),
                _run_prompt(
                    settings=settings,
                    prompt_name="working_tree_minimal",
                    prompt=CAPTION_MARKDOWN_PROMPT,
                    source=source,
                    boundary_map=boundary_map,
                    tokens=tokens,
                ),
            ]
        )
    runs.append(
        _run_window_planner(
            settings=settings,
            tokens=tokens,
            layout=analysis.get("layout_capacity") or {},
            use_reasoning_model=args.window_pro,
        )
    )
    report = {
        "schema": "full-caption-prompt-compare-v1",
        "job_id": JOB,
        "item": ITEM,
        "token_count": len(tokens),
        "lexical_source": lexical_source,
        "previous_caption_count": len(analysis.get("captions") or []),
        "runs": runs,
    }
    output = Path(__file__).with_name("full_caption_prompt_compare.latest.json")
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "event": "report_written",
                "path": str(output),
                "summary": [
                    {
                        "prompt": row["prompt"],
                        "caption_count": row["caption_count"],
                        "over_11": len(row["over_11"]),
                        "latency_ms": row["latency_ms"],
                    }
                    for row in runs
                ],
            },
            ensure_ascii=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from llm_analysis import plan_verified_captions  # noqa: E402
from ffmpeg_utils import video_size  # noqa: E402
from style_presets import get_style_preset  # noqa: E402
from subtitle_layout import build_layout_capacity  # noqa: E402
from web.app import STYLE_PRESETS_PATH, _load_settings, _project_media_path  # noqa: E402


OPEN_TAILS = (
    "不是",
    "是因为",
    "因为",
    "所以",
    "但是",
    "告诉",
    "能",
    "把",
    "将",
    "重塑了",
)


def _visible(text: str) -> int:
    return len("".join(str(text or "").split()))


def _load_case(job_id: str, item: str) -> tuple[list[dict[str, Any]], dict[str, Any], int, int]:
    project_path = ROOT / "jobs" / job_id / f"edit_project_{item}.json"
    project = json.loads(project_path.read_text(encoding="utf-8"))
    tokens = [
        dict(token)
        for sentence in project.get("sentences", [])
        if (
            isinstance(sentence, dict)
            and not sentence.get("remove_video")
            and not sentence.get("gap")
            and sentence.get("enabled", True)
        )
        for token in sentence.get("tokens", [])
    ]
    source = _project_media_path(project)
    if source is None:
        raise RuntimeError("project source media is unavailable")
    try:
        width, height = video_size(source)
    except RuntimeError:
        # This experiment only needs the canvas dimensions for font/layout
        # validation. Reuse the dimensions saved with the verified project when
        # the standalone shell cannot resolve the service's FFmpeg runtime.
        saved_capacity = (
            ((project.get("analysis") or {}).get("subtitle_layout") or {}).get(
                "layout_capacity"
            )
            or (project.get("analysis") or {}).get("layout_capacity")
            or {}
        )
        width = int(saved_capacity.get("width") or 0)
        height = int(saved_capacity.get("height") or 0)
        if width <= 0 or height <= 0:
            raise
    preset = get_style_preset(
        project.get("style_preset_id") or "default-white",
        STYLE_PRESETS_PATH,
    )
    style = dict(preset.get("subtitle") or {})
    return tokens, style, width, height


def _quality(captions: list[dict[str, Any]], tokens: list[dict[str, Any]]) -> dict[str, Any]:
    texts = [str(row.get("display_text") or "") for row in captions]
    risks: list[str] = []
    for index, text in enumerate(texts):
        if "AIAI" in text.upper():
            risks.append(f"{index + 1}:ascii_collision:{text}")
        if text.endswith(OPEN_TAILS):
            risks.append(f"{index + 1}:open_tail:{text}")
        if index + 1 < len(texts) and texts[index + 1][:1] in {"的", "地", "得"}:
            risks.append(f"{index + 1}:dependent_head:{text}|{texts[index + 1]}")
        if _visible(text) <= 2:
            source_indices = captions[index].get("source_indices") or []
            pause_before = 9999
            pause_after = 9999
            if source_indices:
                start_i = int(source_indices[0])
                end_i = int(source_indices[-1])
                if start_i > 0:
                    pause_before = max(
                        0,
                        round(
                            (
                                float(tokens[start_i].get("start") or 0)
                                - float(tokens[start_i - 1].get("end") or 0)
                            )
                            * 1000
                        ),
                    )
                if end_i + 1 < len(tokens):
                    pause_after = max(
                        0,
                        round(
                            (
                                float(tokens[end_i + 1].get("start") or 0)
                                - float(tokens[end_i].get("end") or 0)
                            )
                            * 1000
                        ),
                    )
            if min(pause_before, pause_after) < 350:
                risks.append(f"{index + 1}:short_fragment:{text}")
    joined = "|".join(texts)
    probes = {
        "factory_service": next(
            (text for text in texts if "工厂" in text or "服务" in text),
            "",
        ),
        "tell_ai": "|".join(
            text
            for text in texts
            if "告诉" in text or "AI" in text or "声音" in text
        ),
        "reshape_system": "|".join(
            text
            for text in texts
            if "重塑" in text or "获客体系" in text or "他们的" in text
        ),
        "not_because": "|".join(
            text for text in texts if "不是" in text or "因为" in text
        ),
        "joined": joined,
    }
    return {
        "caption_count": len(texts),
        "risk_count": len(risks),
        "risks": risks,
        "probes": probes,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--item", default="001")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--only",
        choices=("flash", "pro"),
        help="Run only one configured model; omit to compare both.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    settings = _load_settings()
    base_url = str(settings.get("llm_base_url") or "")
    api_key = str(settings.get("llm_api_key") or "")
    models = {
        "flash": str(settings.get("llm_fast_model") or "deepseek-v4-flash"),
        "pro": str(settings.get("llm_reasoning_model") or "deepseek-v4-pro"),
    }
    if not base_url or not api_key:
        raise RuntimeError("DeepSeek is not configured")
    tokens, style, width, height = _load_case(args.job_id, args.item)
    layout = build_layout_capacity(style, width, height)
    report: dict[str, Any] = {
        "job_id": args.job_id,
        "item": args.item,
        "token_count": len(tokens),
        "models": models,
        "runs": {},
    }
    selected_models = (
        {args.only: models[args.only]} if args.only else models
    )
    for label, model in selected_models.items():
        rows: list[dict[str, Any]] = []
        for run_index in range(1, args.runs + 1):
            started = time.perf_counter()
            result = plan_verified_captions(
                tokens,
                base_url=base_url,
                api_key=api_key,
                fast_model=model,
                timeout=180.0,
                cache_dir=None,
                layout=layout,
                style=style,
                width=width,
                height=height,
                include_debug=False,
            )
            elapsed = round(time.perf_counter() - started, 3)
            row = {
                "run": run_index,
                "status": result.get("status"),
                "reason": str(result.get("reason") or "")[:800],
                "elapsed_seconds": elapsed,
                "api_calls": int(result.get("api_calls") or 0),
            }
            if result.get("status") == "ok":
                row.update(_quality(list(result.get("captions") or []), tokens))
            rows.append(row)
            print(
                json.dumps(
                    {"model": label, **row, "probes": row.get("probes")},
                    ensure_ascii=False,
                ),
                flush=True,
            )
        successful = [row for row in rows if row.get("status") == "ok"]
        signatures = {
            str((row.get("probes") or {}).get("joined") or "")
            for row in successful
        }
        report["runs"][label] = {
            "items": rows,
            "success_rate": len(successful) / max(1, len(rows)),
            "stable_result_rate": (
                max(
                    (
                        sum(
                            1
                            for row in successful
                            if str((row.get("probes") or {}).get("joined") or "")
                            == signature
                        )
                        for signature in signatures
                    ),
                    default=0,
                )
                / max(1, len(successful))
            ),
            "median_seconds": (
                statistics.median(row["elapsed_seconds"] for row in successful)
                if successful
                else None
            ),
            "median_risk_count": (
                statistics.median(row["risk_count"] for row in successful)
                if successful
                else None
            ),
        }
    output = args.output or (
        ROOT / "evaluation" / "diagnostics" / "caption-root-cause-ab.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"report={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

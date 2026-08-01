from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from llm_analysis import plan_verified_captions  # noqa: E402
from markdown_edit import CAPTION_MARKDOWN_PROMPT  # noqa: E402
from web.app import _load_ai_lab_source, _load_settings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run only the production Flash caption-boundary stage for an existing job."
    )
    parser.add_argument("job_id")
    parser.add_argument("--item", default="001")
    args = parser.parse_args()

    source = _load_ai_lab_source(args.job_id, args.item)
    settings = _load_settings()
    result = plan_verified_captions(
        source["tokens"],
        base_url=str(settings.get("llm_base_url") or ""),
        api_key=str(settings.get("llm_api_key") or ""),
        fast_model=str(settings.get("llm_fast_model") or "deepseek-v4-flash"),
        timeout=float(settings.get("llm_timeout") or 120.0),
        cache_dir=None,
        layout=source["capacity"],
        style=source["subtitle_style"],
        width=source["width"],
        height=source["height"],
        prompt_override=CAPTION_MARKDOWN_PROMPT,
        include_debug=True,
    )
    validation = result.get("validation") or {}
    traces = [
        {
            "stage": row.get("stage"),
            "model": row.get("model"),
            "latency_ms": row.get("latency_ms"),
            "usage": row.get("usage"),
            "raw_response": row.get("raw_response"),
        }
        for row in result.get("decision_traces") or []
        if str(row.get("model") or "").strip()
    ]
    print(
        json.dumps(
            {
                "status": result.get("status"),
                "reason": result.get("reason"),
                "protocol": result.get("caption_protocol"),
                "caption_count": len(result.get("captions") or []),
                "request_count": validation.get("caption_request_count"),
                "full_retry_count": validation.get("full_retry_count"),
                "character_overflows": validation.get("character_overflows"),
                "pixel_overflows": validation.get("pixel_overflows"),
                "protocol_normalization": validation.get(
                    "protocol_normalization"
                ),
                "traces": traces,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if result.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from llm_analysis import analyze_transcript  # noqa: E402
from safe_json import write_json_file  # noqa: E402
from web.app import JOBS_DIR, LLM_CACHE_DIR, _load_ai_lab_source, _load_settings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the anchored edit-plan experiment on an existing job item.")
    parser.add_argument("job_id")
    parser.add_argument("--item", default="001")
    args = parser.parse_args()

    source = _load_ai_lab_source(args.job_id, args.item)
    settings = _load_settings()
    result = analyze_transcript(
        source["tokens"],
        base_url=str(settings.get("llm_base_url") or ""),
        model=str(settings.get("llm_model") or ""),
        api_key=str(settings.get("llm_api_key") or ""),
        timeout=float(settings.get("llm_timeout") or 120.0),
        cache_dir=LLM_CACHE_DIR,
        layout=source["capacity"],
        style=source["subtitle_style"],
        width=source["width"],
        height=source["height"],
        include_debug=True,
    )
    output_path = JOBS_DIR / args.job_id / "work" / args.item / "anchored_edit_plan_experiment.json"
    write_json_file(output_path, result, ensure_ascii=True)
    summary = {
        "status": result.get("status"),
        "pipeline_version": result.get("pipeline_version"),
        "api_calls": result.get("api_calls"),
        "corrections": len(result.get("corrections", [])),
        "deletions": len(result.get("deletion_candidates", [])),
        "captions": len(result.get("captions", [])),
        "caption_coverage": (result.get("validation") or {}).get("caption_coverage"),
        "pixel_overflows": (result.get("validation") or {}).get("pixel_overflows"),
        "retry_errors": result.get("retry_errors", []),
        "output": str(output_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if result.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

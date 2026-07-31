from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cut_silence import Segment  # noqa: E402
from render_video import render_edited_video  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure the current single-output render against the former dual-output path."
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--subtitle", type=Path, required=True)
    parser.add_argument("--edit-plan", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("single", "dual"),
        default="single",
    )
    parser.add_argument(
        "--encoder",
        default="libx264",
        help="Use a fixed encoder for a fair before/after comparison.",
    )
    args = parser.parse_args()

    plan = json.loads(args.edit_plan.read_text(encoding="utf-8"))
    segments = [
        Segment(float(row["start"]), float(row["end"]))
        for row in plan.get("keep_segments", [])
    ]
    if not segments:
        raise SystemExit("edit plan has no keep_segments")

    with tempfile.TemporaryDirectory(prefix="ai-cutting-benchmark-") as tmp:
        root = Path(tmp)
        final = root / "final.mp4"
        clean = root / "clean.mp4" if args.mode == "dual" else None
        started = time.perf_counter()
        result = render_edited_video(
            args.video.resolve(),
            args.subtitle.resolve(),
            final,
            segments,
            profile="platform",
            clean_output=clean,
            preferred_encoder=args.encoder,
        )
        wall_seconds = time.perf_counter() - started
        payload = {
            "mode": args.mode,
            "source": str(args.video.resolve()),
            "source_segment_count": len(segments),
            "edited_duration_seconds": round(
                sum(segment.duration for segment in segments),
                3,
            ),
            "wall_seconds": round(wall_seconds, 3),
            "final_bytes": final.stat().st_size,
            "clean_bytes": clean.stat().st_size if clean is not None else 0,
            "render": result,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

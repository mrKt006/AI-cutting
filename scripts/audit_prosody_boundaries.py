from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from make_subtitle import TimingSegment  # noqa: E402
from prosody import extract_prosody_boundaries  # noqa: E402
from subtitle_layout import flatten_segment_tokens  # noqa: E402
from volc_asr import extract_wav  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit spoken prosody at every ASR token boundary")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--item", default="001")
    parser.add_argument("--find", default="")
    args = parser.parse_args()

    job_dir = ROOT / "jobs" / args.job_id
    job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    item = next(
        (
            row
            for row in (job.get("params", {}).get("items") or job.get("items") or [])
            if str(row.get("id") or "") == args.item
        ),
        None,
    )
    if not item:
        raise SystemExit(f"Item {args.item} not found in job {args.job_id}")
    work_dir = job_dir / "work" / args.item
    segments_data = json.loads((work_dir / "aligned_transcript_segments.json").read_text(encoding="utf-8"))
    segments = [
        TimingSegment(
            start=float(row.get("start") or 0.0),
            end=float(row.get("end") or 0.0),
            text=str(row.get("text") or ""),
            tokens=tuple(row.get("tokens") or []),
        )
        for row in segments_data
    ]
    tokens = flatten_segment_tokens(segments)
    wav_path = work_dir / "prosody_source.wav"
    if not wav_path.is_file():
        extract_wav(Path(str(item["video"])), wav_path)
    boundaries = extract_prosody_boundaries(tokens, wav_path)
    output = work_dir / "prosody_boundaries.json"
    output.write_text(
        json.dumps(
            {
                "version": 1,
                "source": str(item["video"]),
                "token_count": len(tokens),
                "boundary_count": len(boundaries),
                "boundaries": boundaries,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    query = str(args.find or "")
    if query:
        transcript = "".join(str(token.get("text") or "") for token in tokens)
        start = transcript.find(query)
        if start < 0:
            print(f"Query not found: {query}")
        else:
            first = max(0, start - 2)
            last = min(len(boundaries), start + len(query) + 2)
            _print_boundaries(boundaries[first:last])
    else:
        strongest = sorted(boundaries, key=lambda row: float(row["prosody_score"]), reverse=True)[:20]
        _print_boundaries(strongest)
    print(f"Wrote {output}")
    return 0


def _print_boundaries(boundaries: list[dict]) -> None:
    for row in boundaries:
        print(
            f"{row['boundary_id']} {row['left_text']}|{row['right_text']} "
            f"gap={row['gap_ms']}ms score={row['prosody_score']:.3f} "
            f"strength={row['prosody_strength']} "
            f"length={row['preboundary_lengthening_ratio']:.2f} "
            f"valley={row['energy_valley_db']:.1f}dB "
            f"pitch_reset={row['pitch_reset_semitones']:.1f}st"
        )


if __name__ == "__main__":
    raise SystemExit(main())

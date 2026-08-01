from __future__ import annotations

import argparse
import json
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

import av


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asr_provider import recheck_audio_span, transcribe_audio  # noqa: E402
from llm_analysis import analyze_transcript  # noqa: E402
from style_presets import get_style_preset  # noqa: E402
from subtitle_layout import build_layout_capacity  # noqa: E402


SETTINGS_PATH = ROOT / "web" / "settings.local.json"
PRESETS_PATH = ROOT / "web" / "style_presets.local.json"
OUTPUT_ROOT = ROOT / "evaluation" / "diagnostics" / "current_pipeline"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ASR + semantic editing + caption planning without rendering video")
    parser.add_argument("videos", nargs="+", help="Input video paths")
    parser.add_argument("--segments", action="append", default=[], help="Optional existing ASR JSON, matched by position")
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def video_metadata(path: Path) -> tuple[int, int, float]:
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        duration = float(container.duration or 0) / 1_000_000
        return int(video.width), int(video.height), duration


def extract_wav(source: Path, output: Path) -> None:
    with av.open(str(source)) as container, wave.open(str(output), "wb") as writer:
        audio = container.streams.audio[0]
        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        for frame in container.decode(audio):
            for converted in resampler.resample(frame):
                writer.writeframes(converted.to_ndarray().tobytes())
        for converted in resampler.resample(None):
            writer.writeframes(converted.to_ndarray().tobytes())


def flatten_tokens(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        token
        for segment in segments
        if isinstance(segment, dict)
        for token in segment.get("tokens", [])
        if isinstance(token, dict)
    ]


def compact_summary(video: Path, tokens: list[dict[str, Any]], analysis: dict[str, Any]) -> dict[str, Any]:
    semantic = analysis.get("semantic_decisions") if isinstance(analysis.get("semantic_decisions"), dict) else {}
    # Failed caption planning keeps the completed semantic result at the top
    # level. Preserve it in diagnostics instead of making a failed run look as
    # though no candidates or reviews were produced.
    if not semantic and any(key in analysis for key in ("candidates", "reviews", "verified_deletions")):
        semantic = analysis
    validation = analysis.get("validation") if isinstance(analysis.get("validation"), dict) else {}
    layout = analysis.get("layout_decision") if isinstance(analysis.get("layout_decision"), dict) else {}
    chunks = layout.get("chunks") if isinstance(layout.get("chunks"), list) else []
    local_repairs = [
        repair
        for chunk in chunks if isinstance(chunk, dict)
        for repair in chunk.get("validated_local_repairs", [])
        if isinstance(repair, dict)
    ]
    captions = [
        {
            "index": index,
            "source_indices": row.get("source_indices"),
            "text": row.get("display_text") or row.get("text") or "",
            "width_px": row.get("width_px"),
        }
        for index, row in enumerate(analysis.get("captions") or [], start=1)
        if isinstance(row, dict)
    ]
    return {
        "video": video.name,
        "status": analysis.get("status"),
        "reason": analysis.get("reason", ""),
        "token_count": len(tokens),
        "transcript": "".join(str(token.get("text") or "") for token in tokens),
        "models": analysis.get("models", {}),
        "usage": analysis.get("usage", {}),
        "api_calls": analysis.get("api_calls", 0),
        "latency_ms": analysis.get("latency_ms", 0),
        "prompt_version": analysis.get("prompt_version", ""),
        "caption_analysis": analysis.get("caption_analysis", {}),
        "captions": captions,
        "candidates": semantic.get("candidates", []),
        "reviews": semantic.get("reviews", []),
        "verified_deletions": semantic.get("verified_deletions", []),
        "rejected_operations": semantic.get("rejected_operations", []),
        "uncertain_operations": semantic.get("uncertain_operations", []),
        "window_failures": semantic.get("window_failures", []),
        "validation": validation,
        "local_caption_repairs": local_repairs,
    }


def main() -> int:
    args = parse_args()
    settings = read_json(SETTINGS_PATH)
    preset = get_style_preset("default-white", PRESETS_PATH)
    subtitle_style = dict(preset.get("subtitle") or {})
    for position, raw_video in enumerate(args.videos):
        video = Path(raw_video).resolve()
        width, height, duration = video_metadata(video)
        output_dir = OUTPUT_ROOT / video.stem
        cached_asr = output_dir / "asr_segments.json"
        supplied = Path(args.segments[position]).resolve() if position < len(args.segments) and args.segments[position] else None
        if supplied and supplied.is_file():
            segments = read_json(supplied)
            asr_source = str(supplied)
        elif cached_asr.is_file():
            segments = read_json(cached_asr)
            asr_source = str(cached_asr)
        else:
            with tempfile.TemporaryDirectory(prefix=f"audit-{video.stem}-") as temp_dir:
                audio = Path(temp_dir) / "audio.wav"
                extract_wav(video, audio)
                result = transcribe_audio(
                    audio,
                    appid=str(settings.get("volc_app_id") or ""),
                    token=str(settings.get("volc_access_token") or ""),
                    api_key=str(settings.get("volc_api_key") or ""),
                    mode=str(settings.get("volc_asr_mode") or "bigmodel_standard"),
                    resource_id=str(settings.get("volc_resource_id") or ""),
                    boosting_table_id=str(settings.get("volc_boosting_table_id") or ""),
                    boosting_table_name=str(settings.get("volc_boosting_table_name") or ""),
                    timeout=600,
                )
            segments = result["items"]
            asr_source = str(result.get("provider") or "")
            write_json(cached_asr, segments)
        if not isinstance(segments, list):
            raise RuntimeError(f"{video.name}: ASR segments must be a list")
        tokens = flatten_tokens(segments)
        capacity = build_layout_capacity(subtitle_style, width, height)
        print(f"RUN {video.name}: {duration:.1f}s, {len(tokens)} tokens, ASR={asr_source}", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"audit-semantic-{video.stem}-") as temp_dir:
            temporary_dir = Path(temp_dir)
            source_audio = temporary_dir / "source.wav"

            def audio_evidence(operation: dict[str, Any]) -> dict[str, Any] | None:
                source_indices = operation.get("source_indices") or []
                if len(source_indices) != 2:
                    return None
                start_i, end_i = int(source_indices[0]), int(source_indices[1])
                if start_i < 0 or end_i < start_i or end_i >= len(tokens):
                    return None
                if not source_audio.exists():
                    extract_wav(video, source_audio)
                return recheck_audio_span(
                    source_audio,
                    temporary_dir / f"correction-{start_i}-{end_i}.wav",
                    start_seconds=float(tokens[start_i].get("start", 0)),
                    end_seconds=float(tokens[end_i].get("end", 0)),
                    expected_text=str(operation.get("replacement") or ""),
                    appid=str(settings.get("volc_app_id") or ""),
                    token=str(settings.get("volc_access_token") or ""),
                    api_key=str(settings.get("volc_api_key") or ""),
                    mode=str(settings.get("volc_asr_mode") or "bigmodel_standard"),
                    resource_id=str(settings.get("volc_resource_id") or ""),
                    boosting_table_id=str(settings.get("volc_boosting_table_id") or ""),
                    boosting_table_name=str(settings.get("volc_boosting_table_name") or ""),
                    timeout=180,
                )

            analysis = analyze_transcript(
                tokens,
                base_url=str(settings.get("llm_base_url") or ""),
                model=str(settings.get("llm_fast_model") or "deepseek-v4-flash"),
                fast_model=str(settings.get("llm_fast_model") or "deepseek-v4-flash"),
                reasoning_model=str(settings.get("llm_reasoning_model") or "deepseek-v4-pro"),
                api_key=str(settings.get("llm_api_key") or ""),
                timeout=float(settings.get("llm_timeout") or 180),
                cache_dir=None,
                layout=capacity,
                style=subtitle_style,
                width=width,
                height=height,
                max_attempts=2,
                include_debug=True,
                business_terms=list(settings.get("business_terms") or []),
                audio_evidence_provider=audio_evidence,
            )
        write_json(output_dir / "analysis.json", analysis)
        summary = compact_summary(video, tokens, analysis)
        write_json(output_dir / "summary.json", summary)
        print(
            f"DONE {video.name}: status={analysis.get('status')} captions={len(summary['captions'])} "
            f"candidates={len(summary['candidates'])} verified={len(summary['verified_deletions'])} "
            f"local_repairs={len(summary['local_caption_repairs'])} calls={summary['api_calls']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

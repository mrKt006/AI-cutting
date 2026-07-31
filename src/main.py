from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path

from cut_silence import Segment, build_keep_segments, detect_silences
from asr_provider import DEFAULT_RESOURCE_ID, recheck_audio_span, transcribe_audio
from disfluency import detect_repeated_utterances
from ffmpeg_utils import media_duration, require_tool
from make_cover import make_cover
from llm_analysis import PROMPT_VERSION, analyze_transcript, apply_high_confidence_corrections
from prosody import extract_prosody_boundaries
from caption_planner import (
    CAPTION_SEQUENCE_REPAIR_VERSION,
)
from markdown_edit import (
    MARKDOWN_CAPTION_PROMPT_VERSION,
    MARKDOWN_PROTOCOL_VERSION,
    MARKDOWN_SEMANTIC_PROMPT_VERSION,
    MARKDOWN_TOKEN_BINDING_VERSION,
)
from semantic_compiler import compile_semantic_edits
from make_subtitle import TimingSegment, make_cues_from_segmented_timings, write_ass, write_srt
from render_video import output_video_size, render_edited_video
from safe_json import write_json_file
from style_presets import get_style_preset
from subtitle_layout import build_layout_capacity, flatten_segment_tokens, segment_tokens, tokens_from_text, wrap_title_text
from text_utils import read_text, strip_keyword_marks
from transcript_alignment import align_transcript_tokens
from volc_asr import extract_wav


LLM_CACHE_DIR = Path(__file__).resolve().parents[1] / "web" / ".cache" / "llm"
EDIT_PLAN_VERSION = 4
RETAINED_DEAD_AIR_THRESHOLD_SECONDS = 0.35
RETAINED_DEAD_AIR_TARGET_SECONDS = 0.16
RETAINED_DEAD_AIR_EDGE_GUARD_SECONDS = 0.08


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chinese vertical video auto-cut MVP")
    parser.add_argument("--video", default="input/video.mp4", help="input video path")
    parser.add_argument("--script", default="input/script.txt", help="input script path")
    parser.add_argument("--title", default=None, help="optional title text or title file path")
    parser.add_argument("--content-title", default=None, help="video content title text or file path")
    parser.add_argument("--cover-title", default=None, help="cover title text or file path")
    parser.add_argument("--output-dir", default="output", help="output directory")
    parser.add_argument("--output-basename", default=None, help="output file basename without extension")
    parser.add_argument("--noise", default="-30dB", help="silence threshold, e.g. -30dB")
    parser.add_argument("--min-silence", type=float, default=0.45, help="minimum silence duration in seconds")
    parser.add_argument("--padding", type=float, default=0.12, help="seconds kept around cut points")
    parser.add_argument(
        "--retained-pause-target",
        type=float,
        default=RETAINED_DEAD_AIR_TARGET_SECONDS,
        help="final duration retained for long pauses between spoken tokens",
    )
    parser.add_argument(
        "--subtitle-delay",
        type=float,
        default=-0.12,
        help="subtitle time offset in seconds; negative values show captions earlier",
    )
    parser.add_argument("--style-preset", default=None, help="subtitle/title style preset id")
    parser.add_argument("--style-presets-file", default=None, help="style preset JSON path")
    parser.add_argument("--subtitle-source", choices=["volcengine"], default="volcengine", help="subtitle text source")
    parser.add_argument("--volc-appid", default=None, help="Volcengine APP ID, or env VOLC_APP_ID")
    parser.add_argument("--volc-token", default=None, help="Volcengine Access Token, or env VOLC_ACCESS_TOKEN")
    parser.add_argument("--volc-api-key", default=None, help="Doubao Voice API Key, or env VOLC_API_KEY")
    parser.add_argument("--volc-words-per-line", type=int, default=15, help="Volc subtitle words_per_line parameter")
    parser.add_argument("--volc-max-lines", type=int, default=1, help="Volc subtitle max_lines parameter")
    parser.add_argument("--volc-timeout", type=float, default=600.0, help="max seconds to wait for Volcengine ASR")
    parser.add_argument(
        "--volc-asr-mode",
        choices=("bigmodel_standard", "bigmodel_flash", "legacy_subtitle"),
        default="bigmodel_standard",
    )
    parser.add_argument("--volc-resource-id", default=DEFAULT_RESOURCE_ID)
    parser.add_argument("--volc-boosting-table-id", default="")
    parser.add_argument("--volc-boosting-table-name", default="")
    parser.add_argument("--llm-enabled", action="store_true", help="analyze transcript with an OpenAI-compatible model")
    parser.add_argument("--llm-base-url", default=None, help="OpenAI-compatible API base URL")
    parser.add_argument("--llm-model", default=None, help="OpenAI-compatible model name")
    parser.add_argument("--llm-fast-model", default=None, help="fast semantic candidate/review model")
    parser.add_argument("--llm-reasoning-model", default=None, help="reasoning model for disputed semantic operations")
    parser.add_argument(
        "--llm-protocol",
        choices=("anchored-markdown-v2",),
        default="anchored-markdown-v2",
        help="current AI-facing edit protocol; legacy protocols are read-only",
    )
    parser.add_argument("--business-terms", default="", help="newline-separated protected business terms")
    parser.add_argument("--llm-timeout", type=float, default=120.0, help="LLM request timeout")
    parser.add_argument("--output-profile", choices=("platform", "master", "legacy"), default="platform")
    parser.add_argument("--auto-edit-mode", choices=["conservative", "standard", "aggressive"], default="standard", help="automatic AI editing strength")
    parser.add_argument("--export-subtitles", action="store_true", help="keep subtitle.ass and subtitle.srt in output")
    parser.add_argument("--export-asr-json", action="store_true", help="keep Volcengine segment JSON in output")
    parser.add_argument("--export-report", action="store_true", help="keep edit_report.json in output")
    parser.add_argument("--editor-work-dir", default=None, help="internal directory for visual editor source assets")
    parser.add_argument("--control-file", default=None, help="cooperative task control JSON path")
    parser.add_argument("--checkpoint-dir", default=None, help="persistent stage checkpoint directory")
    parser.add_argument("--no-cut", action="store_true", help="skip silence cutting")
    parser.add_argument("--detect-disfluency", action="store_true", help="report repeated utterance candidates without cutting them")
    return parser.parse_args()


class PauseRequested(RuntimeError):
    pass


class CancelRequested(RuntimeError):
    pass


def main() -> int:
    args = parse_args()
    video = Path(args.video)
    script_path = Path(args.script)
    output_dir = Path(args.output_dir)

    try:
        require_tool("ffmpeg")
        require_tool("ffprobe")
        _require_file(video, "video")
        script = read_text(script_path) if script_path.exists() else ""
        legacy_title = _resolve_title(args.title, script_path, script)
        content_title = _resolve_optional_text(args.content_title) or legacy_title
        cover_title = _resolve_optional_text(args.cover_title) or content_title
        output_basename = _safe_output_basename(args.output_basename or f"{cover_title}-{datetime.now():%Y%m%d}")
        style_preset = get_style_preset(args.style_preset, args.style_presets_file)
        subtitle_style = style_preset.get("subtitle", {})
        video_title_style = style_preset.get("video_title", {})
        cover_title_style = style_preset.get("cover_title", {})
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else None
        artifact_dir = checkpoint_dir / "artifacts" if checkpoint_dir else None
        if artifact_dir:
            artifact_dir.mkdir(parents=True, exist_ok=True)
        _stage_checkpoint(args, "validated")

        with tempfile.TemporaryDirectory(prefix="ai-cutting-") as tmp:
            original_duration = media_duration(video)
            width, height = output_video_size(video, args.output_profile)
            asr_checkpoint = _load_checkpoint(checkpoint_dir, "asr")
            if asr_checkpoint:
                raw_segments = _timing_segments_from_data(asr_checkpoint.get("segments"))
                raw_asr = asr_checkpoint.get("response") or {}
            else:
                raw_segments, raw_asr = _transcribe_cut_video_with_volcengine(
                    working_video=video,
                    tmp_dir=Path(tmp),
                    appid=args.volc_appid,
                    token=args.volc_token,
                    api_key=args.volc_api_key,
                    words_per_line=args.volc_words_per_line,
                    max_lines=args.volc_max_lines,
                    timeout=args.volc_timeout,
                    asr_mode=args.volc_asr_mode,
                    resource_id=args.volc_resource_id,
                    boosting_table_id=args.volc_boosting_table_id,
                    boosting_table_name=args.volc_boosting_table_name,
                    business_terms=[
                        line.strip()
                        for line in str(args.business_terms or "").splitlines()
                        if line.strip()
                    ],
                )
                _save_checkpoint(checkpoint_dir, "asr", {"segments": _timing_segments_data(raw_segments), "response": raw_asr})
            _stage_checkpoint(args, "asr")

            alignment_checkpoint = _load_checkpoint(checkpoint_dir, "alignment")
            if alignment_checkpoint:
                aligned_segments = _timing_segments_from_data(alignment_checkpoint.get("segments"))
                transcript_alignment = alignment_checkpoint.get("report") or {}
            else:
                aligned_segments, transcript_alignment = _align_segments_to_script(raw_segments, script)
                _save_checkpoint(
                    checkpoint_dir,
                    "alignment",
                    {"segments": _timing_segments_data(aligned_segments), "report": transcript_alignment},
                )
            _stage_checkpoint(args, "alignment")

            analysis = _load_checkpoint(checkpoint_dir, "analysis")
            if args.llm_fast_model:
                expected_analysis_prompt = (
                    f"{MARKDOWN_SEMANTIC_PROMPT_VERSION}+"
                    f"{MARKDOWN_CAPTION_PROMPT_VERSION}+"
                    f"{CAPTION_SEQUENCE_REPAIR_VERSION}+"
                    f"{MARKDOWN_TOKEN_BINDING_VERSION}"
                )
            else:
                expected_analysis_prompt = PROMPT_VERSION
            analysis_stale = bool(
                args.llm_enabled
                and analysis
                and analysis.get("prompt_version") != expected_analysis_prompt
            )
            if analysis_stale:
                analysis = {}
                _invalidate_analysis_dependents(checkpoint_dir, artifact_dir)
            if not analysis:
                analysis = _run_transcript_analysis(
                    aligned_segments,
                    args,
                    subtitle_style,
                    width,
                    height,
                    source_video=video,
                    temporary_dir=Path(tmp),
                )
                _save_checkpoint(checkpoint_dir, "analysis", analysis)
            analysis["transcript_alignment_status"] = transcript_alignment.get("status")
            _stage_checkpoint(args, "analysis")
            edit_plan_signature = _edit_plan_signature(
                aligned_segments,
                analysis,
                args,
                original_duration,
            )
            edit_checkpoint = _load_checkpoint(checkpoint_dir, "edit_plan")
            edit_checkpoint_valid = bool(
                edit_checkpoint
                and int(edit_checkpoint.get("version") or 0) == EDIT_PLAN_VERSION
                and str(edit_checkpoint.get("signature") or "") == edit_plan_signature
            )
            force_output_refresh = not edit_checkpoint_valid
            if edit_checkpoint and not edit_checkpoint_valid:
                _invalidate_edit_plan_dependents(checkpoint_dir, artifact_dir)
                edit_checkpoint = {}
            cached_keep_segments = _segments_from_data(edit_checkpoint.get("keep_segments"))
            if edit_checkpoint and cached_keep_segments:
                keep_segments = cached_keep_segments
                removed_segments = _segments_from_data(edit_checkpoint.get("removed_segments"))
                removed_token_ids = {str(item) for item in edit_checkpoint.get("removed_token_ids", [])}
                analysis["applied_delete_ranges"] = edit_checkpoint.get("applied_delete_ranges", [])
                analysis["skipped_delete_ranges"] = edit_checkpoint.get("skipped_delete_ranges", [])
                analysis["compiled_pause_segments"] = edit_checkpoint.get("compiled_pause_segments", [])
            else:
                ai_removed, removed_token_ids = _ai_removal_segments(aligned_segments, analysis, args.auto_edit_mode)
                if args.no_cut:
                    removed_segments = []
                    keep_segments = [Segment(0.0, original_duration)]
                    analysis["compiled_pause_segments"] = []
                else:
                    retained_pause_target = max(
                        0.10,
                        min(0.20, float(args.retained_pause_target)),
                    )
                    token_gap_removed, compiled_pause_segments = _retained_dead_air_segments(
                        aligned_segments,
                        removed_token_ids,
                        duration=original_duration,
                        target=retained_pause_target,
                        edge_guard=retained_pause_target / 2.0,
                    )
                    analysis["compiled_pause_segments"] = compiled_pause_segments
                    silences = detect_silences(
                        video,
                        args.noise,
                        max(args.min_silence, RETAINED_DEAD_AIR_THRESHOLD_SECONDS),
                    )
                    _, silence_removed = build_keep_segments(
                        original_duration,
                        silences,
                        retained_pause_target / 2.0,
                    )
                    silence_removed = _protect_speech_from_silence(silence_removed, aligned_segments, removed_token_ids)
                    removed_segments = _merge_removed_segments(
                        [*silence_removed, *token_gap_removed, *ai_removed],
                        original_duration,
                    )
                    keep_segments = _keep_from_removed(original_duration, removed_segments)
                _save_checkpoint(
                    checkpoint_dir,
                    "edit_plan",
                    {
                        "version": EDIT_PLAN_VERSION,
                        "signature": edit_plan_signature,
                        "keep_segments": [_segment_dict(item) for item in keep_segments],
                        "removed_segments": [_segment_dict(item) for item in removed_segments],
                        "removed_token_ids": sorted(removed_token_ids),
                        "applied_delete_ranges": analysis.get("applied_delete_ranges", []),
                        "skipped_delete_ranges": analysis.get("skipped_delete_ranges", []),
                        "compiled_delete_segments": analysis.get("compiled_delete_segments", []),
                        "compiled_pause_segments": analysis.get("compiled_pause_segments", []),
                    },
                )
            _stage_checkpoint(args, "edit_plan")
            output_duration = sum(segment.duration for segment in keep_segments)
            _stage_checkpoint(args, "video_cut")
            _save_checkpoint(
                checkpoint_dir,
                "media",
                {
                    "original_duration": round(original_duration, 3),
                    "output_duration": round(output_duration, 3),
                    "width": width,
                    "height": height,
                },
            )
            title_checkpoint = _load_checkpoint(checkpoint_dir, "titles")
            if title_checkpoint:
                content_title_analysis = title_checkpoint.get("content_analysis") or {}
                cover_title_analysis = title_checkpoint.get("cover_analysis") or {}
                video_title_text = str(title_checkpoint.get("video_text") or content_title)
                cover_title_text = str(title_checkpoint.get("cover_text") or cover_title)
                video_title_layout = title_checkpoint.get("video_layout") or {}
                cover_title_layout = title_checkpoint.get("cover_layout") or {}
            else:
                content_title_analysis = _analyze_title(content_title, args, prefix="content-title")
                cover_title_analysis = (
                    content_title_analysis
                    if cover_title == content_title
                    else _analyze_title(cover_title, args, prefix="cover-title")
                )
                video_title_text, video_title_layout = _intelligent_title(
                    content_title, video_title_style, width, height, content_title_analysis, args
                )
                cover_title_text, cover_title_layout = _intelligent_title(
                    cover_title, cover_title_style, width, height, cover_title_analysis, args
                )
                _save_checkpoint(
                    checkpoint_dir,
                    "titles",
                    {
                        "content_analysis": content_title_analysis,
                        "cover_analysis": cover_title_analysis,
                        "video_text": video_title_text,
                        "cover_text": cover_title_text,
                        "video_layout": video_title_layout,
                        "cover_layout": cover_title_layout,
                    },
                )
            _stage_checkpoint(args, "title_layout")
            subtitle_duration = max(0.2, output_duration - 0.08)
            subtitle_checkpoint = _load_checkpoint(checkpoint_dir, "subtitle_layout")
            if subtitle_checkpoint:
                external_segments = _timing_segments_from_data(subtitle_checkpoint.get("segments"))
                analysis["layout_decision"] = subtitle_checkpoint.get("layout_decision", {})
            else:
                external_segments = _map_retained_tokens_to_cut_timeline(aligned_segments, keep_segments, removed_token_ids)
                external_segments = _intelligent_segments(
                    external_segments,
                    subtitle_style,
                    width,
                    height,
                    analysis,
                    args,
                )
                _save_checkpoint(
                    checkpoint_dir,
                    "subtitle_layout",
                    {"segments": _timing_segments_data(external_segments), "layout_decision": analysis.get("layout_decision", {})},
                )
            _stage_checkpoint(args, "subtitle_layout")
            quality_gate = _build_automatic_quality_gate(analysis, external_segments)
            analysis["quality_gate"] = quality_gate
            if args.editor_work_dir:
                editor_work_dir = Path(args.editor_work_dir)
                editor_work_dir.mkdir(parents=True, exist_ok=True)
                _write_timing_segments(external_segments, editor_work_dir / "volcengine_segments.json")
                (editor_work_dir / "volcengine_response.json").write_text(
                    json.dumps(raw_asr, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                (editor_work_dir / "transcript_analysis.json").write_text(
                    json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                (editor_work_dir / "ai_decisions.json").write_text(
                    json.dumps(
                        {
                            "version": 3,
                            "caption_protocol": analysis.get(
                                "caption_protocol",
                                "caption-boundaries-v1",
                            ),
                            "caption_prompt_version": analysis.get(
                                "prompt_version",
                                "",
                            ),
                            "caption_boundary_ids": [
                                f"B{int(row.get('after_i')) + 1}"
                                for row in analysis.get("semantic_breaks", [])
                                if isinstance(row, dict)
                                and row.get("after_i") is not None
                            ],
                            "caption_validation": analysis.get(
                                "validation",
                                {},
                            ),
                            "caption_cache_hit": bool(
                                (analysis.get("validation") or {}).get(
                                    "final_plan_cache_hit"
                                )
                            ),
                            "caption_request_count": int(
                                (analysis.get("validation") or {}).get(
                                    "caption_request_count"
                                )
                                or 0
                            ),
                            "caption_full_retry_count": int(
                                (analysis.get("validation") or {}).get(
                                    "full_retry_count"
                                )
                                or 0
                            ),
                            "semantic_edit": analysis.get("semantic_decisions", {}),
                            "correction": analysis.get("corrections", []),
                            "deletion_candidates": analysis.get("deletion_candidates", analysis.get("delete_ranges", [])),
                            "verified_deletions": analysis.get("applied_delete_ranges", []),
                            "semantic_spans": {
                                "sentences": analysis.get("final_sentences", []),
                                "protected": analysis.get("forbidden_breaks", []),
                            },
                            "layout": analysis.get("layout_decision", {}),
                            "validation": analysis.get("validation", {}),
                            "fallbacks": [
                                chunk
                                for chunk in analysis.get("layout_decision", {}).get("chunks", [])
                                if chunk.get("status") not in {"ai", "validated_local"}
                            ],
                            "quality_gate": quality_gate,
                            "semantic_quality_status": analysis.get("semantic_quality_status", quality_gate.get("status")),
                            "uncertain_operation_count": int(analysis.get("uncertain_operation_count", 0)),
                            "asr_provider": raw_asr.get("_provider", "legacy_subtitle"),
                            "asr_fallback_reason": raw_asr.get("_fallback_reason", ""),
                            "transcript_analysis": analysis.get("decision_traces", []),
                            "subtitle_layout": analysis.get("layout_decision", {}),
                            "content_title_analysis": content_title_analysis.get("decision_traces", []),
                            "content_title_layout": video_title_layout,
                            "cover_title_analysis": cover_title_analysis.get("decision_traces", []),
                            "cover_title_layout": cover_title_layout,
                            "applied_deletions": analysis.get("applied_delete_ranges", []),
                            "rejected_deletions": analysis.get("skipped_delete_ranges", []),
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                (editor_work_dir / "transcript_alignment.json").write_text(
                    json.dumps(transcript_alignment, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                (editor_work_dir / "title_layout.json").write_text(
                    json.dumps(
                        {
                            "source_text": legacy_title,
                            "content_source_text": content_title,
                            "cover_source_text": cover_title,
                            "video_text": video_title_text,
                            "cover_text": cover_title_text,
                            "content_analysis": content_title_analysis,
                            "cover_analysis": cover_title_analysis,
                            "video_layout": video_title_layout,
                            "cover_layout": cover_title_layout,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                _write_timing_segments(raw_segments, editor_work_dir / "raw_transcript_segments.json")
                _write_timing_segments(aligned_segments, editor_work_dir / "aligned_transcript_segments.json")
                (editor_work_dir / "auto_edit_plan.json").write_text(
                    json.dumps(
                        {
                            "version": EDIT_PLAN_VERSION,
                            "signature": edit_plan_signature,
                            "auto_edit_mode": args.auto_edit_mode,
                            "original_duration": round(original_duration, 3),
                            "output_duration": round(output_duration, 3),
                            "keep_segments": [_segment_dict(segment) for segment in keep_segments],
                            "removed_segments": [_segment_dict(segment) for segment in removed_segments],
                            "ai_delete_ranges": analysis.get("applied_delete_ranges", []),
                            "skipped_ai_delete_ranges": analysis.get("skipped_delete_ranges", []),
                            "compiled_delete_segments": analysis.get("compiled_delete_segments", []),
                            "compiled_pause_segments": analysis.get("compiled_pause_segments", []),
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            if args.llm_enabled and not quality_gate["passed"]:
                raise RuntimeError("自动质量门未通过：" + "；".join(quality_gate["blocking_reasons"][:6]))
            if args.export_asr_json:
                _write_timing_segments(external_segments, output_dir / "volcengine_segments.json")
            cues = make_cues_from_segmented_timings(external_segments, subtitle_duration, delay=args.subtitle_delay)
            subtitle_srt = output_dir / "subtitle.srt"
            subtitle_ass = (
                output_dir / "subtitle.ass"
                if args.export_subtitles
                else (artifact_dir / "subtitle.ass" if artifact_dir else Path(tmp) / "subtitle.ass")
            )
            if args.export_subtitles:
                write_srt(cues, subtitle_srt)
            title_end = output_duration
            if video_title_style.get("display_mode") == "intro":
                title_end = min(output_duration, max(0.2, float(video_title_style.get("display_duration", 3.0))))
            write_ass(
                cues,
                subtitle_ass,
                width=width,
                height=height,
                style=subtitle_style,
                title_text=video_title_text,
                title_style=video_title_style,
                title_end=title_end,
            )
            _stage_checkpoint(args, "subtitle_ready")
            disfluency_findings = detect_repeated_utterances(external_segments) if args.detect_disfluency and args.export_report else []

            final_video = output_dir / f"{output_basename}.mp4"
            if force_output_refresh or not _valid_video_artifact(final_video):
                temporary_final = Path(tmp) / "final.mp4"
                render_diagnostics = render_edited_video(
                    video,
                    subtitle_ass,
                    temporary_final,
                    keep_segments,
                    profile=args.output_profile,
                    clean_output=None,
                )
                _replace_artifact(temporary_final, final_video)
                if args.editor_work_dir:
                    (Path(args.editor_work_dir) / "render_diagnostics.json").write_text(
                        json.dumps(render_diagnostics, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
            final_duration = media_duration(final_video)
            _stage_checkpoint(args, "video_rendered")
            cover_path = output_dir / f"{output_basename}-\u5c01\u9762.jpg"
            if force_output_refresh or not _valid_image_artifact(cover_path):
                temporary_cover = Path(tmp) / "cover.jpg"
                make_cover(
                    video,
                    cover_title_text,
                    temporary_cover,
                    style=cover_title_style,
                    keep_segments=keep_segments,
                )
                _replace_artifact(temporary_cover, cover_path)
            _stage_checkpoint(args, "cover_rendered")

        report = {
            "input": {
                "video": str(video.resolve()),
                "script": str(script_path.resolve()),
                "script_exists": script_path.exists(),
                "title": legacy_title,
                "content_title": content_title,
                "cover_title": cover_title,
            },
            "outputs": {
                "final_video": str(final_video.resolve()),
                "cover": str(cover_path.resolve()),
                "subtitle_ass": str((output_dir / "subtitle.ass").resolve()) if args.export_subtitles else None,
                "subtitle_srt": str((output_dir / "subtitle.srt").resolve()) if args.export_subtitles else None,
                "volcengine_segments": str((output_dir / "volcengine_segments.json").resolve()) if args.export_asr_json else None,
            },
            "durations": {
                "original_seconds": round(original_duration, 3),
                "cut_seconds": round(output_duration, 3),
                "output_seconds": round(final_duration, 3),
                "subtitle_timeline_seconds": round(subtitle_duration, 3),
                "removed_seconds": round(max(0.0, original_duration - output_duration), 3),
            },
            "segments": {
                "kept": [_segment_dict(segment) for segment in keep_segments],
                "removed": [_segment_dict(segment) for segment in removed_segments],
            },
            "parameters": {
                "noise": args.noise,
                "min_silence": args.min_silence,
                "padding": args.padding,
                "retained_pause_target": args.retained_pause_target,
                "subtitle_delay": args.subtitle_delay,
                "subtitle_source": "volcengine",
                "output_basename": output_basename,
                "style_preset": style_preset.get("id"),
                "style_preset_name": style_preset.get("name"),
                "volc_words_per_line": args.volc_words_per_line,
                "volc_max_lines": args.volc_max_lines,
                "volc_timeout": args.volc_timeout,
                "export_subtitles": args.export_subtitles,
                "export_asr_json": args.export_asr_json,
                "export_report": args.export_report,
                "external_segment_count": len(external_segments),
                "no_cut": args.no_cut,
                "detect_disfluency": args.detect_disfluency,
                "timing_strategy": "original video ASR followed by AI and silence edit decision mapping",
                "llm_enabled": bool(args.llm_enabled),
                "llm_status": analysis.get("status"),
                "auto_edit_mode": args.auto_edit_mode,
                "output_profile": args.output_profile,
            },
            "disfluency": {
                "repeat_candidates": disfluency_findings,
            },
            "analysis": analysis,
            "transcript_alignment": transcript_alignment,
        }
        if args.export_report:
            (output_dir / "edit_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        _stage_checkpoint(args, "completed")
        print(f"Done. Outputs written to {output_dir.resolve()}")
        return 0
    except PauseRequested as exc:
        print(f"Paused: {exc}")
        return 75
    except CancelRequested as exc:
        print(f"Cancelled: {exc}")
        return 76
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1


def _stage_checkpoint(args: argparse.Namespace, stage: str) -> None:
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else None
    if checkpoint_dir:
        payload = {"completed_stage": stage, "updated_at": datetime.now().isoformat(timespec="seconds")}
        _save_checkpoint(checkpoint_dir, "state", payload)
        _save_checkpoint(checkpoint_dir, f"stage_{stage}", payload)
    if not args.control_file:
        return
    control_path = Path(args.control_file)
    if not control_path.exists():
        return
    try:
        control = json.loads(control_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if control.get("cancel_requested"):
        raise CancelRequested(f"已在 {stage} 阶段结束后安全取消")
    if control.get("pause_requested"):
        raise PauseRequested(f"已在 {stage} 阶段结束后安全暂停")


def _checkpoint_path(checkpoint_dir: Path | None, name: str) -> Path | None:
    return checkpoint_dir / f"{name}.json" if checkpoint_dir else None


def _save_checkpoint(checkpoint_dir: Path | None, name: str, payload: object) -> None:
    path = _checkpoint_path(checkpoint_dir, name)
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_file(path, payload)


def _load_checkpoint(checkpoint_dir: Path | None, name: str) -> dict:
    path = _checkpoint_path(checkpoint_dir, name)
    if not path or not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _invalidate_analysis_dependents(checkpoint_dir: Path | None, artifact_dir: Path | None) -> None:
    if checkpoint_dir:
        for name in (
            "edit_plan",
            "titles",
            "subtitle_layout",
            "stage_analysis",
            "stage_edit_plan",
            "stage_video_cut",
            "stage_title_layout",
            "stage_subtitle_layout",
            "stage_subtitle_ready",
            "stage_video_rendered",
            "stage_cover_rendered",
            "stage_completed",
            "state",
        ):
            path = _checkpoint_path(checkpoint_dir, name)
            if path:
                path.unlink(missing_ok=True)
    if artifact_dir:
        for name in ("cut_no_subtitles.mp4", "subtitle.ass"):
            (artifact_dir / name).unlink(missing_ok=True)


def _invalidate_edit_plan_dependents(checkpoint_dir: Path | None, artifact_dir: Path | None) -> None:
    if checkpoint_dir:
        for name in (
            "edit_plan",
            "media",
            "subtitle_layout",
            "stage_edit_plan",
            "stage_video_cut",
            "stage_title_layout",
            "stage_subtitle_layout",
            "stage_subtitle_ready",
            "stage_video_rendered",
            "stage_cover_rendered",
            "stage_completed",
            "state",
        ):
            path = _checkpoint_path(checkpoint_dir, name)
            if path:
                path.unlink(missing_ok=True)
    if artifact_dir:
        for name in ("cut_no_subtitles.mp4", "subtitle.ass"):
            (artifact_dir / name).unlink(missing_ok=True)


def _edit_plan_signature(
    segments: list[TimingSegment],
    analysis: dict,
    args: argparse.Namespace,
    duration: float,
) -> str:
    tokens = flatten_segment_tokens(segments)
    payload = {
        "version": EDIT_PLAN_VERSION,
        "duration": round(float(duration), 3),
        "tokens": [
            [
                str(token.get("id") or ""),
                str(token.get("text") or ""),
                round(float(token.get("start") or 0.0), 3),
                round(float(token.get("end") or 0.0), 3),
            ]
            for token in tokens
        ],
        "delete_ranges": [
            {
                "token_ids": [str(token_id) for token_id in row.get("token_ids", [])],
                "type": str(row.get("type") or ""),
                "source_text": str(row.get("source_text") or ""),
            }
            for row in analysis.get("delete_ranges", [])
            if isinstance(row, dict)
        ],
        "settings": {
            "auto_edit_mode": str(getattr(args, "auto_edit_mode", "standard")),
            "no_cut": bool(getattr(args, "no_cut", False)),
            "noise": str(getattr(args, "noise", "")),
            "min_silence": round(float(getattr(args, "min_silence", 0.0)), 3),
            "padding": round(float(getattr(args, "padding", 0.0)), 3),
            "retained_pause_target": round(
                float(
                    getattr(
                        args,
                        "retained_pause_target",
                        RETAINED_DEAD_AIR_TARGET_SECONDS,
                    )
                ),
                3,
            ),
            "retained_dead_air_threshold": RETAINED_DEAD_AIR_THRESHOLD_SECONDS,
        },
    }
    encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


def _resolve_title(title_arg: str | None, script_path: Path, script: str) -> str:
    if title_arg:
        candidate = Path(title_arg)
        if candidate.exists():
            return strip_keyword_marks(read_text(candidate)).strip()
        return strip_keyword_marks(title_arg).strip()

    title_file = script_path.with_name("title.txt")
    if title_file.exists():
        return strip_keyword_marks(read_text(title_file)).strip()

    for line in script.splitlines():
        line = strip_keyword_marks(line).strip()
        if line:
            return line
    return "未命名视频"


def _resolve_optional_text(value: str | None) -> str:
    if not value:
        return ""
    candidate = Path(value)
    if candidate.exists():
        return strip_keyword_marks(read_text(candidate)).strip()
    return strip_keyword_marks(value).strip()


def _analyze_title(title: str, args: argparse.Namespace, prefix: str) -> dict:
    return {
        "status": "local",
        "reason": "titles_use_local_wrap",
        "prompt_version": PROMPT_VERSION,
        "final_sentences": [],
        "decision_traces": [],
    }


def _segment_dict(segment: Segment) -> dict[str, float]:
    return {
        "start": round(segment.start, 3),
        "end": round(segment.end, 3),
        "duration": round(segment.duration, 3),
    }


def _write_timing_segments(segments: list[TimingSegment], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_timing_segments_data(segments), ensure_ascii=False, indent=2), encoding="utf-8")


def _timing_segments_data(segments: list[TimingSegment]) -> list[dict]:
    return [
        {
            "start": round(segment.start, 3),
            "end": round(segment.end, 3),
            "start_ms": round(segment.start * 1000),
            "end_ms": round(segment.end * 1000),
            "text": segment.text,
            "tokens": list(segment.tokens),
        }
        for segment in segments
    ]


def _timing_segments_from_data(data: object) -> list[TimingSegment]:
    if not isinstance(data, list):
        return []
    segments: list[TimingSegment] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        try:
            start_value = item.get("start")
            end_value = item.get("end")
            start = float(start_value) if start_value is not None else float(item.get("start_ms", 0)) / 1000
            end = float(end_value) if end_value is not None else float(item.get("end_ms", 0)) / 1000
        except (TypeError, ValueError):
            continue
        if end <= start:
            continue
        raw_tokens = item.get("tokens")
        tokens = tuple(token for token in raw_tokens if isinstance(token, dict)) if isinstance(raw_tokens, list) else ()
        segments.append(TimingSegment(start=start, end=end, text=str(item.get("text") or ""), tokens=tokens))
    return segments


def _align_segments_to_script(
    segments: list[TimingSegment], script: str
) -> tuple[list[TimingSegment], dict]:
    source_tokens = flatten_segment_tokens(segments)
    if not script.strip() or not source_tokens:
        return segments, {
            "version": 1,
            "status": "skipped",
            "reason": "missing_transcript" if not script.strip() else "missing_asr_tokens",
            "corrections": [],
            "asr_only": [],
            "script_only": [],
            "ambiguous": [],
            "manual_break_token_ids": [],
        }
    aligned_tokens, report = align_transcript_tokens(source_tokens, script)
    result: list[TimingSegment] = []
    cursor = 0
    for segment in segments:
        token_count = len(segment.tokens)
        segment_tokens = aligned_tokens[cursor : cursor + token_count]
        cursor += token_count
        if not segment_tokens:
            result.append(segment)
            continue
        result.append(
            TimingSegment(
                start=segment.start,
                end=segment.end,
                text="".join(str(token.get("text") or "") for token in segment_tokens),
                tokens=tuple(segment_tokens),
            )
        )
    return result, report


def _safe_output_basename(value: str) -> str:
    value = strip_keyword_marks(value).strip()
    forbidden = '<>:"/\\|?*'
    cleaned = "".join("-" if char in forbidden or ord(char) < 32 else char for char in value)
    cleaned = " ".join(cleaned.split()).strip(" .")
    return cleaned[:80] or f"\u672a\u547d\u540d\u89c6\u9891-{datetime.now():%Y%m%d}"


def _map_segments_to_cut_timeline(segments: list[TimingSegment], keep_segments: list[Segment]) -> list[TimingSegment]:
    if not segments or not keep_segments:
        return segments

    mapped: list[TimingSegment] = []
    for segment in segments:
        start = _map_time_to_cut_timeline(segment.start, keep_segments, prefer_next=True)
        end = _map_time_to_cut_timeline(segment.end, keep_segments, prefer_next=False)
        if end <= start:
            end = start + min(0.6, max(0.2, segment.end - segment.start))
        mapped.append(TimingSegment(start=start, end=end, text=segment.text))
    return mapped


def _map_time_to_cut_timeline(time_value: float, keep_segments: list[Segment], prefer_next: bool) -> float:
    elapsed = 0.0
    for segment in keep_segments:
        if segment.start <= time_value <= segment.end:
            return elapsed + max(0.0, time_value - segment.start)
        if time_value < segment.start:
            return elapsed if prefer_next else max(0.0, elapsed)
        elapsed += segment.duration
    return elapsed


def _ai_removal_segments(
    segments: list[TimingSegment], analysis: dict, mode: str
) -> tuple[list[Segment], set[str]]:
    tokens = flatten_segment_tokens(segments)
    compiled_runs, removed_ids = compile_semantic_edits(tokens, analysis, mode)
    return [
        Segment(float(item["start"]), float(item["end"]))
        for item in compiled_runs
    ], removed_ids

    # Legacy implementation kept temporarily for historical test comparison.
    # It is unreachable; stage-two cleanup removes it after compatibility tests
    # have been reduced to read-only fixtures.
    token_index = {str(token.get("id")): index for index, token in enumerate(tokens)}
    policies = {
        "conservative": ({"stutter", "false_start", "exact_repeat"}, 0.9),
        "standard": ({"stutter", "false_start", "exact_repeat", "semantic_repeat", "filler", "redundant"}, 0.82),
        "aggressive": ({"stutter", "false_start", "exact_repeat", "semantic_repeat", "filler", "redundant"}, 0.72),
    }
    allowed_types, threshold = policies.get(mode, policies["standard"])
    type_thresholds = {
        "stutter": threshold,
        "false_start": max(threshold, 0.86),
        "exact_repeat": max(threshold, 0.88),
        "semantic_repeat": 0.96 if mode == "standard" else threshold,
        "filler": max(threshold, 0.9),
        "redundant": 0.95 if mode == "standard" else max(threshold, 0.9),
    }
    removed_ids: set[str] = set()
    applied: list[dict] = []
    skipped: list[dict] = []
    ai_direct_execution = (
        str(analysis.get("pipeline_version") or "") == MARKDOWN_PROTOCOL_VERSION
    )
    for operation in analysis.get("delete_ranges", []):
        kind = str(operation.get("type") or "redundant")
        raw_ids = [str(item) for item in operation.get("token_ids", [])]
        ids = [item for item in raw_ids if item in token_index]
        if ai_direct_execution:
            source_indices = operation.get("source_indices") or []
            identity_error = ""
            try:
                if not isinstance(source_indices, list) or len(source_indices) != 2:
                    identity_error = "missing_source_indices"
                else:
                    source_start, source_end = int(source_indices[0]), int(source_indices[1])
                    if source_start < 0 or source_end < source_start or source_end >= len(tokens):
                        identity_error = "invalid_source_indices"
                    else:
                        expected_ids = [
                            str(tokens[index].get("id") or "")
                            for index in range(source_start, source_end + 1)
                        ]
                        expected_text = "".join(
                            str(tokens[index].get("text") or "")
                            for index in range(source_start, source_end + 1)
                        )
                        if raw_ids != expected_ids:
                            identity_error = "token_ids_do_not_match_source_indices"
                        elif str(operation.get("source_text") or "") != expected_text:
                            identity_error = "source_text_does_not_match_source_indices"
            except (TypeError, ValueError):
                identity_error = "invalid_source_identity"
            if not raw_ids or len(ids) != len(raw_ids):
                identity_error = identity_error or "invalid_token_reference"
            if identity_error:
                skipped.append(
                    {
                        **operation,
                        "skip_reason": "token_identity_mismatch",
                        "identity_error": identity_error,
                    }
                )
                continue
        confidence = (
            None
            if ai_direct_execution
            else float(operation.get("confidence", 0))
        )
        independent_review = operation.get("independent_review") or {}
        semantic_compiled = str(analysis.get("pipeline_version") or "").startswith("semantic-edit-v1")
        if str(analysis.get("pipeline_version") or "").startswith("multistage-v") and not (
            independent_review.get("approved") is True
            and float(independent_review.get("confidence", 0)) >= 0.90
        ):
            skipped.append({**operation, "skip_reason": "independent_review_failed"})
            continue
        if not ai_direct_execution and (
            kind not in allowed_types
            or (
                not semantic_compiled
                and float(confidence or 0) < type_thresholds.get(kind, threshold)
            )
            or not ids
        ):
            skipped.append({**operation, "skip_reason": "policy_or_confidence"})
            continue
        indices = sorted({token_index[token_id] for token_id in ids})
        if not indices or indices != list(range(indices[0], indices[-1] + 1)):
            skipped.append({**operation, "skip_reason": "non_contiguous_tokens"})
            continue
        run_ids = [str(tokens[index].get("id")) for index in indices]
        if set(run_ids) & removed_ids:
            skipped.append({**operation, "skip_reason": "overlapping_delete"})
            continue
        evidence = {"accepted": True, "reason": "ai_semantic_decision"}
        first = tokens[indices[0]]
        last = tokens[indices[-1]]
        start = max(0.0, float(first.get("start", 0)))
        end = max(start + 0.04, float(last.get("end", start)))
        removed_ids.update(run_ids)
        applied.append(
            {
                **operation,
                "token_ids": run_ids,
                "start": round(start, 3),
                "end": round(end, 3),
                "validation": evidence["reason"],
                "verification": {
                    "status": "executed" if ai_direct_execution else "verified",
                    "method": (
                        "ai_decision_plus_deterministic_compiler"
                        if ai_direct_execution
                        else (
                            "semantic_edit_compiler"
                            if semantic_compiled
                            else (
                                "single_holistic_model_plus_structural_validation"
                                if str(analysis.get("pipeline_version") or "").startswith("holistic-")
                                else "independent_model_review_plus_deterministic_evidence"
                            )
                        )
                    ),
                    "candidate_confidence": confidence,
                    "review_confidence": (
                        None
                        if ai_direct_execution
                        else float(independent_review.get("confidence", confidence or 0))
                    ),
                },
            }
        )
    removed, compiled_runs = _compile_ai_removal_runs(tokens, removed_ids, mode)
    for item in applied:
        item_ids = set(str(token_id) for token_id in item.get("token_ids", []))
        compiled = next(
            (
                run
                for run in compiled_runs
                if item_ids and item_ids.issubset(set(run.get("token_ids", [])))
            ),
            None,
        )
        if compiled:
            item["compiled_segment_id"] = compiled["id"]
            item["cut_start"] = compiled["start"]
            item["cut_end"] = compiled["end"]
            item["absorbed_pause_before_ms"] = compiled["absorbed_pause_before_ms"]
            item["absorbed_pause_after_ms"] = compiled["absorbed_pause_after_ms"]
    analysis["auto_edit_mode"] = mode
    analysis["applied_delete_ranges"] = applied
    analysis["skipped_delete_ranges"] = skipped
    analysis["compiled_delete_segments"] = compiled_runs
    return removed, removed_ids


def _compile_ai_removal_runs(
    tokens: list[dict],
    removed_ids: set[str],
    mode: str,
) -> tuple[list[Segment], list[dict]]:
    """Compile token deletions into clean audiovisual splice ranges.

    Adjacent deleted tokens form one run even when ASR found silence between them.
    Most of the silence attached to the rejected take is absorbed, while a small
    guard is kept beside retained speech to avoid clipping phonemes.
    """
    removed_indices = [
        index
        for index, token in enumerate(tokens)
        if str(token.get("id") or "") in removed_ids
    ]
    if not removed_indices:
        return [], []

    guard_by_mode = {
        "conservative": 0.075,
        "standard": 0.050,
        "aggressive": 0.035,
    }
    speech_guard = guard_by_mode.get(mode, guard_by_mode["standard"])
    index_runs: list[tuple[int, int]] = []
    run_start = removed_indices[0]
    run_end = run_start
    for index in removed_indices[1:]:
        if index == run_end + 1:
            run_end = index
            continue
        index_runs.append((run_start, run_end))
        run_start = run_end = index
    index_runs.append((run_start, run_end))

    removed: list[Segment] = []
    compiled: list[dict] = []
    for number, (start_i, end_i) in enumerate(index_runs, start=1):
        first = tokens[start_i]
        last = tokens[end_i]
        core_start = max(0.0, float(first.get("start") or 0.0))
        core_end = max(core_start + 0.04, float(last.get("end") or core_start))

        previous = tokens[start_i - 1] if start_i > 0 else None
        following = tokens[end_i + 1] if end_i + 1 < len(tokens) else None
        if previous is not None:
            previous_end = max(0.0, float(previous.get("end") or core_start))
            gap_before = max(0.0, core_start - previous_end)
            cut_start = previous_end + min(speech_guard, gap_before / 2.0)
        else:
            gap_before = 0.0
            cut_start = max(0.0, core_start - 0.025)
        if following is not None:
            following_start = max(core_end, float(following.get("start") or core_end))
            gap_after = max(0.0, following_start - core_end)
            cut_end = following_start - min(speech_guard, gap_after / 2.0)
        else:
            gap_after = 0.0
            cut_end = core_end + 0.025

        cut_start = max(0.0, min(cut_start, core_start))
        cut_end = max(core_end, cut_end)
        segment = Segment(cut_start, cut_end)
        removed.append(segment)
        compiled.append(
            {
                "id": f"cut-{number:04d}",
                "token_ids": [
                    str(tokens[index].get("id") or "")
                    for index in range(start_i, end_i + 1)
                ],
                "source_text": "".join(
                    str(tokens[index].get("text") or "")
                    for index in range(start_i, end_i + 1)
                ),
                "start_i": start_i,
                "end_i": end_i,
                "core_start": round(core_start, 3),
                "core_end": round(core_end, 3),
                "start": round(cut_start, 3),
                "end": round(cut_end, 3),
                "absorbed_pause_before_ms": round(max(0.0, core_start - cut_start) * 1000),
                "absorbed_pause_after_ms": round(max(0.0, cut_end - core_end) * 1000),
                "preserved_join_pause_ms": round(
                    (
                        min(speech_guard, gap_before / 2.0)
                        + min(speech_guard, gap_after / 2.0)
                    )
                    * 1000
                ),
            }
        )
    return removed, compiled


def _segments_from_data(value: object) -> list[Segment]:
    result: list[Segment] = []
    for item in value if isinstance(value, list) else []:
        if not isinstance(item, dict):
            continue
        try:
            start = float(item.get("start", 0))
            end = float(item.get("end", 0))
        except (TypeError, ValueError):
            continue
        if end > start:
            result.append(Segment(start, end))
    return result


def _valid_video_artifact(path: Path | None) -> bool:
    if not path or not path.is_file() or path.stat().st_size < 1024:
        return False
    try:
        return media_duration(path) > 0.05
    except Exception:
        return False


def _valid_image_artifact(path: Path | None) -> bool:
    if not path or not path.is_file() or path.stat().st_size < 128:
        return False
    try:
        header = path.read_bytes()[:12]
    except OSError:
        return False
    return header.startswith(b"\xff\xd8\xff") or header.startswith(b"\x89PNG\r\n\x1a\n")


def _replace_artifact(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(target)


def _merge_removed_segments(segments: list[Segment], duration: float) -> list[Segment]:
    ordered = sorted(
        (Segment(max(0.0, item.start), min(duration, item.end)) for item in segments if item.end > item.start),
        key=lambda item: item.start,
    )
    merged: list[Segment] = []
    for segment in ordered:
        if merged and segment.start <= merged[-1].end + 0.04:
            merged[-1] = Segment(merged[-1].start, max(merged[-1].end, segment.end))
        else:
            merged.append(segment)
    return [item for item in merged if item.duration >= 0.04]


def _retained_dead_air_segments(
    segments: list[TimingSegment],
    removed_token_ids: set[str],
    *,
    duration: float | None = None,
    threshold: float = RETAINED_DEAD_AIR_THRESHOLD_SECONDS,
    target: float = RETAINED_DEAD_AIR_TARGET_SECONDS,
    edge_guard: float = RETAINED_DEAD_AIR_EDGE_GUARD_SECONDS,
) -> tuple[list[Segment], list[dict]]:
    """Compress long gaps between adjacent retained ASR tokens.

    Only originally adjacent tokens are considered. Gaps spanning AI-deleted
    tokens are already closed by the semantic edit compiler and must not be
    planned a second time.
    """
    tokens = flatten_segment_tokens(segments)
    removed: list[Segment] = []
    compiled: list[dict] = []
    retained_each_side = max(float(edge_guard), float(target) / 2.0)
    retained_indices = [
        index
        for index, token in enumerate(tokens)
        if str(token.get("id") or "") not in removed_token_ids
    ]
    if not retained_indices:
        return [], []

    first = tokens[retained_indices[0]]
    first_start = max(0.0, float(first.get("start") or 0.0))
    if first_start > float(threshold):
        cut_end = first_start - float(target)
        if cut_end >= 0.04:
            removed.append(Segment(0.0, cut_end))
            compiled.append({
                "id": f"pause-{len(compiled) + 1:04d}",
                "left_token_id": "",
                "right_token_id": str(first.get("id") or ""),
                "source_gap_ms": round(first_start * 1000),
                "preserved_gap_ms": round((first_start - cut_end) * 1000),
                "start": 0.0,
                "end": round(cut_end, 3),
                "source": "leading_retained_token_gap",
            })

    for index in range(len(tokens) - 1):
        left = tokens[index]
        right = tokens[index + 1]
        left_id = str(left.get("id") or "")
        right_id = str(right.get("id") or "")
        if left_id in removed_token_ids or right_id in removed_token_ids:
            continue
        left_end = max(0.0, float(left.get("end") or left.get("start") or 0.0))
        right_start = max(left_end, float(right.get("start") or left_end))
        gap = right_start - left_end
        if gap <= float(threshold):
            continue
        cut_start = left_end + retained_each_side
        cut_end = right_start - retained_each_side
        if cut_end - cut_start < 0.04:
            continue
        removed.append(Segment(cut_start, cut_end))
        compiled.append({
            "id": f"pause-{len(compiled) + 1:04d}",
            "left_token_id": left_id,
            "right_token_id": right_id,
            "source_gap_ms": round(gap * 1000),
            "preserved_gap_ms": round((gap - (cut_end - cut_start)) * 1000),
            "start": round(cut_start, 3),
            "end": round(cut_end, 3),
            "source": "adjacent_retained_token_gap",
        })

    if duration is not None:
        last = tokens[retained_indices[-1]]
        last_end = max(
            0.0,
            float(last.get("end") or last.get("start") or 0.0),
        )
        trailing_gap = max(0.0, float(duration) - last_end)
        if trailing_gap > float(threshold):
            cut_start = last_end + float(target)
            if float(duration) - cut_start >= 0.04:
                removed.append(Segment(cut_start, float(duration)))
                compiled.append({
                    "id": f"pause-{len(compiled) + 1:04d}",
                    "left_token_id": str(last.get("id") or ""),
                    "right_token_id": "",
                    "source_gap_ms": round(trailing_gap * 1000),
                    "preserved_gap_ms": round(
                        (cut_start - last_end) * 1000
                    ),
                    "start": round(cut_start, 3),
                    "end": round(float(duration), 3),
                    "source": "trailing_retained_token_gap",
                })
    return removed, compiled


def _protect_speech_from_silence(
    silences: list[Segment], segments: list[TimingSegment], removed_token_ids: set[str]
) -> list[Segment]:
    protected = [
        Segment(max(0.0, float(token.get("start", 0)) - 0.015), float(token.get("end", 0)) + 0.015)
        for token in flatten_segment_tokens(segments)
        if str(token.get("id") or "") not in removed_token_ids
        and float(token.get("end", 0)) > float(token.get("start", 0))
    ]
    result: list[Segment] = []
    for silence in silences:
        pieces = [silence]
        for speech in protected:
            if speech.end <= silence.start or speech.start >= silence.end:
                continue
            next_pieces: list[Segment] = []
            for piece in pieces:
                if speech.end <= piece.start or speech.start >= piece.end:
                    next_pieces.append(piece)
                    continue
                if speech.start > piece.start:
                    next_pieces.append(Segment(piece.start, min(piece.end, speech.start)))
                if speech.end < piece.end:
                    next_pieces.append(Segment(max(piece.start, speech.end), piece.end))
            pieces = next_pieces
            if not pieces:
                break
        result.extend(piece for piece in pieces if piece.duration >= 0.04)
    return result


def _keep_from_removed(duration: float, removed: list[Segment]) -> list[Segment]:
    keep: list[Segment] = []
    cursor = 0.0
    for segment in removed:
        if segment.start > cursor + 0.04:
            keep.append(Segment(cursor, segment.start))
        cursor = max(cursor, segment.end)
    if cursor < duration - 0.04:
        keep.append(Segment(cursor, duration))
    return keep or [Segment(0.0, duration)]


def _map_retained_tokens_to_cut_timeline(
    segments: list[TimingSegment], keep_segments: list[Segment], removed_token_ids: set[str]
) -> list[TimingSegment]:
    source_tokens = flatten_segment_tokens(segments)
    mapped_tokens: list[dict] = []
    for token in source_tokens:
        token_id = str(token.get("id") or "")
        if token_id in removed_token_ids:
            continue
        start = float(token.get("start", 0))
        end = float(token.get("end", start))
        overlaps = [
            Segment(max(start, segment.start), min(end, segment.end))
            for segment in keep_segments
            if min(end, segment.end) > max(start, segment.start)
        ]
        if not overlaps:
            continue
        mapped = dict(token)
        mapped["source_start"] = start
        mapped["source_end"] = end
        mapped["start"] = _map_time_to_cut_timeline(overlaps[0].start, keep_segments, prefer_next=True)
        mapped["end"] = _map_time_to_cut_timeline(overlaps[-1].end, keep_segments, prefer_next=False)
        if mapped["end"] <= mapped["start"]:
            mapped["end"] = mapped["start"] + max(0.04, min(0.3, end - start))
        mapped_tokens.append(mapped)
    _assert_token_conservation(source_tokens, mapped_tokens, removed_token_ids)
    if not mapped_tokens:
        return [] if source_tokens else _map_segments_to_cut_timeline(segments, keep_segments)
    return [
        TimingSegment(
            start=float(mapped_tokens[0]["start"]),
            end=float(mapped_tokens[-1]["end"]),
            text="".join(str(token.get("text") or "") for token in mapped_tokens),
            tokens=tuple(mapped_tokens),
        )
    ]


def _assert_token_conservation(
    source_tokens: list[dict], mapped_tokens: list[dict], removed_token_ids: set[str]
) -> None:
    source_ids = [str(token.get("id") or "") for token in source_tokens if str(token.get("id") or "")]
    if not source_ids:
        return
    expected_ids = [token_id for token_id in source_ids if token_id not in removed_token_ids]
    mapped_ids = [str(token.get("id") or "") for token in mapped_tokens if str(token.get("id") or "")]
    if mapped_ids == expected_ids:
        return

    expected_set = set(expected_ids)
    mapped_set = set(mapped_ids)
    missing = [token_id for token_id in expected_ids if token_id not in mapped_set]
    unexpected = [token_id for token_id in mapped_ids if token_id not in expected_set]
    seen: set[str] = set()
    duplicates: set[str] = set()
    for token_id in mapped_ids:
        if token_id in seen:
            duplicates.add(token_id)
        seen.add(token_id)
    order_changed = not missing and not unexpected and not duplicates and mapped_ids != expected_ids
    details = []
    if missing:
        details.append(f"missing={','.join(missing[:12])}")
    if unexpected:
        details.append(f"unexpected={','.join(unexpected[:12])}")
    if duplicates:
        details.append(f"duplicates={','.join(sorted(duplicates)[:12])}")
    if order_changed:
        details.append("order_changed=true")
    raise RuntimeError("Subtitle token integrity check failed: " + "; ".join(details))


def _transcribe_cut_video_with_volcengine(
    working_video: Path,
    tmp_dir: Path,
    appid: str | None,
    token: str | None,
    api_key: str | None,
    words_per_line: int,
    max_lines: int,
    timeout: float,
    asr_mode: str = "bigmodel_standard",
    resource_id: str = DEFAULT_RESOURCE_ID,
    boosting_table_id: str = "",
    boosting_table_name: str = "",
    business_terms: list[str] | None = None,
) -> tuple[list[TimingSegment], dict]:

    appid = appid or os.environ.get("VOLC_APP_ID")
    token = token or os.environ.get("VOLC_ACCESS_TOKEN")
    api_key = api_key or os.environ.get("VOLC_API_KEY")
    if not api_key and (not appid or not token):
        raise RuntimeError("请配置豆包语音 API Key，或旧版 APP ID + Access Token")

    audio_path = tmp_dir / "volc_audio.wav"
    extract_wav(working_video, audio_path)
    provider_result = transcribe_audio(
        audio_path,
        appid=appid or "",
        token=token or "",
        api_key=api_key or "",
        mode=asr_mode,
        resource_id=resource_id,
        boosting_table_id=boosting_table_id,
        boosting_table_name=boosting_table_name,
        business_terms=business_terms,
        words_per_line=words_per_line,
        max_lines=max_lines,
        timeout=timeout,
    )
    items = provider_result["items"]
    segments = [
        TimingSegment(
            start=float(item["start_ms"]) / 1000,
            end=float(item["end_ms"]) / 1000,
            text=str(item["text"]),
            tokens=tuple(item.get("tokens") or ()),
        )
        for item in items
        if item.get("text")
    ]
    result = dict(provider_result["response"])
    result["_provider"] = provider_result["provider"]
    result["_requested_provider"] = provider_result["requested_provider"]
    result["_fallback_reason"] = provider_result["fallback_reason"]
    return segments, result


def _run_transcript_analysis(
    segments: list[TimingSegment],
    args: argparse.Namespace,
    style: dict,
    width: int,
    height: int,
    source_video: Path | None = None,
    temporary_dir: Path | None = None,
) -> dict:
    if not args.llm_enabled:
        return {"status": "skipped", "reason": "disabled", "corrections": [], "break_hints": [], "allowed_breaks": [], "forbidden_breaks": [], "protected_spans": [], "repeat_candidates": [], "delete_ranges": [], "final_sentences": []}
    capacity = build_layout_capacity(style, width, height)
    tokens = flatten_segment_tokens(segments)
    prosody_boundaries: list[dict[str, Any]] = []
    prosody_error = ""
    if source_video is not None and temporary_dir is not None:
        try:
            source_audio = temporary_dir / "volc_audio.wav"
            if not source_audio.exists():
                extract_wav(source_video, source_audio)
            prosody_boundaries = extract_prosody_boundaries(tokens, source_audio)
            prosody_by_token = {
                str(item.get("after_token_id") or ""): item
                for item in prosody_boundaries
            }
            for token in tokens:
                evidence = prosody_by_token.get(str(token.get("id") or ""))
                if evidence:
                    token["prosody_after"] = evidence
        except Exception as exc:
            # Prosody is additional evidence, not a reason to lose an otherwise
            # safe transcript analysis. Keep the failure visible for auditing.
            prosody_error = f"{type(exc).__name__}: {exc}"

    def audio_evidence(operation: dict[str, Any]) -> dict[str, Any] | None:
        if source_video is None or temporary_dir is None:
            return None
        source_indices = operation.get("source_indices") or []
        if len(source_indices) != 2:
            return None
        start_i, end_i = int(source_indices[0]), int(source_indices[1])
        if start_i < 0 or end_i >= len(tokens) or end_i < start_i:
            return None
        source_audio = temporary_dir / "volc_audio.wav"
        if not source_audio.exists():
            extract_wav(source_video, source_audio)
        return recheck_audio_span(
            source_audio,
            temporary_dir / f"semantic-recheck-{start_i}-{end_i}.wav",
            start_seconds=float(tokens[start_i].get("start", 0)),
            end_seconds=float(tokens[end_i].get("end", 0)),
            expected_text=str(operation.get("replacement") or ""),
            appid=str(args.volc_appid or os.environ.get("VOLC_APP_ID") or ""),
            token=str(args.volc_token or os.environ.get("VOLC_ACCESS_TOKEN") or ""),
            api_key=str(args.volc_api_key or os.environ.get("VOLC_API_KEY") or ""),
            mode=str(args.volc_asr_mode or "bigmodel_standard"),
            resource_id=str(args.volc_resource_id or DEFAULT_RESOURCE_ID),
            boosting_table_id=str(args.volc_boosting_table_id or ""),
            boosting_table_name=str(args.volc_boosting_table_name or ""),
            business_terms=[
                line.strip()
                for line in str(args.business_terms or "").splitlines()
                if line.strip()
            ],
            timeout=min(float(args.volc_timeout), 180.0),
        )

    result = analyze_transcript(
        tokens,
        base_url=str(args.llm_base_url or os.environ.get("AI_CUTTING_LLM_BASE_URL") or ""),
        model=str(args.llm_model or os.environ.get("AI_CUTTING_LLM_MODEL") or ""),
        api_key=str(os.environ.get("AI_CUTTING_LLM_API_KEY") or ""),
        timeout=float(args.llm_timeout),
        cache_dir=LLM_CACHE_DIR,
        layout=capacity,
        style=style,
        width=width,
        height=height,
        fast_model=str(args.llm_fast_model or args.llm_model or os.environ.get("AI_CUTTING_LLM_MODEL") or ""),
        reasoning_model=str(args.llm_reasoning_model or args.llm_fast_model or args.llm_model or ""),
        protocol=str(args.llm_protocol or "anchored-markdown-v2"),
        business_terms=[line.strip() for line in str(args.business_terms or "").splitlines() if line.strip()],
        audio_evidence_provider=audio_evidence,
    )
    result["prosody"] = {
        "version": 1,
        "status": "ok" if prosody_boundaries else ("failed" if prosody_error else "skipped"),
        "error": prosody_error,
        "boundary_count": len(prosody_boundaries),
        "medium_or_strong_count": sum(
            1
            for item in prosody_boundaries
            if item.get("prosody_strength") in {"medium", "strong"}
        ),
        "boundaries": prosody_boundaries,
    }
    return result


def _intelligent_segments(
    segments: list[TimingSegment],
    style: dict,
    width: int,
    height: int,
    analysis: dict,
    args: argparse.Namespace,
) -> list[TimingSegment]:
    tokens = flatten_segment_tokens(segments)
    apply_high_confidence_corrections(tokens, analysis)
    token_by_id = {str(token.get("id") or ""): token for token in tokens}
    groups: list[list[dict]] = []
    for caption in analysis.get("captions", analysis.get("final_sentences", [])):
        group = [token_by_id[str(token_id)] for token_id in caption.get("token_ids", []) if str(token_id) in token_by_id]
        if any(str(token.get("text") or "") for token in group):
            groups.append(group)
    if not groups:
        groups = segment_tokens(tokens, style, width, height)
        analysis["layout_decision"] = {
            "status": "fallback",
            "reason": "legacy_analysis_without_captions",
            "chunks": [{"status": "fallback", "reason": "legacy_analysis_without_captions"}],
        }
    result: list[TimingSegment] = []
    for group in groups:
        visible = [token for token in group if str(token.get("text") or "")]
        if not visible:
            continue
        result.append(
            TimingSegment(
                start=float(visible[0].get("start", 0)),
                end=float(visible[-1].get("end", visible[0].get("start", 0))),
                text="".join(str(token.get("text") or "") for token in visible).strip(),
                tokens=tuple(visible),
            )
        )
    return result or segments


def _build_automatic_quality_gate(
    analysis: dict[str, Any], segments: list[TimingSegment]
) -> dict[str, Any]:
    reasons: list[str] = []
    warnings: list[str] = []
    validation = analysis.get("validation") or {}
    if analysis.get("status") != "ok":
        root_reason = str(analysis.get("reason") or "未知错误")
        return {
            "version": 1,
            "passed": False,
            "status": "blocked",
            "blocking_reasons": [f"语义分析失败：{root_reason}"],
            "warnings": [],
            "metrics": {
                "corrections": 0,
                "deletion_candidates": 0,
                "verified_deletions": 0,
                "layout_fallbacks": 0,
                "api_calls": int(analysis.get("api_calls", 0)),
                "caption_coverage": 0.0,
                "pixel_overflows": 0,
                "layout_capacity": analysis.get("layout_capacity", {}),
            },
        }
    if validation and not validation.get("valid", False):
        reasons.extend(str(item) for item in validation.get("errors", [])[:4])
    layout_capacity = validation.get("layout_capacity") if isinstance(validation.get("layout_capacity"), dict) else {}
    if layout_capacity.get("font_fallback"):
        reasons.append(
            f"预设字体“{layout_capacity.get('font_family') or '未知字体'}”未安装，"
            "无法用最终渲染字体验证字幕宽度"
        )
    pipeline_version = str(analysis.get("pipeline_version") or "")
    semantic_pipeline = pipeline_version.startswith("semantic-edit-v1")
    direct_ai_pipeline = pipeline_version == MARKDOWN_PROTOCOL_VERSION
    if (
        pipeline_version.startswith("holistic-")
        or semantic_pipeline
        or direct_ai_pipeline
    ):
        if float(validation.get("caption_coverage", 0)) != 1.0:
            reasons.append("字幕没有完整覆盖全文 token")
        if int(validation.get("pixel_overflows", 0)):
            reasons.append(f"存在 {int(validation.get('pixel_overflows', 0))} 条像素超宽字幕")
    layout = analysis.get("layout_decision") or {}
    fallback_chunks = [
        chunk for chunk in layout.get("chunks", [])
        if chunk.get("status") not in {"ai", "validated_local"}
    ]
    if layout.get("status") not in {"ai", "validated_local"} or fallback_chunks:
        reasons.append(f"存在 {len(fallback_chunks)} 个未验证的字幕布局回退")
    unverified = [
        item
        for item in analysis.get("applied_delete_ranges", [])
        if item.get("verification", {}).get("status")
        not in ({"verified", "executed"} if direct_ai_pipeline else {"verified"})
    ]
    if unverified:
        reasons.append(
            f"存在 {len(unverified)} 个没有被程序精确执行的 AI 删除"
            if direct_ai_pipeline
            else f"存在 {len(unverified)} 个未经双重验证的删除"
        )
    unapplied_direct_deletions: list[dict] = []
    if direct_ai_pipeline:
        applied_keys = {
            tuple(str(token_id) for token_id in item.get("token_ids", []))
            for item in analysis.get("applied_delete_ranges", [])
            if item.get("token_ids")
        }
        unapplied_direct_deletions = [
            item
            for item in analysis.get("delete_ranges", [])
            if tuple(str(token_id) for token_id in item.get("token_ids", []))
            not in applied_keys
        ]
        if unapplied_direct_deletions:
            reasons.append(
                f"AI 标记删除的 {len(unapplied_direct_deletions)} 个片段没有进入音视频剪切计划"
            )
    critical_uncertain = int(analysis.get("critical_uncertain_count", 0) or 0)
    uncertain_count = int(analysis.get("uncertain_operation_count", 0) or 0)
    if critical_uncertain:
        reasons.append(f"存在 {critical_uncertain} 个关键语义操作缺少音频或独立复核证据")
    elif uncertain_count:
        warnings.append(f"有 {uncertain_count} 个低风险语义候选不确定，已保留原话生成安全成片")
    if (
        pipeline_version.startswith("holistic-")
        or semantic_pipeline
        or direct_ai_pipeline
    ) and analysis.get("skipped_delete_ranges"):
        skipped_count = len(analysis.get("skipped_delete_ranges", []))
        if direct_ai_pipeline:
            reasons.append(f"存在 {skipped_count} 个无法精确映射到时间轴的 AI 删除")
        elif validation.get("caption_coverage_basis") == "all_source_tokens_before_verified_deletion":
            warnings.append(f"有 {skipped_count} 个 AI 删除建议未通过本地安全门，已自动保留原文")
        else:
            reasons.append(f"存在 {skipped_count} 个未通过本地安全门的 AI 删除，字幕覆盖无法确认")
    if not direct_ai_pipeline:
        for index, segment in enumerate(segments[1:], start=2):
            text = str(segment.text or "").strip()
            previous_text = str(segments[index - 2].text or "").strip()
            bad_continuation = (
                text.startswith("的")
                or (text.startswith("了") and not text.startswith("了解"))
                or (text.startswith("系") and previous_text.endswith("体"))
                or (text.startswith("品") and previous_text.endswith("产"))
                or (text.startswith("角") and previous_text.endswith(("上", "下")))
            )
            if len(text) <= 8 and bad_continuation:
                reasons.append(f"第 {index} 条字幕以承接字“{text[:1]}”开头")
    if not analysis.get("corrections"):
        warnings.append("本次没有产生自动纠错，请确保 ASR 原文无需修正")
    return {
        "version": 1,
        "passed": not reasons,
        "status": ("safe_output" if not reasons and uncertain_count else ("passed" if not reasons else "blocked")),
        "blocking_reasons": reasons,
        "warnings": warnings,
        "metrics": {
            "corrections": len(analysis.get("corrections", [])),
            "deletion_candidates": len(analysis.get("deletion_candidates", analysis.get("delete_ranges", []))),
            "verified_deletions": len(analysis.get("applied_delete_ranges", [])),
            "unapplied_deletions": len(unapplied_direct_deletions),
            "compiled_delete_segments": len(analysis.get("compiled_delete_segments", [])),
            "compiled_pause_segments": len(analysis.get("compiled_pause_segments", [])),
            "layout_fallbacks": len(fallback_chunks),
            "api_calls": int(analysis.get("api_calls", 0)),
            "caption_coverage": float(validation.get("caption_coverage", 0)),
            "pixel_overflows": int(validation.get("pixel_overflows", 0)),
            "layout_capacity": analysis.get("layout_capacity", {}),
        },
    }


def _intelligent_title(
    title: str,
    style: dict,
    width: int,
    height: int,
    analysis: dict,
    args: argparse.Namespace,
) -> tuple[str, dict]:
    wrapped = wrap_title_text(title, style, width, height, analysis)
    return wrapped, {"status": "local", "source": "shared_title_wrap", "chunks": []}


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import os
import platform
import tempfile
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from cut_silence import Segment
from ffmpeg_utils import (
    ffmpeg_filter_path,
    probe_media,
    run,
    video_frame_rate,
    video_rotation,
    video_size,
)
from font_assets import BUNDLED_FONTS_DIR, bundled_font_available


@dataclass(frozen=True)
class EncoderChoice:
    name: str
    hardware: bool
    reason: str


def output_video_size(video: Path, profile: str = "platform") -> tuple[int, int]:
    width, height = video_size(video)
    if profile != "platform":
        return _even(width), _even(height)
    max_width, max_height = (1920, 1080) if width >= height else (1080, 1920)
    ratio = min(1.0, max_width / max(width, 1), max_height / max(height, 1))
    return _even(round(width * ratio)), _even(round(height * ratio))


@lru_cache(maxsize=1)
def available_video_encoders() -> frozenset[str]:
    try:
        result = run(["ffmpeg", "-hide_banner", "-encoders"])
    except (OSError, RuntimeError):
        return frozenset()
    names: set[str] = set()
    for line in str(result.stdout or "").splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0].startswith("V"):
            names.add(fields[1])
    return frozenset(names)


@lru_cache(maxsize=1)
def available_filters() -> frozenset[str]:
    try:
        result = run(["ffmpeg", "-hide_banner", "-filters"])
    except (OSError, RuntimeError):
        return frozenset()
    names: set[str] = set()
    for line in str(result.stdout or "").splitlines():
        fields = line.split()
        if len(fields) >= 2 and len(fields[0]) <= 4:
            names.add(fields[1])
    return frozenset(names)


@lru_cache(maxsize=16)
def _encoder_probe(name: str) -> tuple[bool, str]:
    if name not in available_video_encoders():
        return False, "当前 FFmpeg 未提供该编码器"
    try:
        with tempfile.TemporaryDirectory(prefix="ai-cutting-encoder-") as tmp:
            root = Path(tmp)
            subtitle = root / "probe.ass"
            subtitle.write_text(
                "[Script Info]\nScriptType: v4.00+\nPlayResX: 128\nPlayResY: 72\n"
                "[V4+ Styles]\n"
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding\n"
                "Style: Default,Noto Sans SC,18,&H00FFFFFF,&H00FFFFFF,&H00000000,"
                "&H00000000,0,0,0,0,100,100,0,0,1,1,0,2,4,4,4,1\n"
                "[Events]\n"
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
                "Effect, Text\n"
                "Dialogue: 0,0:00:00.00,0:00:00.20,Default,,0,0,0,,自检\n",
                encoding="utf-8",
            )
            output = root / "probe.mp4"
            choice = EncoderChoice(name, name != "libx264", "自检")
            command = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                # Some NVENC generations reject tiny frames even though the
                # encoder is otherwise healthy.  Use a small but universally
                # practical video size so the probe tests our real pipeline
                # instead of the device's minimum-dimension edge case.
                "color=c=black:s=320x180:r=60:d=0.25",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=44100:duration=0.25",
                "-vf",
                f"fps=30,scale=320:180:flags=lanczos,format=yuv420p,{subtitle_filter(subtitle)}",
                "-c:v",
                name,
                *_encoder_args(choice, "platform", 320, 180),
                "-c:a",
                "aac",
                "-b:a",
                "64k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(output),
            ]
            run(command)
            if not output.is_file() or output.stat().st_size < 512:
                return False, "编码器自检没有生成有效 MP4"
        return True, "缩放、30fps、音频、ASS 字幕与 MP4 自检通过"
    except (OSError, RuntimeError) as exc:
        lines = [
            line.strip()
            for line in str(exc).splitlines()
            if line.strip()
        ]
        if not lines:
            return False, exc.__class__.__name__
        # FFmpeg often puts the actionable driver or device error near the end.
        # Preserve both ends instead of showing only the generic command header.
        selected = lines[:2]
        if len(lines) > 2:
            selected.extend(lines[-2:])
        return False, " | ".join(dict.fromkeys(selected))[:700]


def encoder_self_test_results() -> list[dict[str, Any]]:
    system = platform.system().casefold()
    if system == "darwin":
        candidates = ("h264_videotoolbox", "libx264")
    elif system == "windows":
        candidates = ("h264_nvenc", "h264_qsv", "h264_amf", "libx264")
    else:
        candidates = ("h264_nvenc", "h264_qsv", "h264_vaapi", "libx264")
    results: list[dict[str, Any]] = []
    for name in candidates:
        passed, reason = _encoder_probe(name)
        results.append(
            {
                "encoder": name,
                "hardware": name != "libx264",
                "passed": passed,
                "reason": reason,
            }
        )
    return results


@lru_cache(maxsize=8)
def select_h264_encoder(preferred: str | None = None) -> EncoderChoice:
    override = str(preferred or os.environ.get("AI_CUTTING_VIDEO_ENCODER") or "").strip()
    if override and override.casefold() != "auto":
        if _encoder_probe(override)[0]:
            return EncoderChoice(override, override != "libx264", "由运行环境明确指定并通过编码自检")
        return EncoderChoice(
            "libx264",
            False,
            f"指定编码器 {override} 自检失败：{_encoder_probe(override)[1]}，已回退 CPU",
        )

    system = platform.system().casefold()
    if system == "darwin":
        candidates = ("h264_videotoolbox",)
    elif system == "windows":
        candidates = ("h264_nvenc", "h264_qsv", "h264_amf")
    else:
        candidates = ("h264_nvenc", "h264_qsv", "h264_vaapi")
    for candidate in candidates:
        if _encoder_probe(candidate)[0]:
            return EncoderChoice(candidate, True, f"{platform.system()} 平台硬件编码自检通过")
    cpu_ready, cpu_reason = _encoder_probe("libx264")
    if not cpu_ready:
        raise RuntimeError(f"没有可用的 H.264 编码器：{cpu_reason}")
    failures = "；".join(
        f"{name}: {_encoder_probe(name)[1]}" for name in candidates
    )
    return EncoderChoice(
        "libx264",
        False,
        f"{platform.system()} 硬件编码不可用，已回退 CPU。{failures}",
    )


def render_edited_video(
    video: Path,
    subtitle_ass: Path,
    output: Path,
    keep_segments: Iterable[Segment],
    *,
    profile: str = "platform",
    clean_output: Path | None = None,
    preferred_encoder: str | None = None,
) -> dict[str, Any]:
    """Cut, concatenate, lay out and encode from the original source in one FFmpeg run.

    When ``clean_output`` is supplied, FFmpeg splits the already-cut frame stream and
    creates the subtitle-free editor source alongside the final video. The final
    branch never reads or re-encodes the editor source.
    """

    output.parent.mkdir(parents=True, exist_ok=True)
    if clean_output is not None:
        clean_output.parent.mkdir(parents=True, exist_ok=True)
    encoder = select_h264_encoder(preferred_encoder)
    command, media = build_edited_render_command(
        video,
        subtitle_ass,
        output,
        list(keep_segments),
        profile=profile,
        clean_output=clean_output,
        encoder=encoder,
    )
    started = time.perf_counter()
    run(command)
    elapsed = time.perf_counter() - started
    return {
        "version": 1,
        "encoder": asdict(encoder),
        "profile": profile,
        "elapsed_seconds": round(elapsed, 3),
        "source": media,
        "output": {
            "width": output_video_size(video, profile)[0],
            "height": output_video_size(video, profile)[1],
            "clean_editor_source": bool(clean_output),
            "single_pass": True,
        },
    }


def render_clean_editor_source(
    video: Path,
    output: Path,
    keep_segments: Iterable[Segment],
    *,
    preferred_encoder: str | None = None,
) -> dict[str, Any]:
    """Create the subtitle-free editor source only when the editor asks for it."""
    output.parent.mkdir(parents=True, exist_ok=True)
    encoder = select_h264_encoder(preferred_encoder)
    media = probe_media(video)
    streams = [
        item for item in media.get("streams", []) if isinstance(item, dict)
    ]
    has_audio = any(item.get("codec_type") == "audio" for item in streams)
    segments = [item for item in keep_segments if item.duration > 0.03]
    if not segments:
        raise ValueError("精修源没有可保留的视频片段")
    width, height = output_video_size(video, "platform")
    parts: list[str] = []
    labels: list[str] = []
    for index, segment in enumerate(segments):
        parts.append(
            f"[0:v:0]trim=start={segment.start:.3f}:end={segment.end:.3f},"
            f"setpts=PTS-STARTPTS[v{index}]"
        )
        labels.append(f"[v{index}]")
        if has_audio:
            parts.append(
                f"[0:a:0]atrim=start={segment.start:.3f}:end={segment.end:.3f},"
                f"asetpts=PTS-STARTPTS[a{index}]"
            )
            labels.append(f"[a{index}]")
    concat_outputs = "[vcat][acat]" if has_audio else "[vcat]"
    parts.append(
        "".join(labels)
        + f"concat=n={len(segments)}:v=1:a={1 if has_audio else 0}"
        + concat_outputs
    )
    filters = _video_filters(
        width,
        height,
        "platform",
        video_frame_rate(video),
        hdr_tonemap=(
            _is_hdr(media)
            and {"zscale", "tonemap"}.issubset(available_filters())
        ),
    )
    parts.append(f"[vcat]{filters}[vout]")
    if has_audio:
        parts.append("[acat]anull[aout]")
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video),
        "-filter_complex",
        ";".join(parts),
        *_output_args(
            "[vout]",
            "[aout]" if has_audio else None,
            output,
            encoder,
            "platform",
            width,
            height,
            editor_source=True,
        ),
    ]
    started = time.perf_counter()
    run(command)
    return {
        "version": 1,
        "kind": "lazy_editor_source",
        "encoder": asdict(encoder),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "segment_count": len(segments),
        "output": str(output),
    }


def build_edited_render_command(
    video: Path,
    subtitle_ass: Path,
    output: Path,
    keep_segments: list[Segment],
    *,
    profile: str,
    clean_output: Path | None,
    encoder: EncoderChoice,
) -> tuple[list[str], dict[str, Any]]:
    media = probe_media(video)
    streams = [item for item in media.get("streams", []) if isinstance(item, dict)]
    has_audio = any(item.get("codec_type") == "audio" for item in streams)
    hdr_source = _is_hdr(media)
    hdr_tonemap = hdr_source and {"zscale", "tonemap"}.issubset(available_filters())
    source_fps = video_frame_rate(video)
    width, height = output_video_size(video, profile)
    segments = [item for item in keep_segments if item.duration > 0.03]
    if not segments:
        raise ValueError("剪辑时间轴没有可保留的视频片段")

    parts: list[str] = []
    concat_labels: list[str] = []
    for index, segment in enumerate(segments):
        parts.append(
            f"[0:v:0]trim=start={segment.start:.3f}:end={segment.end:.3f},"
            f"setpts=PTS-STARTPTS[v{index}]"
        )
        concat_labels.append(f"[v{index}]")
        if has_audio:
            parts.append(
                f"[0:a:0]atrim=start={segment.start:.3f}:end={segment.end:.3f},"
                f"asetpts=PTS-STARTPTS[a{index}]"
            )
            concat_labels.append(f"[a{index}]")

    concat_outputs = "[vcat][acat]" if has_audio else "[vcat]"
    parts.append(
        "".join(concat_labels)
        + f"concat=n={len(segments)}:v=1:a={1 if has_audio else 0}{concat_outputs}"
    )

    base_filters = _video_filters(
        width,
        height,
        profile,
        source_fps,
        hdr_tonemap=hdr_tonemap,
    )
    ass_filter = subtitle_filter(subtitle_ass)
    if clean_output is not None:
        parts.append(f"[vcat]{base_filters},split=2[vclean][vsubtitlebase]")
        parts.append(f"[vsubtitlebase]{ass_filter}[vfinal]")
        if has_audio:
            parts.append("[acat]asplit=2[aclean][afinal]")
    else:
        parts.append(f"[vcat]{base_filters},{ass_filter}[vfinal]")
        if has_audio:
            parts.append("[acat]anull[afinal]")

    command = ["ffmpeg", "-y", "-i", str(video), "-filter_complex", ";".join(parts)]
    command.extend(_output_args("[vfinal]", "[afinal]" if has_audio else None, output, encoder, profile, width, height))
    if clean_output is not None:
        command.extend(
            _output_args(
                "[vclean]",
                "[aclean]" if has_audio else None,
                clean_output,
                encoder,
                profile,
                width,
                height,
                editor_source=True,
            )
        )
    return command, _media_summary(media, hdr_tonemapped=hdr_tonemap)


def burn_subtitles(
    video: Path,
    subtitle_ass: Path,
    output: Path,
    profile: str = "platform",
    *,
    preferred_encoder: str | None = None,
) -> None:
    """Compatibility render for editor exports that already have a cut source."""

    output.parent.mkdir(parents=True, exist_ok=True)
    encoder = select_h264_encoder(preferred_encoder)
    width, height = output_video_size(video, profile)
    media = probe_media(video)
    hdr_tonemap = _is_hdr(media) and {"zscale", "tonemap"}.issubset(available_filters())
    filters = _video_filters(
        width,
        height,
        profile,
        video_frame_rate(video),
        hdr_tonemap=hdr_tonemap,
    )
    filter_chain = f"{filters},{subtitle_filter(subtitle_ass)}"
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video),
        "-vf",
        filter_chain,
        "-c:v",
        encoder.name,
        *_encoder_args(encoder, profile, width, height),
        "-c:a",
        "aac",
        "-b:a",
        _audio_bitrate(profile),
        "-movflags",
        "+faststart",
        str(output),
    ]
    run(command)


def _output_args(
    video_label: str,
    audio_label: str | None,
    output: Path,
    encoder: EncoderChoice,
    profile: str,
    width: int,
    height: int,
    *,
    editor_source: bool = False,
) -> list[str]:
    args = ["-map", video_label]
    if audio_label:
        args.extend(["-map", audio_label])
    args.extend(["-c:v", encoder.name])
    args.extend(_encoder_args(encoder, profile, width, height, editor_source=editor_source))
    if audio_label:
        args.extend(["-c:a", "aac", "-b:a", _audio_bitrate(profile)])
    args.extend(["-movflags", "+faststart", str(output)])
    return args


def _encoder_args(
    encoder: EncoderChoice,
    profile: str,
    width: int,
    height: int,
    *,
    editor_source: bool = False,
) -> list[str]:
    if encoder.name == "libx264":
        if editor_source:
            return ["-preset", "ultrafast", "-crf", "18"]
        if profile == "platform":
            return ["-preset", "veryfast", "-crf", "23", "-maxrate", "5M", "-bufsize", "10M"]
        if profile == "master":
            return ["-preset", "veryfast", "-crf", "18"]
        return ["-preset", "veryfast", "-crf", "20"]

    if editor_source:
        bitrate = "12M" if width * height <= 1920 * 1080 else "35M"
        return ["-b:v", bitrate]
    if profile == "platform":
        return ["-b:v", "4500k", "-maxrate", "5M", "-bufsize", "10M"]
    if profile == "master":
        bitrate = "18M" if width * height <= 1920 * 1080 else "45M"
        return ["-b:v", bitrate]
    return ["-b:v", "8M"]


def _video_filters(
    width: int,
    height: int,
    profile: str,
    source_fps: float,
    *,
    hdr_tonemap: bool = False,
) -> str:
    filters: list[str] = []
    if profile == "platform":
        filters.append("fps=30")
    elif profile == "master" and source_fps > 60.01:
        filters.append("fps=60")
    filters.append(f"scale={width}:{height}:flags=lanczos")
    if hdr_tonemap:
        filters.extend(
            [
                "zscale=t=linear:npl=100",
                "format=gbrpf32le",
                "zscale=p=bt709",
                "tonemap=tonemap=hable:desat=0",
                "zscale=t=bt709:m=bt709:r=tv",
                "format=yuv420p",
            ]
        )
    else:
        filters.append("format=yuv420p")
    return ",".join(filters)


def subtitle_filter(subtitle_ass: Path) -> str:
    ass_path = ffmpeg_filter_path(subtitle_ass)
    if bundled_font_available():
        fonts_path = ffmpeg_filter_path(BUNDLED_FONTS_DIR)
        return f"subtitles='{ass_path}':fontsdir='{fonts_path}'"
    return f"subtitles='{ass_path}'"


def _audio_bitrate(profile: str) -> str:
    if profile == "platform":
        return "128k"
    if profile == "master":
        return "192k"
    return "160k"


def _media_summary(media: dict[str, Any], *, hdr_tonemapped: bool = False) -> dict[str, Any]:
    video_stream = next(
        (
            item
            for item in media.get("streams", [])
            if isinstance(item, dict) and item.get("codec_type") == "video"
        ),
        {},
    )
    return {
        "codec": video_stream.get("codec_name"),
        "width": int(video_stream.get("width") or 0),
        "height": int(video_stream.get("height") or 0),
        "rotation": video_rotation(video_stream),
        "pixel_format": video_stream.get("pix_fmt"),
        "color_transfer": video_stream.get("color_transfer"),
        "color_primaries": video_stream.get("color_primaries"),
        "hdr": _is_hdr(media),
        "hdr_tonemapped": bool(hdr_tonemapped),
        "frame_rate": video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"),
        "duration": float((media.get("format") or {}).get("duration") or 0.0),
    }


def _is_hdr(media: dict[str, Any]) -> bool:
    video_stream = next(
        (
            item
            for item in media.get("streams", [])
            if isinstance(item, dict) and item.get("codec_type") == "video"
        ),
        {},
    )
    transfer = str(video_stream.get("color_transfer") or "").casefold()
    return transfer in {"smpte2084", "arib-std-b67"}


def _even(value: int) -> int:
    value = max(2, int(value))
    return value if value % 2 == 0 else value - 1

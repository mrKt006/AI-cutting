from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path

from safe_json import loads_json


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    tool = Path(str(cmd[0])).name or str(cmd[0])
    try:
        return subprocess.run(cmd, text=True, encoding="utf-8", errors="replace", capture_output=True, check=True)
    except OSError as exc:
        raise RuntimeError(f"{tool} 无法启动：{exc}") from exc
    except subprocess.CalledProcessError as exc:
        stderr_lines = [line.strip() for line in str(exc.stderr or "").splitlines() if line.strip()]
        stdout_lines = [line.strip() for line in str(exc.stdout or "").splitlines() if line.strip()]
        diagnostic = "\n".join((stderr_lines or stdout_lines)[-12:])
        if len(diagnostic) > 4000:
            diagnostic = diagnostic[-4000:]
        message = f"{tool} 执行失败（退出码 {exc.returncode}）"
        if diagnostic:
            message += ":\n" + diagnostic
        raise RuntimeError(message) from exc


def require_tool(name: str) -> None:
    try:
        run([name, "-version"])
    except (FileNotFoundError, RuntimeError) as exc:
        raise RuntimeError(f"Required tool not found or not working: {name}") from exc


def probe_media(path: Path) -> dict:
    result = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            # This form works with both current FFprobe releases and older
            # Windows bundles that reject `stream_side_data=rotation`.
            "-show_streams",
            "-show_format",
            str(path),
        ]
    )
    return loads_json(result.stdout, f"ffprobe output for {path}")


def media_duration(path: Path) -> float:
    data = probe_media(path)
    return float(data["format"]["duration"])


def video_size(path: Path) -> tuple[int, int]:
    data = probe_media(path)
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            width, height = int(stream["width"]), int(stream["height"])
            if abs(video_rotation(stream)) % 180 == 90:
                return height, width
            return width, height
    raise RuntimeError(f"No video stream found in {path}")


def video_rotation(stream: dict) -> int:
    """Return display rotation from ffprobe side data, normalized to degrees."""

    candidates = [
        stream.get("rotation"),
        *[
            item.get("rotation")
            for item in stream.get("side_data_list", [])
            if isinstance(item, dict)
        ],
    ]
    for candidate in candidates:
        try:
            return int(round(float(candidate)))
        except (TypeError, ValueError):
            continue
    return 0


def video_frame_rate(path: Path) -> float:
    """Return the source video FPS, preferring the average rate."""
    data = probe_media(path)
    for stream in data.get("streams", []):
        if stream.get("codec_type") != "video":
            continue
        for key in ("avg_frame_rate", "r_frame_rate"):
            value = str(stream.get(key) or "").strip()
            if not value or value in {"0/0", "N/A"}:
                continue
            try:
                rate = float(Fraction(value))
            except (ValueError, ZeroDivisionError):
                continue
            if rate > 0:
                return rate
    return 0.0


def ffmpeg_filter_path(path: Path) -> str:
    normalized = path.resolve().as_posix()
    normalized = normalized.replace(":", r"\:")
    normalized = normalized.replace("'", r"\'")
    return normalized

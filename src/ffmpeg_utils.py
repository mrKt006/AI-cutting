from __future__ import annotations

import os
import platform
import shutil
import subprocess
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any

from safe_json import loads_json


ROOT = Path(__file__).resolve().parents[1]
_MEDIA_TOOLS = {"ffmpeg", "ffprobe"}


def _tool_basename(value: str) -> str:
    return Path(value).stem.casefold()


def _platform_tool_dir() -> str:
    system = platform.system().casefold()
    if system == "windows":
        return "windows"
    if system == "darwin":
        return "macos"
    return "linux"


def _candidate_tool_dirs() -> list[Path]:
    # The project-managed copy must stay ahead of mutable package-manager
    # shims.  A WinGet/Homebrew upgrade must not silently change the runtime
    # used by an already validated AI-cutting installation.
    candidates: list[Path] = [
        ROOT / "tools" / "ffmpeg" / _platform_tool_dir(),
        ROOT / "tools" / "ffmpeg",
    ]
    configured = str(os.environ.get("AI_CUTTING_FFMPEG_DIR") or "").strip()
    if configured:
        candidates.append(Path(configured).expanduser())
    if platform.system().casefold() == "windows":
        local_app_data = Path(
            os.environ.get("LOCALAPPDATA")
            or Path.home() / "AppData" / "Local"
        )
        candidates.append(local_app_data / "Microsoft" / "WinGet" / "Links")
        packages = local_app_data / "Microsoft" / "WinGet" / "Packages"
        if packages.exists():
            candidates.extend(packages.glob("Gyan.FFmpeg_*/*/bin"))
            candidates.extend(packages.glob("BtbN.FFmpeg_*/*/bin"))
    else:
        candidates.extend(
            [
                Path("/opt/homebrew/bin"),
                Path("/usr/local/bin"),
                Path("/opt/local/bin"),
                Path("/usr/bin"),
            ]
        )
    for name in ("ffmpeg", "ffprobe"):
        resolved = shutil.which(name)
        if resolved:
            candidates.append(Path(resolved).resolve().parent)

    seen: set[str] = set()
    result: list[Path] = []
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        key = os.path.normcase(str(resolved))
        if key in seen:
            continue
        seen.add(key)
        result.append(resolved)
    return result


def _tool_path(directory: Path, name: str) -> Path:
    suffix = ".exe" if platform.system().casefold() == "windows" else ""
    return directory / f"{name}{suffix}"


def _probe_tool_pair(directory: Path) -> tuple[bool, str, str]:
    ffmpeg = _tool_path(directory, "ffmpeg")
    ffprobe = _tool_path(directory, "ffprobe")
    try:
        pair_exists = ffmpeg.is_file() and ffprobe.is_file()
    except OSError as exc:
        return False, "", f"媒体工具路径不可访问：{exc}"
    if not pair_exists:
        return False, "", "FFmpeg 与 FFprobe 必须来自同一目录"
    try:
        version = subprocess.run(
            [str(ffmpeg), "-version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            check=False,
        )
        probe = subprocess.run(
            [str(ffprobe), "-version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, "", f"媒体工具无法执行：{exc}"
    if version.returncode != 0 or probe.returncode != 0:
        detail = version.stderr or probe.stderr or version.stdout or probe.stdout
        return False, "", str(detail).strip().splitlines()[0][:180]
    first_line = str(version.stdout or "").strip().splitlines()
    return True, first_line[0] if first_line else "", ""


@lru_cache(maxsize=1)
def media_toolchain() -> dict[str, Any]:
    failures: list[dict[str, str]] = []
    for directory in _candidate_tool_dirs():
        ready, version, error = _probe_tool_pair(directory)
        if ready:
            managed_root = (ROOT / "tools" / "ffmpeg").resolve()
            try:
                managed = directory == managed_root or managed_root in directory.parents
            except OSError:
                managed = False
            return {
                "ready": True,
                "directory": str(directory),
                "ffmpeg": str(_tool_path(directory, "ffmpeg")),
                "ffprobe": str(_tool_path(directory, "ffprobe")),
                "version": version,
                "managed": managed,
                "error": "",
                "failures": failures,
            }
        if directory.exists():
            failures.append({"directory": str(directory), "error": error})
    return {
        "ready": False,
        "directory": "",
        "ffmpeg": "",
        "ffprobe": "",
        "version": "",
        "managed": False,
        "error": "未找到可配对且可执行的 FFmpeg / FFprobe",
        "failures": failures,
    }


def resolve_media_tool(name: str) -> str:
    normalized = _tool_basename(name)
    if normalized not in _MEDIA_TOOLS:
        return name
    toolchain = media_toolchain()
    if not toolchain.get("ready"):
        raise RuntimeError(str(toolchain.get("error") or "视频运行环境不可用"))
    return str(toolchain[normalized])


def clear_media_tool_cache() -> None:
    media_toolchain.cache_clear()


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    resolved_cmd = list(cmd)
    if resolved_cmd and _tool_basename(str(resolved_cmd[0])) in _MEDIA_TOOLS:
        resolved_cmd[0] = resolve_media_tool(str(resolved_cmd[0]))
    tool = Path(str(resolved_cmd[0])).name or str(resolved_cmd[0])
    try:
        return subprocess.run(
            resolved_cmd,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=True,
        )
    except OSError as exc:
        raise RuntimeError(f"{tool} 无法启动：{exc}") from exc
    except subprocess.CalledProcessError as exc:
        stderr_lines = [
            line.strip()
            for line in str(exc.stderr or "").splitlines()
            if line.strip()
        ]
        stdout_lines = [
            line.strip()
            for line in str(exc.stdout or "").splitlines()
            if line.strip()
        ]
        diagnostic = "\n".join((stderr_lines or stdout_lines)[-12:])
        if len(diagnostic) > 4000:
            diagnostic = diagnostic[-4000:]
        message = f"{tool} 执行失败（退出码 {exc.returncode}）"
        if diagnostic:
            message += ":\n" + diagnostic
        raise RuntimeError(message) from exc


def require_tool(name: str) -> None:
    try:
        command = (
            resolve_media_tool(name)
            if _tool_basename(name) in _MEDIA_TOOLS
            else name
        )
        run([command, "-version"])
    except (FileNotFoundError, RuntimeError) as exc:
        raise RuntimeError(f"必需工具不存在或无法运行：{name}") from exc


def probe_media(path: Path) -> dict:
    result = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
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

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _platform_name() -> str:
    system = platform.system().casefold()
    if system == "windows":
        return "windows"
    if system == "darwin":
        return "macos"
    return "linux"


def _tool(source: Path, name: str) -> Path:
    suffix = ".exe" if platform.system().casefold() == "windows" else ""
    return source / f"{name}{suffix}"


def _validate(source: Path) -> tuple[Path, Path]:
    ffmpeg = _tool(source, "ffmpeg")
    ffprobe = _tool(source, "ffprobe")
    if not ffmpeg.is_file() or not ffprobe.is_file():
        raise SystemExit("指定目录必须同时包含 FFmpeg 和 FFprobe")
    for tool in (ffmpeg, ffprobe):
        result = subprocess.run(
            [str(tool), "-version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode != 0:
            raise SystemExit(f"{tool.name} 无法执行：{result.stderr[:200]}")
    return ffmpeg, ffprobe


def main() -> int:
    parser = argparse.ArgumentParser(
        description="将一套可用的 FFmpeg/FFprobe 登记到 AI-cutting 项目运行目录。",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="同时包含 ffmpeg 与 ffprobe 的目录",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="复制二进制；默认优先创建链接，失败时自动复制",
    )
    args = parser.parse_args()
    if args.source_dir is None:
        print("Windows 可先运行：winget install Gyan.FFmpeg")
        print("macOS 可先运行：brew install ffmpeg")
        print("随后运行：python scripts/setup_ffmpeg.py --source-dir <bin目录>")
        return 0

    source = args.source_dir.expanduser().resolve()
    ffmpeg, ffprobe = _validate(source)
    target = ROOT / "tools" / "ffmpeg" / _platform_name()
    target.mkdir(parents=True, exist_ok=True)
    for tool in (ffmpeg, ffprobe):
        destination = target / tool.name
        destination.unlink(missing_ok=True)
        if args.copy:
            shutil.copy2(tool, destination)
            continue
        try:
            destination.symlink_to(tool)
        except OSError:
            shutil.copy2(tool, destination)
    print(f"已登记媒体工具：{target}")
    print("该目录被 Git 忽略，不会把二进制提交到仓库。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

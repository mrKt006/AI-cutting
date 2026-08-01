from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WINDOWS_COMPAT_VERSION = "7.1.1"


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


def _safe_extract(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as package:
        for member in package.infolist():
            target = (destination / member.filename).resolve()
            if target != destination and destination not in target.parents:
                raise SystemExit(f"FFmpeg 压缩包包含不安全路径：{member.filename}")
        package.extractall(destination)


def _find_tool_directory(root: Path) -> Path:
    for ffmpeg in root.rglob("ffmpeg.exe"):
        if (ffmpeg.parent / "ffprobe.exe").is_file():
            return ffmpeg.parent
    raise SystemExit("下载的 FFmpeg 包中没有找到配对的 ffmpeg.exe / ffprobe.exe")


def _download_windows_compatible() -> Path:
    winget = shutil.which("winget")
    if not winget:
        raise SystemExit("未找到 WinGet，无法自动下载项目固定版 FFmpeg")
    cache_root = ROOT / "tools" / "ffmpeg" / "downloads"
    cache_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ffmpeg-compatible-", dir=cache_root) as tmp:
        download_dir = Path(tmp)
        command = [
            winget,
            "download",
            "--id",
            "Gyan.FFmpeg",
            "--version",
            WINDOWS_COMPAT_VERSION,
            "--exact",
            "--architecture",
            "x64",
            "--download-directory",
            str(download_dir),
            "--accept-package-agreements",
            "--accept-source-agreements",
            "--disable-interactivity",
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "未知错误").strip()
            raise SystemExit(f"WinGet 下载 FFmpeg {WINDOWS_COMPAT_VERSION} 失败：{detail[-500:]}")
        archives = list(download_dir.glob("*.zip"))
        if len(archives) != 1:
            raise SystemExit("WinGet 下载完成，但没有找到唯一的 FFmpeg ZIP 包")
        extracted = download_dir / "extracted"
        extracted.mkdir()
        _safe_extract(archives[0], extracted)
        source = _find_tool_directory(extracted)
        # The temporary download is deleted on return, so materialize the
        # runtime before leaving this function.
        target = ROOT / "tools" / "ffmpeg" / _platform_name()
        _install_runtime(source, target, link=False, origin=f"winget:Gyan.FFmpeg@{WINDOWS_COMPAT_VERSION}")
    return target


def _install_runtime(source: Path, target: Path, *, link: bool, origin: str) -> None:
    ffmpeg, ffprobe = _validate(source)
    target.mkdir(parents=True, exist_ok=True)
    for tool in (ffmpeg, ffprobe):
        destination = target / tool.name
        destination.unlink(missing_ok=True)
        if link:
            destination.symlink_to(tool)
        else:
            shutil.copy2(tool, destination)

    for name in ("LICENSE", "README.txt"):
        source_file = source.parent / name
        if source_file.is_file():
            shutil.copy2(source_file, target / name)

    version = subprocess.run(
        [str(target / ffmpeg.name), "-version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    ).stdout.splitlines()
    manifest = {
        "schema": 1,
        "platform": _platform_name(),
        "origin": origin,
        "mode": "link" if link else "copy",
        "version": version[0] if version else "",
        "installed_at": datetime.now(timezone.utc).isoformat(),
    }
    (target / "runtime.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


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
        help="兼容旧命令；现在默认即复制二进制并固定版本",
    )
    parser.add_argument(
        "--link",
        action="store_true",
        help="只登记外部路径（不推荐；外部升级会改变项目运行时）",
    )
    parser.add_argument(
        "--install-compatible",
        action="store_true",
        help=f"Windows 自动下载并安装项目验证版 FFmpeg {WINDOWS_COMPAT_VERSION}",
    )
    args = parser.parse_args()
    if args.link and args.copy:
        parser.error("--link 与 --copy 不能同时使用")
    if args.install_compatible and args.source_dir is not None:
        parser.error("--install-compatible 与 --source-dir 不能同时使用")

    if args.install_compatible:
        if platform.system().casefold() != "windows":
            raise SystemExit("自动兼容版安装目前仅用于 Windows；macOS 请通过 --source-dir 登记 Homebrew FFmpeg")
        target = _download_windows_compatible()
        print(f"已安装项目固定版媒体工具：{target}")
        print("该目录被 Git 忽略，不会把二进制提交到仓库。")
        return 0

    if args.source_dir is None:
        print("Windows 推荐运行：python scripts/setup_ffmpeg.py --install-compatible")
        print("macOS 可先运行：brew install ffmpeg")
        print("随后运行：python scripts/setup_ffmpeg.py --source-dir <bin目录>")
        return 0

    source = args.source_dir.expanduser().resolve()
    target = ROOT / "tools" / "ffmpeg" / _platform_name()
    _install_runtime(source, target, link=args.link, origin=str(source))
    print(f"已登记媒体工具：{target}")
    print("该目录被 Git 忽略，不会把二进制提交到仓库。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

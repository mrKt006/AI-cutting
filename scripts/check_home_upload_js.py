from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from web.app import app  # noqa: E402


def main() -> int:
    response = TestClient(app).get("/")
    assert response.status_code == 200
    html = response.text
    scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.DOTALL)
    assert scripts
    for index, source in enumerate(scripts, start=1):
        result = subprocess.run(
            ["node", "--check"],
            input=source,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
        )
        assert result.returncode == 0, f"home script {index}: {result.stderr}"

    helper_match = re.search(
        r"const supportedVideoFilePattern = .*?;\s*"
        r"function isSupportedVideoFile\(file\) \{.*?^\s{4}\}",
        html,
        flags=re.DOTALL | re.MULTILINE,
    )
    assert helper_match, "upload file classifier not found"
    checks = """
const assert = (value, label) => { if (!value) throw new Error(label); };
assert(isSupportedVideoFile({name: "IMG_2584.MOV", type: ""}), "empty MIME MOV");
assert(isSupportedVideoFile({name: "clip.bin", type: "video/quicktime"}), "video MIME");
assert(isSupportedVideoFile({name: "clip.Mp4", type: "application/octet-stream"}), "mixed case extension");
assert(!isSupportedVideoFile({name: "notes.txt", type: "text/plain"}), "reject text");
"""
    result = subprocess.run(
        ["node", "-e", helper_match.group(0) + checks],
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert "droppedFiles.filter((file) => isSupportedVideoFile(file))" in html
    print("Home upload drag-and-drop check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

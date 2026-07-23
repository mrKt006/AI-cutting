from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=r"Using `httpx` with `starlette\.testclient` is deprecated.*")

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from web.app import app  # noqa: E402


SCRIPT_RE = re.compile(r"(?s)<script>\s*(.*?)\s*</script>")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get("/ai-lab")
    if response.status_code != 200:
        print(f"AI lab page returned HTTP {response.status_code}.")
        return 1

    html = response.text
    required = [
        'id="lab-source-video"',
        'data-prompt="candidate"',
        'data-prompt="caption"',
        "Pro · 语义编辑",
        "Flash · 最终字幕断句",
        "productionPrompts",
        "draftPrompts",
        "renderDecisions",
        "semantic_operations",
        "reviews",
    ]
    missing = [fragment for fragment in required if fragment not in html]
    if missing:
        print(f"AI lab page is missing required fragment(s): {', '.join(missing)}")
        return 1
    retired = [fragment for fragment in (">独立复核<", ">疑难复核<") if fragment in html]
    if retired:
        print(f"AI lab still exposes retired Markdown-stage tab(s): {', '.join(retired)}")
        return 1

    scripts = [match.group(1) for match in SCRIPT_RE.finditer(html)]
    if not scripts:
        print("AI lab page has no inline JavaScript to validate.")
        return 1

    with tempfile.TemporaryDirectory(prefix="ai-cutting-ai-lab-js-", dir=ROOT / "jobs") as tmp:
        for index, script in enumerate(scripts, start=1):
            script_path = Path(tmp) / f"ai-lab-{index}.js"
            script_path.write_text(script, encoding="utf-8")
            result = subprocess.run(
                ["node", "--check", str(script_path)],
                cwd=ROOT,
                text=True,
                capture_output=True,
            )
            print(f"AI lab script {index}: node --check {result.returncode}")
            if result.returncode:
                if result.stdout:
                    print(result.stdout.strip())
                if result.stderr:
                    print(result.stderr.strip())
                return 1

    print("AI lab JavaScript check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

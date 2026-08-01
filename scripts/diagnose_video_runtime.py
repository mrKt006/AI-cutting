from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ffmpeg_utils import media_toolchain  # noqa: E402
from render_video import encoder_self_test_results, select_h264_encoder  # noqa: E402


def main() -> int:
    toolchain = media_toolchain()
    result = {
        "toolchain": toolchain,
        "encoder_tests": encoder_self_test_results()
        if toolchain.get("ready")
        else [],
        "selected_encoder": (
            select_h264_encoder().__dict__
            if toolchain.get("ready")
            else {}
        ),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if toolchain.get("ready") else 1


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from asr_provider import _apply_inline_hotwords, _hotword_source


def main() -> int:
    request: dict = {}
    _apply_inline_hotwords(
        request,
        ["聚逗", "DeepSeek", "聚逗", "", "超过十个可见字符的业务词"],
    )
    context = json.loads(request["context"])
    assert context == {
        "hotwords": [
            {"word": "聚逗"},
            {"word": "DeepSeek"},
        ]
    }, context
    assert _hotword_source("", "", ["聚逗"]) == "inline_context"
    assert _hotword_source("table-id", "", ["聚逗"]) == "boosting_table_id"
    assert _hotword_source("", "table-name", ["聚逗"]) == "boosting_table_name"
    print("ASR inline hotword checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

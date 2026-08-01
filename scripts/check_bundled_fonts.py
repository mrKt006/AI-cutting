from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from font_assets import (  # noqa: E402
    BUNDLED_FONT_FAMILY,
    BUNDLED_FONT_PATH,
    load_pillow_font,
    resolved_font_family,
)
from style_presets import subtitle_to_ass_style  # noqa: E402
from subtitle_layout import build_layout_context  # noqa: E402


def main() -> int:
    assert BUNDLED_FONT_PATH.is_file(), "Bundled Chinese font is missing"
    assert BUNDLED_FONT_PATH.stat().st_size > 1_000_000
    assert (BUNDLED_FONT_PATH.parent / "OFL.txt").is_file()
    assert resolved_font_family("Microsoft YaHei") == BUNDLED_FONT_FAMILY
    assert resolved_font_family("SimHei") == BUNDLED_FONT_FAMILY
    assert load_pillow_font(BUNDLED_FONT_PATH, 64, bold=False).getname()[1] == "Regular"
    assert load_pillow_font(BUNDLED_FONT_PATH, 64, bold=True).getname()[1] == "Bold"

    style = {
        "font_family": "Microsoft YaHei",
        "font_size": 64,
        "bold": True,
        "margin_x": 80,
    }
    ass_style = subtitle_to_ass_style(style, 1080, 1920)
    assert f"Style: Default,{BUNDLED_FONT_FAMILY}," in ass_style
    context = build_layout_context(style, 1080, 1920)
    assert Path(context.font_path).resolve() == BUNDLED_FONT_PATH.resolve()
    assert context.font_fallback is False

    print("Bundled font consistency check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

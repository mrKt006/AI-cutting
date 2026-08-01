from __future__ import annotations

from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BUNDLED_FONTS_DIR = ROOT / "assets" / "fonts"
BUNDLED_FONT_PATH = BUNDLED_FONTS_DIR / "NotoSansSC-VF.ttf"
BUNDLED_FONT_FAMILY = "Noto Sans SC"

_LEGACY_CJK_FAMILIES = {
    "",
    "microsoft yahei",
    "微软雅黑",
    "雅黑",
    "simhei",
    "黑体",
    "simsun",
    "宋体",
    "pingfang sc",
    "苹方",
    "noto sans sc",
}


def bundled_font_available() -> bool:
    return BUNDLED_FONT_PATH.is_file()


def resolved_font_family(value: Any) -> str:
    family = " ".join(str(value or "").strip().split())
    if bundled_font_available() and family.casefold() in _LEGACY_CJK_FAMILIES:
        return BUNDLED_FONT_FAMILY
    return family or BUNDLED_FONT_FAMILY


def resolved_font_path(value: Any) -> Path | None:
    family = " ".join(str(value or "").strip().split())
    if bundled_font_available() and family.casefold() in _LEGACY_CJK_FAMILIES:
        return BUNDLED_FONT_PATH
    return None


def load_pillow_font(path: str | Path, size: int, *, bold: bool = False):
    from PIL import ImageFont

    font = ImageFont.truetype(str(path), size=size)
    if Path(path).resolve() == BUNDLED_FONT_PATH.resolve():
        try:
            font.set_variation_by_name("Bold" if bold else "Regular")
        except (AttributeError, OSError, ValueError):
            pass
    return font


def with_resolved_font(style: dict[str, Any] | None) -> dict[str, Any]:
    resolved = dict(style or {})
    resolved["font_family"] = resolved_font_family(resolved.get("font_family"))
    return resolved

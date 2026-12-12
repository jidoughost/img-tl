"""Font registry: logical name -> font file. No baked style; color/stroke/size
are supplied per region in the sidecar. Also supports direct file paths and
cross-platform system sans fallback when `--fonts` is omitted."""
from __future__ import annotations

import json
from pathlib import Path
from PIL import ImageFont

_DEFAULT_FONT_PATHS = (
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    # macOS
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    # Windows
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
)
_DEFAULT_FONT_NAMES = (
    "DejaVuSans.ttf",
    "DejaVuSans-Bold.ttf",
    "LiberationSans-Regular.ttf",
    "Arial.ttf",
    "arial.ttf",
    "segoeui.ttf",
)


def discover_default_font() -> Path | None:
    """Return an available system sans TrueType font path, or None."""
    for candidate in _DEFAULT_FONT_PATHS:
        p = Path(candidate)
        if p.is_file():
            return p.resolve()
    for name in _DEFAULT_FONT_NAMES:
        try:
            f = ImageFont.truetype(name, 12)
        except OSError:
            continue
        p = Path(f.path)
        if p.is_file():
            return p.resolve()
    return None


class FontRegistry:
    def __init__(self, mapping: dict, base_dir):
        self.mapping = dict(mapping)
        self.base_dir = Path(base_dir)

    @classmethod
    def from_json(cls, path) -> FontRegistry:
        path = Path(path)
        return cls(json.loads(path.read_text(encoding="utf-8")), base_dir=path.parent)

    def resolve(self, name: str | None) -> Path:
        if name in self.mapping:
            p = (self.base_dir / self.mapping[name]).resolve()
            if not p.exists():
                raise ValueError(f"font file for {name!r} not found: {p}")
            return p
        if name:
            direct = Path(name)
            if direct.is_file():
                return direct.resolve()
        if name in (None, "", "default"):
            default = discover_default_font()
            if default is not None:
                return default
            raise ValueError("no default system font found")
        raise ValueError(f"unknown font {name!r}; known: {sorted(self.mapping)}")


def resolve_font(font: str | None, registry: FontRegistry | None = None) -> Path:
    """Resolve `font` via `registry` if given, else as a direct file path or
    discovered system default font."""
    if registry is not None:
        return registry.resolve(font)
    if font and font != "default":
        direct = Path(font)
        if direct.is_file():
            return direct.resolve()
        raise ValueError(
            f"font {font!r} not found (no font registry provided and path does not exist)"
        )
    default = discover_default_font()
    if default is not None:
        return default
    raise ValueError("no font specified and no default system font found")

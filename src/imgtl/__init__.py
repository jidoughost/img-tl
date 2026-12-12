"""Translate text baked into images (menus, UI textures, banners, title art).

Pure ``PNG + sidecar -> exact-size PNG`` core: for each labeled text region it
crops, erases the source text (deterministic ``solid`` / ``edge-fill`` / ``clear``
or via a pluggable generative ``ImageProvider``), draws the replacement text
(deterministic TrueType ``render`` or in-context generation), and composites back
at the exact original box so image dimensions and surrounding art stay pixel-identical.
"""
from PIL import Image

from .detect import DraftRegion, FakeDetector, GeminiDetector, RegionDetector, detect_regions
from .fonts import FontRegistry, discover_default_font, resolve_font
from .inspect import fit_font_px, measure_source_ink, measure_text_ink, tighten_glyph_box
from .pipeline import RegionResult, translate_image, translate_region, verify_region_bounds
from .preview import PreviewResult, clean_plate, crop, preview_region
from .provider import CachingProvider, ImageProvider, NanoBananaProvider
from .review import build_review_html
from .sidecar import Region, Sidecar, load_sidecar, save_sidecar
from .workflow import (
    auto_style_sidecar,
    build_folder_review_html,
    collect_status,
    export_strings,
    import_strings,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CachingProvider",
    "DraftRegion",
    "FakeDetector",
    "FontRegistry",
    "GeminiDetector",
    "ImageProvider",
    "NanoBananaProvider",
    "PreviewResult",
    "Region",
    "RegionDetector",
    "RegionResult",
    "Sidecar",
    "auto_style_sidecar",
    "build_folder_review_html",
    "build_review_html",
    "clean_plate",
    "collect_status",
    "crop",
    "detect_regions",
    "discover_default_font",
    "export_strings",
    "fit_font_px",
    "import_strings",
    "load_sidecar",
    "measure_source_ink",
    "measure_text_ink",
    "preview_region",
    "resolve_font",
    "save_sidecar",
    "tighten_glyph_box",
    "to_image",
    "to_rgba",
    "translate_image",
    "translate_region",
    "verify_region_bounds",
]


def to_image(w: int, h: int, rgba: bytes) -> Image.Image:
    """Build an RGBA PIL image from a ``(w, h, rgba_bytes)`` triple."""
    return Image.frombytes("RGBA", (w, h), rgba)


def to_rgba(img: Image.Image) -> tuple[int, int, bytes]:
    """Return ``(w, h, rgba_bytes)`` for handing back to a texture encoder."""
    rgba = img.convert("RGBA")
    return rgba.width, rgba.height, rgba.tobytes()

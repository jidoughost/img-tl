"""Staged, cost-smart preview for the box-authoring loop. Stateless; caching
lives in the passed CachingProvider. The erase (clean plate) is billed once per
image+box and cached, so render-mode text/style tweaks re-render for free. Each
PreviewResult is flagged 'free' or 'billed'."""
from __future__ import annotations

import base64
from dataclasses import dataclass, replace

from .pipeline import (
    _clean_plate,
    _plate_resample_filter,
    _prepare_erase_chroma,
    _to_png,
    translate_region,
)


@dataclass
class PreviewResult:
    region_id: str
    method: str
    box: tuple[int, int, int, int]
    png_b64: str
    cost: str  # "free" | "billed"

    def to_dict(self) -> dict:
        return {
            "region_id": self.region_id,
            "method": self.method,
            "box": list(self.box),
            "png_b64": self.png_b64,
            "cost": self.cost,
        }

    @classmethod
    def from_dict(cls, d: dict) -> PreviewResult:
        return cls(
            region_id=d["region_id"],
            method=d["method"],
            box=tuple(d["box"]),
            png_b64=d["png_b64"],
            cost=d["cost"],
        )


def _png_b64(img) -> str:
    return base64.b64encode(_to_png(img)).decode("ascii")


def crop(image, box) -> bytes:
    """Raw PNG of the box crop — free, no model. For box-framing while dragging."""
    x, y, w, h = box
    return _to_png(image.convert("RGBA").crop((x, y, x + w, y + h)))


def clean_plate(image, region, provider) -> bytes:
    """PNG of the erased clean plate. Uses the exact same crop->chroma->upscale->erase
    path as the pipeline, so it pre-warms the erase cache key preview_region will reuse."""
    x, y, w, h = region.box
    orig = image.convert("RGBA").crop((x, y, x + w, y + h))
    chroma_png, _backdrop_rgb = _prepare_erase_chroma(orig, region)
    plate = _clean_plate(orig, chroma_png, region, provider).resize(
        orig.size,
        _plate_resample_filter(region),
    )
    return _to_png(plate)


def preview_region(image, region, provider, registry=None) -> PreviewResult:
    """Preview one region using region.method; cost from the provider's billed delta."""
    image = image.convert("RGBA")
    before = getattr(provider, "billed_calls", None)
    result = translate_region(image, region, provider, registry, [region.method])[0]
    if before is None:
        cost = "billed"
    else:
        cost = "billed" if provider.billed_calls > before else "free"
    box = result.paste_box or region.box
    return PreviewResult(
        region_id=result.region_id,
        method=result.method,
        box=tuple(box),
        png_b64=_png_b64(result.crop),
        cost=cost,
    )


def render_preview(image, region, provider, registry) -> PreviewResult:
    return preview_region(image, replace(region, method="render"), provider, registry)


def nano_preview(image, region, provider, strategy="nano-oneshot") -> PreviewResult:
    return preview_region(image, replace(region, method=strategy), provider, None)


def orientation_preview(
    image, region, provider, registry, orientation="horizontal"
) -> PreviewResult:
    """Preview the region rendered horizontally OR vertically (tategaki)."""
    return preview_region(
        image,
        replace(region, method="render", orientation=orientation),
        provider,
        registry,
    )


def place_preview(
    image, region, provider, registry, target, orientation=None, font_px=None
) -> PreviewResult:
    """Preview the replacement inserted at a DIFFERENT box than it was extracted from."""
    r = replace(region, target=tuple(target))
    if orientation is not None:
        r = replace(r, orientation=orientation)
    if font_px is not None:
        r = replace(r, font_px=font_px)
    return preview_region(image, r, provider, registry)

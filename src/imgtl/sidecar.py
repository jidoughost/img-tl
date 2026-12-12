"""Sidecar JSON: per-image list of text regions + target translations."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from PIL import ImageColor

VALID_METHODS = {"render", "nano-oneshot", "nano-twostep"}
VALID_ERASE_METHODS = {"nano", "edge-fill", "clear", "solid"}
VALID_ALPHA_POLICIES = {"preserve", "replace"}
VALID_FIT_MODES = {"clip", "shrink"}
VALID_ALIGNS = {"left", "center", "right"}
VALID_ORIENTATIONS = {"horizontal", "vertical"}
VALID_ROTATIONS = {0, 90, 180, 270}


def _validate_rect(rect, region_id: str, field_name: str) -> tuple[int, int, int, int]:
    if (
        not isinstance(rect, (list, tuple))
        or len(rect) != 4
        or not all(isinstance(v, int) and not isinstance(v, bool) for v in rect)
    ):
        raise ValueError(f"region {region_id!r}: {field_name} must be 4 ints [x,y,w,h]")
    x, y, w, h = rect
    if w <= 0 or h <= 0:
        raise ValueError(f"region {region_id!r}: {field_name} width and height must be > 0")
    return (x, y, w, h)


@dataclass
class Region:
    id: str
    box: tuple[int, int, int, int]  # (x, y, w, h) — extraction/erase SOURCE
    jp: str
    en: str
    method: str = "render"
    candidates: list[str] | None = None
    font: str | None = None
    fill: str | None = None
    stroke: dict | None = None
    glow: dict | None = None          # {color, radius, strength} soft outer bloom
    align: str = "left"               # "left" | "center" | "right"
    orientation: str = "horizontal"   # "horizontal" | "vertical" (tategaki)
    font_px: int | None = None        # force this glyph size (else auto-fit)
    target: tuple[int, int, int, int] | None = None  # insertion box; None => insert at `box`
    erase_method: str = "nano"        # nano | edge-fill | clear | solid
    erase_color: str | None = None    # optional exact fill color for erase_method="solid"
    erase_notes: str = ""             # erase-only hint; never sent to the redraw model
    alpha_policy: str = "preserve"    # preserve | replace (fresh clean-plate/text alpha)
    upscale: int = 1                  # nearest-neighbor upscale factor for nano-* calls
    crisp: bool = False               # NEAREST downsample for nano-*; 1-bit un-AA text for render
    backdrop: str | None = None       # solid chroma-key backdrop color for transparent nano-*
    backdrop_tol: int = 28            # Euclidean RGB distance threshold for backdrop keying
    backdrop_despill: bool = True     # suppress chroma fringe on 1px edge pixels after keying
    pad_px: int = 0                   # inner padding inside box for render
    fit: str = "clip"                 # clip | shrink (step font_px down to prevent clipping)
    variation: int = 1                # pinned take index (>= 1) for nano-* logo redraws
    context_pad: int = 0              # surrounding px margin sent to nano-* (trimmed back to box)
    rotate: int = 0                   # CCW degrees (0|90|180|270) to orient crop upright before render/erase
    notes: str = ""

    def __post_init__(self):
        self.box = _validate_rect(self.box, self.id, "box")
        if self.target is not None:
            self.target = _validate_rect(self.target, self.id, "target")
        if self.method not in VALID_METHODS:
            raise ValueError(f"region {self.id!r}: method {self.method!r} not in {sorted(VALID_METHODS)}")
        if self.align not in VALID_ALIGNS:
            raise ValueError(f"region {self.id!r}: align {self.align!r} not in {sorted(VALID_ALIGNS)}")
        if self.orientation not in VALID_ORIENTATIONS:
            raise ValueError(
                f"region {self.id!r}: orientation {self.orientation!r} "
                f"not in {sorted(VALID_ORIENTATIONS)}"
            )
        if self.erase_method not in VALID_ERASE_METHODS:
            raise ValueError(
                f"region {self.id!r}: erase_method {self.erase_method!r} "
                f"not in {sorted(VALID_ERASE_METHODS)}"
            )
        if self.erase_color is not None:
            try:
                ImageColor.getrgb(self.erase_color)
            except ValueError as exc:
                raise ValueError(f"region {self.id!r}: invalid erase_color {self.erase_color!r}") from exc
        if self.alpha_policy not in VALID_ALPHA_POLICIES:
            raise ValueError(
                f"region {self.id!r}: alpha_policy {self.alpha_policy!r} "
                f"not in {sorted(VALID_ALPHA_POLICIES)}"
            )
        if isinstance(self.upscale, bool) or not isinstance(self.upscale, int) or self.upscale < 1:
            raise ValueError(f"region {self.id!r}: upscale must be an int >= 1")
        if not isinstance(self.crisp, bool):
            raise ValueError(f"region {self.id!r}: crisp must be a bool")
        if self.backdrop is not None:
            try:
                ImageColor.getrgb(self.backdrop)
            except ValueError as exc:
                raise ValueError(f"region {self.id!r}: invalid backdrop color {self.backdrop!r}") from exc
        if isinstance(self.backdrop_tol, bool) or not isinstance(self.backdrop_tol, int) or self.backdrop_tol < 0:
            raise ValueError(f"region {self.id!r}: backdrop_tol must be an int >= 0")
        if not isinstance(self.backdrop_despill, bool):
            raise ValueError(f"region {self.id!r}: backdrop_despill must be a bool")
        if isinstance(self.pad_px, bool) or not isinstance(self.pad_px, int) or self.pad_px < 0:
            raise ValueError(f"region {self.id!r}: pad_px must be an int >= 0")
        if self.fit not in VALID_FIT_MODES:
            raise ValueError(
                f"region {self.id!r}: fit {self.fit!r} not in {sorted(VALID_FIT_MODES)}"
            )
        if isinstance(self.variation, bool) or not isinstance(self.variation, int) or self.variation < 1:
            raise ValueError(f"region {self.id!r}: variation must be an int >= 1")
        if isinstance(self.context_pad, bool) or not isinstance(self.context_pad, int) or self.context_pad < 0:
            raise ValueError(f"region {self.id!r}: context_pad must be an int >= 0")
        if isinstance(self.rotate, bool) or self.rotate not in VALID_ROTATIONS:
            raise ValueError(
                f"region {self.id!r}: rotate {self.rotate!r} not in {sorted(VALID_ROTATIONS)}"
            )
        for c in self.candidates or []:
            if c not in VALID_METHODS:
                raise ValueError(f"region {self.id!r}: candidate {c!r} not in {sorted(VALID_METHODS)}")


@dataclass
class Sidecar:
    image: str
    regions: list[Region] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> Sidecar:
        return cls(image=d["image"], regions=[Region(**r) for r in d.get("regions", [])])

    def to_dict(self) -> dict:
        out = {"image": self.image, "regions": []}
        for r in self.regions:
            rd = asdict(r)
            rd["box"] = list(r.box)
            if r.target is not None:
                rd["target"] = list(r.target)
            # Always include required fields; filter empty/None from optional fields only
            required = {"id", "box", "jp", "en"}
            region_out = {k: v for k, v in rd.items() if k in required or v not in (None, "", [])}
            out["regions"].append(region_out)
        return out


def load_sidecar(path) -> Sidecar:
    return Sidecar.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def save_sidecar(sc: Sidecar, path) -> None:
    Path(path).write_text(json.dumps(sc.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

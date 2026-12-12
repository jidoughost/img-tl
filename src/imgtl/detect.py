"""Auto-detect text regions in an image: bounding box + best-effort source text
+ a render/nano method hint. Pluggable RegionDetector (Gemini now, custom/local
OCR via subclassing). Never emits translations — only source text & layout hints."""
from __future__ import annotations

import base64
import io
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

STYLE_TO_METHOD = {"flat": "render", "stylized": "nano-oneshot"}


def _first_json_array(text: str) -> str | None:
    """Return the first balanced top-level [...] substring, or None."""
    start = text.find("[")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return None


@dataclass
class DraftRegion:
    id: str
    box: tuple[int, int, int, int]      # (x, y, w, h) pixels
    jp: str
    method_hint: str = "nano-oneshot"
    orientation: str = "horizontal"     # "horizontal" | "vertical" (tategaki)
    font_px: int | None = None          # approx glyph size, px
    fill: str | None = None             # detected text color, "#RRGGBB"
    stroke: dict | None = None          # {"color": "#RRGGBB", "width": int} or None

    def to_dict(self) -> dict:
        d = {
            "id": self.id,
            "box": list(self.box),
            "jp": self.jp,
            "method_hint": self.method_hint,
            "orientation": self.orientation,
        }
        if self.font_px is not None:
            d["font_px"] = self.font_px
        if self.fill is not None:
            d["fill"] = self.fill
        if self.stroke is not None:
            d["stroke"] = self.stroke
        return d

    @classmethod
    def from_dict(cls, d: dict) -> DraftRegion:
        return cls(
            id=d["id"],
            box=tuple(d["box"]),
            jp=d.get("jp", ""),
            method_hint=d.get("method_hint", "nano-oneshot"),
            orientation=d.get("orientation", "horizontal"),
            font_px=d.get("font_px"),
            fill=d.get("fill"),
            stroke=d.get("stroke"),
        )


def _clamp_box(box_2d, w: int, h: int) -> tuple[int, int, int, int] | None:
    """[ymin,xmin,ymax,xmax] normalized 0-1000 -> pixel (x,y,w,h) clamped; None if empty."""
    ymin, xmin, ymax, xmax = box_2d
    x0 = max(0, min(w, round(xmin / 1000 * w)))
    y0 = max(0, min(h, round(ymin / 1000 * h)))
    x1 = max(0, min(w, round(xmax / 1000 * w)))
    y1 = max(0, min(h, round(ymax / 1000 * h)))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def parse_detection(text: str, size: tuple[int, int]) -> list[DraftRegion]:
    """Parse a detection model's reply (a JSON array, possibly fenced) into DraftRegions."""
    w, h = size
    arr = _first_json_array(text or "")
    if arr is None:
        return []
    try:
        items = json.loads(arr)
    except (ValueError, TypeError):
        return []
    out: list[DraftRegion] = []
    for it in items:
        try:
            box = _clamp_box(it["box_2d"], w, h)
            if box is None:
                continue
            method = STYLE_TO_METHOD.get(it.get("style"), "nano-oneshot")
            orient = "vertical" if it.get("orientation") == "vertical" else "horizontal"
            fp = it.get("font_px")
            fp = int(fp) if isinstance(fp, (int, float)) and not isinstance(fp, bool) else None
            fill = it.get("color") if isinstance(it.get("color"), str) else None
            oc = it.get("outline")
            stroke = (
                {"color": oc, "width": max(1, round((fp or box[3]) / 12))}
                if isinstance(oc, str)
                else None
            )
            out.append(
                DraftRegion(
                    id=f"r{len(out)}",
                    box=box,
                    jp=it.get("jp", ""),
                    method_hint=method,
                    orientation=orient,
                    font_px=fp,
                    fill=fill,
                    stroke=stroke,
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


_DETECT_PROMPT = (
    "Detect every distinct region of JAPANESE text in this image "
    "(title logo, subtitle banner/ribbon, menu labels, dialogue). For each, give a "
    "TIGHT bounding box that includes the whole text plus the banner/button/ribbon "
    "shape it sits on. Ignore English text and copyright lines. Return ONLY a JSON "
    'array; each item {"box_2d":[ymin,xmin,ymax,xmax], "jp":"...", '
    '"style":"flat"|"stylized", "orientation":"horizontal"|"vertical", '
    '"font_px":<approx glyph height in pixels>, "color":"#RRGGBB", '
    '"outline":"#RRGGBB"|null} with box_2d normalized to 0-1000. Set '
    '"orientation":"vertical" for tategaki (characters stacked top-to-bottom, '
    'columns read right-to-left), else "horizontal". "color" is the main text '
    'fill and "outline" its border/shadow color (null if none). Use "flat" for '
    'plain readable menu text on a simple background and "stylized" for logos or '
    "text fused into artwork."
)

_DETECT_SCHEMA = {
    "type": "object",
    "properties": {
        "regions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "box_2d": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "jp": {"type": "string"},
                    "style": {"type": "string", "enum": ["flat", "stylized"]},
                    "orientation": {
                        "type": "string",
                        "enum": ["horizontal", "vertical"],
                    },
                    "font_px": {"type": "integer"},
                    "color": {"type": "string"},
                    "outline": {"type": "string"},
                },
                "required": [
                    "box_2d",
                    "jp",
                    "style",
                    "orientation",
                    "font_px",
                    "color",
                    "outline",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["regions"],
    "additionalProperties": False,
}


class RegionDetector(ABC):
    @abstractmethod
    def detect(self, image_png: bytes) -> list[DraftRegion]: ...


class FakeDetector(RegionDetector):
    def __init__(self, regions):
        self.regions = list(regions)

    def detect(self, image_png: bytes) -> list[DraftRegion]:
        return list(self.regions)


def _interaction_text(interaction) -> str:
    for attr in ("output_text", "text"):
        v = getattr(interaction, attr, None)
        if v:
            return v
    parts = []
    for step in getattr(interaction, "steps", None) or []:
        parts.append(str(getattr(step, "content", "")))
    return "\n".join(parts)


class GeminiDetector(RegionDetector):
    def __init__(self, api_key: str, model: str = "gemini-3.5-flash"):
        self.api_key = api_key
        self.model = model
        self._client = None

    def _genai(self):
        if self._client is None:
            from google import genai  # lazy
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def detect(self, image_png: bytes) -> list[DraftRegion]:
        size = Image.open(io.BytesIO(image_png)).size
        client = self._genai()
        interaction = client.interactions.create(
            model=self.model,
            input=[
                {"type": "text", "text": _DETECT_PROMPT},
                {
                    "type": "image",
                    "data": base64.b64encode(image_png).decode("ascii"),
                    "mime_type": "image/png",
                },
            ],
        )
        return parse_detection(_interaction_text(interaction), size)


def _to_png_bytes(image) -> bytes:
    if isinstance(image, bytes):
        return image
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    buf = io.BytesIO()
    image.convert("RGBA").save(buf, "PNG")
    return buf.getvalue()


def detect_regions(image, detector: RegionDetector) -> list[DraftRegion]:
    """Detect draft regions in a PIL image / path / PNG bytes."""
    return detector.detect(_to_png_bytes(image))

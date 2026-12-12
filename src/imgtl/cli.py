"""CLI: translate an image (or directory) against its sibling `.tl.json`, or detect text regions."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from PIL import Image

from .detect import GeminiDetector, detect_regions
from .fonts import FontRegistry
from .pipeline import translate_image, verify_region_bounds
from .provider import CachingProvider, ImageProvider, NanoBananaProvider
from .review import build_review_html
from .sidecar import Region, Sidecar, load_sidecar, save_sidecar

DEFAULT_ENV = Path.home() / ".config" / "img-tl" / ".env"

DEFAULT_NANO_MODEL = "gemini-3-pro-image"
DEFAULT_NANO_ERASE_MODEL = "gemini-3.1-flash-image"
DEFAULT_DETECT_MODEL = "gemini-3.5-flash"


def load_env(path=None) -> dict[str, str]:
    path = Path(path) if path else DEFAULT_ENV
    env: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1]
            env[k] = v
    return env


def _resolve_setting(explicit: str | None, key: str, env: dict[str, str], default: str | None = None) -> str | None:
    """Precedence: explicit CLI flag > process environment > .env file > default."""
    if explicit:
        return explicit
    return os.environ.get(key) or env.get(key) or default


class _MissingApiKeyProvider(ImageProvider):
    """Placeholder provider when GEMINI_API_KEY is unset.

    Offline pipelines (method='render' with erase_method in {'clear', 'edge-fill', 'solid'})
    never invoke the provider and succeed without credentials; any region that
    actually requests a Gemini erase or edit fails with a clear message.
    """

    def __init__(self, message: str):
        self.message = message

    def erase(self, png: bytes, hint: str) -> bytes:
        raise SystemExit(self.message)

    def edit(self, png: bytes, prompt: str) -> bytes:
        raise SystemExit(self.message)


def build_provider(
    env: dict[str, str],
    cache_dir,
    *,
    edit_model: str | None = None,
    erase_model: str | None = None,
) -> ImageProvider:
    api_key = _resolve_setting(None, "GEMINI_API_KEY", env)
    if not api_key:
        return _MissingApiKeyProvider(
            "GEMINI_API_KEY not set; export GEMINI_API_KEY, add it to ~/.config/img-tl/.env, "
            "or pass --env"
        )
    inner = NanoBananaProvider(
        api_key=api_key,
        edit_model=_resolve_setting(edit_model, "NANO_MODEL", env, DEFAULT_NANO_MODEL),
        erase_model=_resolve_setting(erase_model, "NANO_ERASE_MODEL", env, DEFAULT_NANO_ERASE_MODEL),
    )
    return CachingProvider(inner, cache_dir)


def _resolve_image_path(target: Path) -> Path:
    target = Path(target)
    if target.name.endswith(".tl.json"):
        stem = target.name[: -len(".tl.json")]
        return target.with_name(f"{stem}.png")
    return target


def _sidecar_path(image_path: Path) -> Path:
    image_path = Path(image_path)
    return image_path.with_name(f"{image_path.stem}.tl.json")


def _output_path(image_path: Path) -> Path:
    image_path = Path(image_path)
    return image_path.with_name(f"{image_path.stem}.en.png")


def run_image(
    image_path,
    provider,
    registry,
    collect_candidates,
    review_path=None,
    *,
    verify: bool = False,
) -> Path:
    image_path = _resolve_image_path(image_path)
    sc = load_sidecar(_sidecar_path(image_path))
    original = Image.open(image_path).convert("RGBA")
    out_img, results = translate_image(original, sc, provider, registry, collect_candidates)
    if verify:
        _inside, outside = verify_region_bounds(original, out_img, sc)
        if outside > 0:
            raise SystemExit(
                f"{image_path.name}: verification failed ({outside} pixels changed outside declared regions)"
            )
    out_path = _output_path(image_path)
    out_img.save(out_path)
    if review_path:
        regions = {r.id: r for r in sc.regions}
        Path(review_path).write_text(build_review_html(results, regions), encoding="utf-8")
    return out_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="img-tl", description="Translate text baked into images.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "run-dir"):
        p = sub.add_parser(name)
        p.add_argument("target", help="Image (.png or .tl.json) or directory")
        p.add_argument("--candidates", action="store_true")
        p.add_argument("--no-cache", action="store_true")
        p.add_argument("--review")
        p.add_argument("--fonts")
        p.add_argument("--env")
        p.add_argument("--model", help="Override generative edit model ID")
        p.add_argument("--erase-model", help="Override generative erase model ID")
        p.add_argument("--verify", action="store_true", help="Fail if any pixel changed outside declared regions")
        if name == "run-dir":
            p.add_argument("-r", "--recursive", action="store_true", help="Walk subdirectories recursively")

    pd = sub.add_parser("detect", help="Detect source text regions in an image")
    pd.add_argument("target", help="Input PNG image path")
    pd.add_argument("--env")
    pd.add_argument("--detect-model", help="Override detection model ID")
    pd.add_argument("--write-sidecar", action="store_true", help="Write draft <image>.tl.json beside the PNG")

    args = ap.parse_args(argv)
    env = load_env(args.env)

    if args.cmd == "detect":
        api_key = _resolve_setting(None, "GEMINI_API_KEY", env)
        if not api_key:
            raise SystemExit(
                "GEMINI_API_KEY not set; export GEMINI_API_KEY, add it to ~/.config/img-tl/.env, "
                "or pass --env"
            )
        model = _resolve_setting(args.detect_model, "DETECT_MODEL", env, DEFAULT_DETECT_MODEL)
        target = Path(args.target)
        drafts = detect_regions(target, GeminiDetector(api_key=api_key, model=model))
        if args.write_sidecar:
            regions = [
                Region(
                    id=d.id,
                    box=d.box,
                    jp=d.jp,
                    en="",
                    method=d.method_hint,
                    orientation=d.orientation,
                    font_px=d.font_px,
                    fill=d.fill,
                    stroke=d.stroke,
                )
                for d in drafts
            ]
            save_sidecar(Sidecar(image=target.name, regions=regions), _sidecar_path(target))
        else:
            print(json.dumps([d.to_dict() for d in drafts], ensure_ascii=False, indent=2))
        return 0

    registry = FontRegistry.from_json(args.fonts) if args.fonts else None
    target = Path(args.target)
    cache_dir = (target if target.is_dir() else target.parent) / ".imgtl-cache"
    provider_kwargs = {}
    if args.model:
        provider_kwargs["edit_model"] = args.model
    if args.erase_model:
        provider_kwargs["erase_model"] = args.erase_model
    provider = build_provider(env, cache_dir, **provider_kwargs)
    if args.no_cache:
        provider = getattr(provider, "inner", provider)

    if args.cmd == "run":
        run_image(target, provider, registry, args.candidates, args.review, verify=args.verify)
    else:
        pattern = "**/*.png" if args.recursive else "*.png"
        for img in sorted(target.glob(pattern)):
            if img.name.endswith(".en.png") or not _sidecar_path(img).exists():
                continue
            review = None
            if args.review:
                rel = img.relative_to(target)
                review = (Path(args.review) / rel).with_suffix(".html")
                review.parent.mkdir(parents=True, exist_ok=True)
            run_image(img, provider, registry, args.candidates, review, verify=args.verify)
    return 0

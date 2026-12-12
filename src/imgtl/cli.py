"""CLI: end-to-end image localization workflow (detect, export/import strings,
auto-style, render with conservation verification, review sheets, and status)."""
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
from .workflow import (
    auto_style_sidecar,
    build_folder_review_html,
    collect_status,
    export_strings,
    import_strings,
    iter_sidecars,
)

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


def _resolve_setting(
    explicit: str | None, key: str, env: dict[str, str], default: str | None = None
) -> str | None:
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


def _output_path(image_path: Path, output_dir: Path | None = None, root_dir: Path | None = None) -> Path:
    image_path = Path(image_path)
    if output_dir is not None:
        out_root = Path(output_dir)
        if root_dir is not None:
            rel = image_path.relative_to(root_dir)
            dest = out_root / rel
        else:
            dest = out_root / image_path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        return dest
    return image_path.with_name(f"{image_path.stem}.en.png")


def _run_image_report(
    image_path,
    provider,
    registry,
    collect_candidates,
    review_path=None,
    *,
    verify: bool = False,
    output_dir: Path | None = None,
    root_dir: Path | None = None,
    skip_empty: bool = True,
    variations: int = 1,
) -> tuple[Path, dict]:
    image_path = _resolve_image_path(image_path)
    sc_path = _sidecar_path(image_path)
    sc = load_sidecar(sc_path)
    original = Image.open(image_path).convert("RGBA")

    hits_before = getattr(provider, "cache_hits", 0)
    misses_before = getattr(provider, "billed_calls", 0)

    out_img, results = translate_image(
        original,
        sc,
        provider,
        registry,
        collect_candidates,
        skip_empty=skip_empty,
        variations=variations,
    )
    cache_hits = getattr(provider, "cache_hits", 0) - hits_before
    cache_misses = getattr(provider, "billed_calls", 0) - misses_before

    changed_inside, changed_outside = verify_region_bounds(original, out_img, sc)
    rendered_ids = {r.region_id for r in results}
    regions_total = len(sc.regions)
    regions_rendered = len(rendered_ids)
    regions_skipped = regions_total - regions_rendered

    out_path = _output_path(image_path, output_dir=output_dir, root_dir=root_dir)
    verified_ok = changed_outside == 0
    report = {
        "schema": "img-tl.run/1",
        "ok": verified_ok,
        "image": str(image_path),
        "sidecar": str(sc_path),
        "output": str(out_path),
        "size": [out_img.width, out_img.height],
        "regions_total": regions_total,
        "regions_rendered": regions_rendered,
        "regions_skipped": regions_skipped,
        "changed_inside": changed_inside,
        "changed_outside": changed_outside,
        "verified": verified_ok if verify else None,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "review": str(review_path) if review_path else None,
    }
    if verify and not verified_ok:
        raise SystemExit(
            f"{image_path.name}: verification failed ({changed_outside} pixels changed outside declared regions)"
        )
    out_img.save(out_path)
    if review_path:
        regions = {r.id: r for r in sc.regions}
        Path(review_path).write_text(build_review_html(results, regions), encoding="utf-8")
    return out_path, report


def _format_run_summary(report: dict) -> str:
    ver = ""
    if report["verified"] is True:
        ver = " | verified=ok"
    elif report["verified"] is False:
        ver = " | verified=FAIL"
    return (
        f"{Path(report['image']).name} -> {Path(report['output']).name} | "
        f"regions={report['regions_rendered']}/{report['regions_total']} "
        f"(skipped={report['regions_skipped']}) | "
        f"pixels={report['changed_inside']} (outside={report['changed_outside']}) | "
        f"cache={report['cache_hits']}h/{report['cache_misses']}m{ver}"
    )


def run_image(
    image_path,
    provider,
    registry,
    collect_candidates,
    review_path=None,
    *,
    verify: bool = False,
    output_dir: Path | None = None,
    root_dir: Path | None = None,
    skip_empty: bool = True,
    variations: int = 1,
) -> Path:
    out_path, _report = _run_image_report(
        image_path,
        provider,
        registry,
        collect_candidates,
        review_path,
        verify=verify,
        output_dir=output_dir,
        root_dir=root_dir,
        skip_empty=skip_empty,
        variations=variations,
    )
    return out_path


def _drafts_to_sidecar(image_path: Path, drafts) -> Sidecar:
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
    return Sidecar(image=image_path.name, regions=regions)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="img-tl", description="Translate text baked into images.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # run / run-dir
    for name in ("run", "run-dir"):
        p = sub.add_parser(name)
        p.add_argument("target", help="Image (.png or .tl.json) or directory")
        p.add_argument("-o", "--output-dir", type=Path, help="Write clean original-filename PNGs into this directory")
        p.add_argument("--candidates", action="store_true")
        p.add_argument("--no-cache", action="store_true")
        p.add_argument("--review")
        p.add_argument("--fonts")
        p.add_argument("--env")
        p.add_argument("--model", help="Override generative edit model ID")
        p.add_argument("--erase-model", help="Override generative erase model ID")
        p.add_argument("--verify", action="store_true", help="Fail if any pixel changed outside declared regions")
        p.add_argument("--json", action="store_true", help="Emit machine-readable JSON run summary to stdout")
        p.add_argument(
            "--variations",
            type=int,
            default=1,
            help="Generate N cached takes per nano-* region for review comparison (pin winner via sidecar 'variation')",
        )
        p.add_argument(
            "--allow-empty",
            action="store_true",
            help="Process regions with empty 'en' instead of skipping untranslated regions",
        )
        if name == "run-dir":
            p.add_argument("-r", "--recursive", action="store_true", help="Walk subdirectories recursively")

    # detect / detect-dir
    pd = sub.add_parser("detect", help="Detect source text regions in one PNG")
    pd.add_argument("target", help="Input PNG image path")
    pd.add_argument("--env")
    pd.add_argument("--detect-model", help="Override detection model ID")
    pd.add_argument("--write-sidecar", action="store_true", help="Write draft <image>.tl.json beside the PNG")
    pd.add_argument("--auto-style", action="store_true", help="Run auto-style on detected render regions")

    pdd = sub.add_parser("detect-dir", help="Batch-detect text regions across a folder of PNGs")
    pdd.add_argument("target", help="Directory of input PNGs")
    pdd.add_argument("-r", "--recursive", action="store_true", help="Walk subdirectories recursively")
    pdd.add_argument("--overwrite", action="store_true", help="Overwrite existing .tl.json sidecars")
    pdd.add_argument("--auto-style", action="store_true", help="Run auto-style on detected render regions")
    pdd.add_argument("--env")
    pdd.add_argument("--detect-model", help="Override detection model ID")

    # export-strings / import-strings
    pe = sub.add_parser("export-strings", help="Export all sidecar strings under a folder to CSV or JSON")
    pe.add_argument("target", help="Sidecar file or directory")
    pe.add_argument("-o", "--output", required=True, type=Path, help="Output .csv or .json path")
    pe.add_argument("-r", "--recursive", action="store_true")

    pi = sub.add_parser("import-strings", help="Merge translated strings from CSV or JSON back into sidecars")
    pi.add_argument("target", help="Sidecar root directory")
    pi.add_argument("-i", "--input", required=True, type=Path, help="Input .csv or .json path")
    pi.add_argument("--overwrite-empty", action="store_true", help="Allow blank 'en' cells to clear existing text")

    # auto-style
    ps = sub.add_parser("auto-style", help="Sample source ink/plate, tighten boxes, and fit font_px offline")
    ps.add_argument("target", help="Sidecar (.tl.json), PNG, or directory")
    ps.add_argument("-r", "--recursive", action="store_true")
    ps.add_argument("--fonts", help="Optional fonts.json registry")
    ps.add_argument("--font", help="Font name or file path to apply")
    ps.add_argument("--plate-erase", choices=("solid", "edge-fill"), default="solid")
    ps.add_argument("--no-tighten", action="store_true", help="Do not shrink boxes around lettering")
    ps.add_argument("--force", action="store_true", help="Also convert nano-* regions to render + replace")

    # review-sheet
    pr = sub.add_parser("review-sheet", help="Build a folder-level Original vs. Translated HTML QA sheet")
    pr.add_argument("target", help="Sidecar directory")
    pr.add_argument("-o", "--output", required=True, type=Path, help="Output HTML file path")
    pr.add_argument("-r", "--recursive", action="store_true")
    pr.add_argument("--output-dir", type=Path, help="Directory holding rendered original-filename PNGs")

    # status
    pst = sub.add_parser("status", help="Show translation and render progress across sidecars")
    pst.add_argument("target", help="Sidecar file or directory")
    pst.add_argument("-r", "--recursive", action="store_true")
    pst.add_argument("--output-dir", type=Path, help="Directory holding rendered original-filename PNGs")
    pst.add_argument("--json", action="store_true", help="Emit JSON summary")

    args = ap.parse_args(argv)
    env = load_env(getattr(args, "env", None))

    if args.cmd in ("detect", "detect-dir"):
        api_key = _resolve_setting(None, "GEMINI_API_KEY", env)
        if not api_key:
            raise SystemExit(
                "GEMINI_API_KEY not set; export GEMINI_API_KEY, add it to ~/.config/img-tl/.env, "
                "or pass --env"
            )
        model = _resolve_setting(args.detect_model, "DETECT_MODEL", env, DEFAULT_DETECT_MODEL)
        detector = GeminiDetector(api_key=api_key, model=model)
        if args.cmd == "detect":
            target = Path(args.target)
            drafts = detect_regions(target, detector)
            if args.write_sidecar:
                sc = _drafts_to_sidecar(target, drafts)
                if args.auto_style:
                    sc = auto_style_sidecar(Image.open(target), sc)
                save_sidecar(sc, _sidecar_path(target))
            else:
                print(json.dumps([d.to_dict() for d in drafts], ensure_ascii=False, indent=2))
            return 0
        root = Path(args.target)
        pattern = "**/*.png" if args.recursive else "*.png"
        written = 0
        for img in sorted(root.glob(pattern)):
            if img.name.endswith(".en.png"):
                continue
            sc_path = _sidecar_path(img)
            if sc_path.exists() and not args.overwrite:
                continue
            drafts = detect_regions(img, detector)
            sc = _drafts_to_sidecar(img, drafts)
            if args.auto_style:
                sc = auto_style_sidecar(Image.open(img), sc)
            save_sidecar(sc, sc_path)
            written += 1
        print(f"wrote {written} sidecar(s)")
        return 0

    if args.cmd == "export-strings":
        count = export_strings(Path(args.target), args.output, recursive=args.recursive)
        print(f"exported {count} region(s) -> {args.output}")
        return 0

    if args.cmd == "import-strings":
        files, regs = import_strings(Path(args.target), args.input, overwrite_empty=args.overwrite_empty)
        print(f"updated {regs} region(s) across {files} sidecar(s)")
        return 0

    if args.cmd == "auto-style":
        registry = FontRegistry.from_json(args.fonts) if args.fonts else None
        target = Path(args.target)
        if target.is_file():
            sc_paths = [target if target.name.endswith(".tl.json") else _sidecar_path(target)]
        else:
            sc_paths = iter_sidecars(target, recursive=args.recursive)
        for sc_path in sc_paths:
            img_path = _resolve_image_path(sc_path)
            sc = load_sidecar(sc_path)
            styled = auto_style_sidecar(
                Image.open(img_path),
                sc,
                registry=registry,
                font=args.font,
                plate_erase=args.plate_erase,
                tighten_box=not args.no_tighten,
                force=args.force,
            )
            save_sidecar(styled, sc_path)
        print(f"auto-styled {len(sc_paths)} sidecar(s)")
        return 0

    if args.cmd == "review-sheet":
        html = build_folder_review_html(
            Path(args.target), recursive=args.recursive, output_dir=args.output_dir
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(html, encoding="utf-8")
        print(f"wrote review sheet -> {args.output}")
        return 0

    if args.cmd == "status":
        summary = collect_status(
            Path(args.target), recursive=args.recursive, output_dir=args.output_dir
        )
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(
                f"sidecars={summary['sidecars']} rendered={summary['rendered_files']} "
                f"regions={summary['translated_regions']}/{summary['total_regions']} translated "
                f"(untranslated={summary['untranslated_regions']})"
            )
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

    skip_empty = not args.allow_empty
    if args.cmd == "run":
        _out_path, report = _run_image_report(
            target,
            provider,
            registry,
            args.candidates,
            args.review,
            verify=args.verify,
            output_dir=args.output_dir,
            skip_empty=skip_empty,
            variations=args.variations,
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(_format_run_summary(report))
    else:
        pattern = "**/*.png" if args.recursive else "*.png"
        reports: list[dict] = []
        for img in sorted(target.glob(pattern)):
            if img.name.endswith(".en.png") or not _sidecar_path(img).exists():
                continue
            review = None
            if args.review:
                rel = img.relative_to(target)
                review = (Path(args.review) / rel).with_suffix(".html")
                review.parent.mkdir(parents=True, exist_ok=True)
            _out_path, report = _run_image_report(
                img,
                provider,
                registry,
                args.candidates,
                review,
                verify=args.verify,
                output_dir=args.output_dir,
                root_dir=target,
                skip_empty=skip_empty,
                variations=args.variations,
            )
            reports.append(report)
            if not args.json:
                print(_format_run_summary(report))
        if args.json:
            summary = {
                "schema": "img-tl.run-dir/1",
                "ok": all(r["ok"] for r in reports),
                "files_processed": len(reports),
                "regions_total": sum(r["regions_total"] for r in reports),
                "regions_rendered": sum(r["regions_rendered"] for r in reports),
                "regions_skipped": sum(r["regions_skipped"] for r in reports),
                "changed_inside": sum(r["changed_inside"] for r in reports),
                "changed_outside": sum(r["changed_outside"] for r in reports),
                "cache_hits": sum(r["cache_hits"] for r in reports),
                "cache_misses": sum(r["cache_misses"] for r in reports),
                "files": reports,
            }
            print(json.dumps(summary, indent=2))
    return 0

# img-tl

Translate text baked into images (menus, UI textures, banners, sprites, title art) with exact pixel-dimension preservation: **`PNG + sidecar.tl.json -> exact-size .en.png`**.

Every pixel outside declared regions stays bit-for-bit identical to the source image. Offline deterministic rendering (`method: "render"` with `erase_method` in `solid` / `edge-fill` / `clear`) requires **only Pillow** and zero API keys; optional generative erase/redraw plugs into Gemini (`img-tl[gemini]`) or any custom `ImageProvider` behind an atomic content-addressed disk cache. In sidecars and CLI flags, `nano` (`nano-oneshot` / `nano-twostep`) refers to this optional Gemini image model.

## Install

```bash
# Offline deterministic rendering + clean-plate erasing (Pillow only)
pip install img-tl

# With Gemini generative erase / redraw / region detection
pip install "img-tl[gemini]"
```

## Quick Start

Create a sibling `<image>.tl.json` beside `menu.png`:

```json
{
  "image": "menu.png",
  "regions": [
    {
      "id": "start",
      "box": [16, 12, 96, 20],
      "jp": "はじめから",
      "en": "NEW GAME",
      "method": "render",
      "erase_method": "solid",
      "fill": "#FFFFFF",
      "stroke": { "color": "#000000", "width": 1 },
      "align": "center",
      "fit": "shrink"
    }
  ]
}
```

### Offline workflow (no API key required)

```bash
# 1. Export all strings to one CSV (or JSON), translate the 'en' column, and merge back
img-tl export-strings assets/ -r -o strings.csv
img-tl import-strings assets/ -i strings.csv

# 2. Auto-style flat regions offline (sample source ink, tighten boxes, fit font_px)
img-tl auto-style assets/ -r --fonts fonts.json

# 3. Render clean original-filename PNGs into build/ with pixel-conservation verification
#    (untranslated en="" regions are skipped safely unless --allow-empty is passed)
img-tl run-dir assets/ -r -o build/ --fonts fonts.json --verify

# 4. Check progress and open the full-screen before/after visual QA sheet
img-tl status assets/ -r --output-dir build/
img-tl review-sheet assets/ -r --output-dir build/ -o review.html

# Single-image shortcut (writes menu.en.png beside input, or into -o dir; --json emits machine-readable summary):
img-tl run menu.png --verify --json
img-tl run menu.tl.json --fonts fonts.json --review review.html
```

### Optional: auto-detect regions with Gemini (`GEMINI_API_KEY` + `img-tl[gemini]`)

```bash
# Run before step 1 above if you want Gemini to draft <image>.tl.json sidecars from raw PNGs:
img-tl detect-dir assets/ -r --auto-style
```

Without `-o / --output-dir`, output is written to `<stem>.en.png` beside the input. `--fonts fonts.json` is optional (omit it to use built-in font defaults). Generative calls are cached under `.imgtl-cache/` by prompt and input hash, so identical re-runs and offline style tweaks avoid re-billing while prompt or source-image changes invoke the provider again.

## Logo & Stylized Art Workflow (Gemini)

Flat UI labels use deterministic `method: "render"`. Painted **title logos, emblems, and stylized banners** use Gemini (`nano-oneshot` or `nano-twostep`) with chroma-key transparency, surrounding art context, and multi-take review:

1. **Detect & auto-prep:** `img-tl detect title.png --write-sidecar --auto-style` marks stylized artwork as `method: "nano-oneshot"`. For transparent logos, `auto-style` automatically picks the safest chroma-key `backdrop` (`#00FF00` / `#FF00FF` / `#0000FF`), sets `alpha_policy: "replace"`, and adds `upscale: 2` or `4` for low-resolution pixel logos.
2. **Add art direction in `title.tl.json`:**
   ```json
   {
     "id": "title_logo",
     "box": [40, 24, 240, 96],
     "jp": "星海の戦記",
     "en": "CHRONICLES OF THE STAR SEA",
     "method": "nano-oneshot",
     "candidates": ["nano-oneshot", "nano-twostep"],
     "alpha_policy": "replace",
     "backdrop": "#FF00FF",
     "backdrop_despill": true,
     "upscale": 2,
     "context_pad": 16,
     "variation": 1,
     "notes": "Keep the metallic silver bevel, gold drop shadow, and arched sword-emblem framing; match the brush-lettering energy."
   }
   ```
3. **Generate multiple takes & compare side-by-side:**
   ```bash
   img-tl run title.png --candidates --variations 4 --review logo-takes.html
   ```
   Open `logo-takes.html` to compare `nano-oneshot#1..#4` and `nano-twostep#1..#4`. Every take is cached in `.imgtl-cache/`.
4. **Pin the winning take:** Set `"method": "nano-oneshot"` and `"variation": 3` (whichever take won) in `title.tl.json`. Future `img-tl run-dir assets/ -o build/ --verify` builds replay that exact cached logo deterministically (with `context_pad` trimmed back to `box` so `0` pixels change outside the logo region).

## Configuration (Optional — Only for Generative / Detect Calls)

Precedence: **CLI flags** (`--model`, `--erase-model`, `--detect-model`) > **environment variables** > **`--env` / `~/.config/img-tl/.env`** > defaults.

```env
GEMINI_API_KEY=...
NANO_MODEL=gemini-3-pro-image           # optional: generative redraw
NANO_ERASE_MODEL=gemini-3.1-flash-image # optional: generative clean-plate erase
DETECT_MODEL=gemini-3.5-flash           # optional: region detection
```

Offline runs (`method: "render"` with `erase_method` in `solid` / `edge-fill` / `clear`) succeed without `GEMINI_API_KEY`.

## Sidecar Reference (`<image>.tl.json`)

Required per region: `id`, `box` (`[x, y, w, h]`, `w > 0`, `h > 0`), `jp`, `en`.

| Field | Values / Type | Notes |
|---|---|---|
| `method` | `"render"` \| `"nano-oneshot"` \| `"nano-twostep"` | Default `"render"`. |
| `erase_method` | `"nano"` \| `"edge-fill"` \| `"clear"` \| `"solid"` | Default `"nano"`. `solid` uses perimeter median RGB (or `erase_color`); `edge-fill` interpolates a Coons patch from the 1px border; `clear` produces a transparent plate for sprites. |
| `erase_color` | `"#RRGGBB"` | Optional exact RGB color for `erase_method: "solid"`. |
| `erase_notes` | `string` | Erase-only context hint (never sent to the redraw model). |
| `alpha_policy` | `"preserve"` \| `"replace"` | Default `"preserve"` (reattaches source alpha). Use `"replace"` for transparent text sprites (`render`, or `nano-*` with `backdrop`). |
| `font` | registry name or file path | Optional. Resolves via `--fonts fonts.json`, direct `.ttf`/`.otf` path, or cross-platform system sans fallback. |
| `fill`, `stroke`, `glow` | color / `{color, width}` / `{color, radius, strength}` | Deterministic `render` styling. |
| `align` | `"left"` \| `"center"` \| `"right"` | Default `"left"`. |
| `orientation` | `"horizontal"` \| `"vertical"` | Supports right-to-left top-to-bottom *tategaki* columns (with automatic uniform glyph sizing across sibling vertical regions). |
| `rotate` | `0` \| `90` \| `180` \| `270` | Lossless CCW rotation (in degrees) to orient rotated/tate screen text upright before erase/render, then rotated back to exact `box`. |
| `font_px`, `pad_px`, `fit` | `int` / `int` / `"clip"` \| `"shrink"` | `fit: "shrink"` steps `font_px` down to a 5px floor until rasterized pixels fit inside `[pad_px, w - pad_px)`. |
| `crisp` | `bool` | 1-bit un-antialiased glyph rasterization for `render`; `NEAREST` downsample for `nano-*`. |
| `upscale` | `int >= 1` | Nearest-neighbor upscale before `nano-*` calls, downsampled back (`NEAREST` if `crisp`, else `BOX`). |
| `backdrop`, `backdrop_tol`, `backdrop_despill` | `"#RRGGBB"` / `int` / `bool` | Solid chroma-key backdrop for transparent `nano-*` sprites/logos, with 1px edge despill (`backdrop_despill: true`). |
| `context_pad` | `int >= 0` | Optional surrounding pixel margin sent to `nano-*` for seamless art/lighting continuity, trimmed back to exact `box` before pasting. |
| `variation` | `int >= 1` | Pinned take index for `nano-*` redraws (use `--variations N --review` to compare takes, then set `"variation": K` to lock in the winner). |
| `target` | `[x, y, w, h]` | Optional decoupled insertion box (wipe `box`, render replacement at `target`). |
| `candidates`, `notes` | `list[str]` / `string` | A/B candidate generation for `--candidates --review` HTML sheets; redraw hint for `nano-*`. |

## Python API

```python
from PIL import Image
import imgtl

sc = imgtl.load_sidecar("menu.tl.json")
img = Image.open("menu.png").convert("RGBA")
out, results = imgtl.translate_image(img, sc, provider=None, registry=None)
out.save("menu.en.png")
```

For interactive box-authoring loops and workbench integrations, see:
- `imgtl.detect_regions`, `imgtl.preview_region`, `imgtl.clean_plate`, `imgtl.crop`
- `imgtl.CachingProvider(inner, work_cache, read_only_dirs=[approved_cache])` (or `cache_dir=None` for strict read-only replay)
- `imgtl.verify_region_bounds(original, output, sidecar)` (`(changed_inside, changed_outside)`)
- `imgtl.measure_source_ink`, `imgtl.tighten_glyph_box`, `imgtl.measure_text_ink`, `imgtl.fit_font_px`

## Development

```bash
pip install -e ".[dev]"
pytest -q
ruff check src tests
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

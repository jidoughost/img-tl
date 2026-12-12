import json
import pytest
from PIL import Image
from imgtl.sidecar import Sidecar, Region, save_sidecar
from imgtl import cli


def test_load_env_parses_and_skips_comments(tmp_path):
    p = tmp_path / "gametl.env"
    p.write_text("# comment\nGEMINI_API_KEY=abc\n\nNANO_MODEL=m1\n")
    env = cli.load_env(p)
    assert env["GEMINI_API_KEY"] == "abc"
    assert env["NANO_MODEL"] == "m1"
    assert "# comment" not in env


def test_run_image_writes_exact_size_output(tmp_path, fake_provider):
    img = Image.new("RGBA", (16, 16), (0, 0, 255, 255))
    img_path = tmp_path / "menu.png"
    img.save(img_path)
    sc = Sidecar(image="menu.png", regions=[Region(id="a", box=(2, 2, 4, 4), jp="あ", en="A", method="nano-oneshot")])
    save_sidecar(sc, tmp_path / "menu.tl.json")

    out = cli.run_image(img_path, fake_provider, registry=None, collect_candidates=False)
    assert out.exists()
    result = Image.open(out)
    assert result.size == (16, 16)


def test_main_run_uses_injected_provider(tmp_path, fake_provider, monkeypatch):
    img = Image.new("RGBA", (16, 16), (0, 0, 255, 255))
    (tmp_path / "menu.png").write_bytes(b"")  # overwritten below
    img.save(tmp_path / "menu.png")
    sc = Sidecar(image="menu.png", regions=[Region(id="a", box=(2, 2, 4, 4), jp="あ", en="A", method="nano-oneshot")])
    save_sidecar(sc, tmp_path / "menu.tl.json")

    monkeypatch.setattr(cli, "build_provider", lambda env, cache_dir: fake_provider)
    rc = cli.main(["run", str(tmp_path / "menu.png"), "--review", str(tmp_path / "r.html")])
    assert rc == 0
    assert (tmp_path / "menu.en.png").exists()
    assert (tmp_path / "r.html").exists()


def test_main_run_dir_uses_injected_provider(tmp_path, fake_provider, monkeypatch):
    d = tmp_path / "images"
    d.mkdir()

    def make_image(name, size=(16, 16)):
        img = Image.new("RGBA", size, (0, 0, 255, 255))
        path = d / name
        img.save(path)
        return path

    # Two source PNGs, each with a sidecar.
    make_image("a.png")
    sc_a = Sidecar(image="a.png", regions=[Region(id="a", box=(2, 2, 4, 4), jp="あ", en="A", method="nano-oneshot")])
    save_sidecar(sc_a, d / "a.tl.json")

    make_image("b.png", size=(8, 8))
    sc_b = Sidecar(image="b.png", regions=[Region(id="b", box=(1, 1, 2, 2), jp="い", en="B", method="nano-oneshot")])
    save_sidecar(sc_b, d / "b.tl.json")

    # One PNG with no sidecar -- should be skipped entirely.
    make_image("c.png")

    # A stray already-translated output with no sidecar -- must not be
    # treated as a fresh input (would otherwise produce something.en.en.png).
    make_image("something.en.png")

    review_dir = tmp_path / "review"
    monkeypatch.setattr(cli, "build_provider", lambda env, cache_dir: fake_provider)
    rc = cli.main(["run-dir", str(d), "--review", str(review_dir)])
    assert rc == 0

    out_a = d / "a.en.png"
    out_b = d / "b.en.png"
    assert out_a.exists()
    assert Image.open(out_a).size == (16, 16)
    assert out_b.exists()
    assert Image.open(out_b).size == (8, 8)

    assert not (d / "c.en.png").exists()
    assert not (d / "something.en.en.png").exists()

    assert (review_dir / "a.html").exists()
    assert (review_dir / "b.html").exists()
    assert not (review_dir / "c.html").exists()


def _write_fonts_json(font_registry):
    fonts_json = font_registry.base_dir / "fonts.json"
    fonts_json.write_text(json.dumps(font_registry.mapping), encoding="utf-8")
    return fonts_json


def test_offline_render_run_and_run_dir_without_api_key(tmp_path, font_registry, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "DEFAULT_ENV", tmp_path / "does-not-exist.env")
    fonts_json = _write_fonts_json(font_registry)

    d = tmp_path / "assets"
    d.mkdir()

    # Region with erase_method="clear"
    img_clear = d / "sprite.png"
    Image.new("RGBA", (32, 16), (0, 0, 0, 0)).save(img_clear)
    save_sidecar(
        Sidecar(
            image="sprite.png",
            regions=[
                Region(
                    id="r1",
                    box=(2, 2, 28, 12),
                    jp="開始",
                    en="START",
                    method="render",
                    erase_method="clear",
                    alpha_policy="replace",
                    font="sans",
                )
            ],
        ),
        d / "sprite.tl.json",
    )

    # Region with erase_method="edge-fill"
    img_edge = d / "panel.png"
    Image.new("RGBA", (32, 16), (16, 32, 64, 255)).save(img_edge)
    save_sidecar(
        Sidecar(
            image="panel.png",
            regions=[
                Region(
                    id="r2",
                    box=(2, 2, 28, 12),
                    jp="設定",
                    en="OPT",
                    method="render",
                    erase_method="edge-fill",
                    font="sans",
                )
            ],
        ),
        d / "panel.tl.json",
    )

    # Single-image `run` works completely offline with no API key or --env
    rc = cli.main(["run", str(img_clear), "--fonts", str(fonts_json)])
    assert rc == 0
    assert (d / "sprite.en.png").exists()
    assert Image.open(d / "sprite.en.png").size == (32, 16)
    assert not (d / ".imgtl-cache").exists()

    # Directory `run-dir` also works completely offline for both clear & edge-fill
    (d / "sprite.en.png").unlink()
    rc = cli.main(["run-dir", str(d), "--fonts", str(fonts_json)])
    assert rc == 0
    assert (d / "sprite.en.png").exists()
    assert (d / "panel.en.png").exists()
    assert Image.open(d / "panel.en.png").size == (32, 16)
    assert not (d / ".imgtl-cache").exists()


@pytest.mark.parametrize(
    "region_kwargs",
    [
        {"method": "nano-oneshot"},
        {"method": "render", "erase_method": "nano", "font": "sans"},
    ],
)
def test_missing_api_key_fails_when_gemini_is_needed(
    tmp_path, font_registry, monkeypatch, region_kwargs
):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "DEFAULT_ENV", tmp_path / "does-not-exist.env")
    fonts_json = _write_fonts_json(font_registry)

    img_path = tmp_path / "need_api.png"
    Image.new("RGBA", (16, 16), (0, 0, 255, 255)).save(img_path)
    save_sidecar(
        Sidecar(
            image="need_api.png",
            regions=[Region(id="a", box=(2, 2, 4, 4), jp="あ", en="A", **region_kwargs)],
        ),
        tmp_path / "need_api.tl.json",
    )

    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        cli.main(["run", str(img_path), "--fonts", str(fonts_json)])


def test_dotted_filenames_sidecar_and_output_paths(tmp_path, font_registry, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "DEFAULT_ENV", tmp_path / "does-not-exist.env")
    fonts_json = _write_fonts_json(font_registry)

    d = tmp_path / "rom.v1"
    d.mkdir()
    img_path = d / "a.b.c.00055a.png"
    sidecar_path = d / "a.b.c.00055a.tl.json"
    out_path = d / "a.b.c.00055a.en.png"

    assert cli._sidecar_path(img_path) == sidecar_path
    assert cli._output_path(img_path) == out_path

    Image.new("RGBA", (32, 16), (0, 0, 0, 0)).save(img_path)
    save_sidecar(
        Sidecar(
            image=img_path.name,
            regions=[
                Region(
                    id="title",
                    box=(2, 2, 28, 12),
                    jp="開始",
                    en="START",
                    method="render",
                    erase_method="clear",
                    alpha_policy="replace",
                    font="sans",
                )
            ],
        ),
        sidecar_path,
    )

    # `run` on dotted filename
    rc = cli.main(["run", str(img_path), "--fonts", str(fonts_json)])
    assert rc == 0
    assert out_path.exists()
    assert Image.open(out_path).size == (32, 16)

    # `run-dir` on directory containing dotted filename
    out_path.unlink()
    review_dir = tmp_path / "review"
    rc = cli.main(["run-dir", str(d), "--fonts", str(fonts_json), "--review", str(review_dir)])
    assert rc == 0
    assert out_path.exists()
    assert Image.open(out_path).size == (32, 16)
    assert (review_dir / "a.b.c.00055a.html").exists()


def test_cli_run_direct_font_path_and_default_without_fonts_flag(tmp_path, font_registry, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "DEFAULT_ENV", tmp_path / "does-not-exist.env")

    direct_font = font_registry.resolve("sans")
    img_path = tmp_path / "direct.png"
    Image.new("RGBA", (40, 20), (10, 20, 30, 255)).save(img_path)
    save_sidecar(
        Sidecar(
            image="direct.png",
            regions=[
                Region(
                    id="r_direct",
                    box=(2, 2, 18, 16),
                    jp="あ",
                    en="OK",
                    method="render",
                    erase_method="solid",
                    font=str(direct_font),
                    pad_px=2,
                    fit="shrink",
                ),
                Region(
                    id="r_default",
                    box=(20, 2, 18, 16),
                    jp="い",
                    en="GO",
                    method="render",
                    erase_method="solid",
                    font=None,
                ),
            ],
        ),
        tmp_path / "direct.tl.json",
    )

    # No --fonts flag passed!
    rc = cli.main(["run", str(img_path)])
    assert rc == 0
    out_path = tmp_path / "direct.en.png"
    assert out_path.exists()
    assert Image.open(out_path).size == (40, 20)


def test_cli_run_accepts_tl_json_sidecar_directly(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "DEFAULT_ENV", tmp_path / "does-not-exist.env")

    for stem in ("menu", "a.b.00055a"):
        img_path = tmp_path / f"{stem}.png"
        sidecar_path = tmp_path / f"{stem}.tl.json"
        out_path = tmp_path / f"{stem}.en.png"

        Image.new("RGBA", (32, 16), (20, 20, 20, 255)).save(img_path)
        save_sidecar(
            Sidecar(
                image=img_path.name,
                regions=[
                    Region(
                        id="r1",
                        box=(2, 2, 28, 12),
                        jp="開始",
                        en="GO",
                        method="render",
                        erase_method="solid",
                    )
                ],
            ),
            sidecar_path,
        )

        rc = cli.main(["run", str(sidecar_path)])
        assert rc == 0
        assert out_path.exists()
        assert Image.open(out_path).size == (32, 16)

import json
import pytest
from imgtl.sidecar import (
    Sidecar, Region, load_sidecar, save_sidecar, VALID_METHODS,
    VALID_ERASE_METHODS, VALID_ALPHA_POLICIES,
)

GOOD = {
    "image": "menu.png",
    "regions": [
        {"id": "t", "box": [1, 2, 3, 4], "jp": "あ", "en": "A", "method": "render",
         "font": "menu_sans", "fill": "#FFFFFF", "align": "center"}
    ],
}


def test_from_dict_parses_region_fields():
    sc = Sidecar.from_dict(GOOD)
    assert sc.image == "menu.png"
    r = sc.regions[0]
    assert r.box == (1, 2, 3, 4)
    assert r.method == "render"
    assert r.fill == "#FFFFFF"
    assert r.candidates is None


def test_erase_notes_roundtrip_is_separate_from_redraw_notes(tmp_path):
    d = {
        "image": "x.png",
        "regions": [{
            "id": "a", "box": [0, 0, 1, 1], "jp": "あ", "en": "A",
            "erase_method": "edge-fill", "erase_notes": "blank panel only",
            "notes": "draw A in orange",
        }],
    }
    p = tmp_path / "x.tl.json"
    save_sidecar(Sidecar.from_dict(d), p)
    loaded = load_sidecar(p).regions[0]
    assert loaded.erase_method == "edge-fill"
    assert loaded.erase_notes == "blank panel only"
    assert loaded.notes == "draw A in orange"


def test_default_method_is_render():
    sc = Sidecar.from_dict({"image": "x.png", "regions": [{"id": "a", "box": [0, 0, 1, 1], "jp": "x", "en": "y"}]})
    assert sc.regions[0].method == "render"


def test_bad_method_rejected():
    d = {"image": "x.png", "regions": [{"id": "a", "box": [0, 0, 1, 1], "jp": "x", "en": "y", "method": "bogus"}]}
    with pytest.raises(ValueError, match="method"):
        Sidecar.from_dict(d)


def test_bad_box_rejected():
    d = {"image": "x.png", "regions": [{"id": "a", "box": [0, 0, 1], "jp": "x", "en": "y"}]}
    with pytest.raises(ValueError, match="box"):
        Sidecar.from_dict(d)


def test_valid_methods_constant():
    assert VALID_METHODS == {"render", "nano-oneshot", "nano-twostep"}
    assert VALID_ERASE_METHODS == {"nano", "edge-fill", "clear", "solid"}
    assert VALID_ALPHA_POLICIES == {"preserve", "replace"}


def test_bad_erase_method_rejected():
    d = {"image": "x.png", "regions": [{
        "id": "a", "box": [0, 0, 1, 1], "jp": "x", "en": "y",
        "erase_method": "magic",
    }]}
    with pytest.raises(ValueError, match="erase_method"):
        Sidecar.from_dict(d)


def test_alpha_policy_defaults_to_preserve_and_roundtrips_replace(tmp_path):
    assert Region(id="default", box=(0, 0, 1, 1), jp="x", en="y").alpha_policy == "preserve"
    sc = Sidecar(image="x.png", regions=[
        Region(id="sprite", box=(0, 0, 8, 8), jp="字", en="A",
               alpha_policy="replace"),
    ])
    path = tmp_path / "x.tl.json"
    save_sidecar(sc, path)
    assert load_sidecar(path).regions[0].alpha_policy == "replace"


def test_bad_alpha_policy_rejected():
    with pytest.raises(ValueError, match="alpha_policy"):
        Region(id="a", box=(0, 0, 1, 1), jp="x", en="y", alpha_policy="guess")


def test_roundtrip_file(tmp_path):
    p = tmp_path / "menu.tl.json"
    save_sidecar(Sidecar.from_dict(GOOD), p)
    sc = load_sidecar(p)
    assert sc.regions[0].box == (1, 2, 3, 4)
    assert json.loads(p.read_text())["regions"][0]["id"] == "t"


def test_empty_en_roundtrips(tmp_path):
    from imgtl.sidecar import Sidecar, save_sidecar, load_sidecar
    sc = Sidecar.from_dict({"image": "x.png", "regions": [{"id": "a", "box": [0, 0, 1, 1], "jp": "あ", "en": ""}]})
    p = tmp_path / "x.tl.json"
    save_sidecar(sc, p)
    loaded = load_sidecar(p)
    assert loaded.regions[0].en == ""
    assert loaded.regions[0].jp == "あ"
    assert loaded.regions[0].id == "a"


def test_retro_ergonomics_fields_roundtrip_and_validate(tmp_path):
    r = Region(
        id="r1",
        box=(0, 0, 16, 16),
        jp="開始",
        en="GO",
        method="nano-oneshot",
        erase_method="solid",
        erase_color="#222222",
        alpha_policy="replace",
        upscale=4,
        crisp=True,
        backdrop="#00FF00",
        backdrop_tol=24,
        backdrop_despill=False,
        pad_px=2,
        fit="shrink",
    )
    p = tmp_path / "retro.tl.json"
    save_sidecar(Sidecar(image="retro.png", regions=[r]), p)
    loaded = load_sidecar(p).regions[0]
    assert loaded.upscale == 4
    assert loaded.crisp is True
    assert loaded.backdrop == "#00FF00"
    assert loaded.backdrop_tol == 24
    assert loaded.backdrop_despill is False
    assert loaded.erase_color == "#222222"
    assert loaded.pad_px == 2
    assert loaded.fit == "shrink"
    assert loaded.erase_method == "solid"

    with pytest.raises(ValueError, match="upscale"):
        Region(id="a", box=(0, 0, 4, 4), jp="x", en="y", upscale=0)
    with pytest.raises(ValueError, match="backdrop"):
        Region(id="a", box=(0, 0, 4, 4), jp="x", en="y", backdrop="not-a-color")
    with pytest.raises(ValueError, match="backdrop_tol"):
        Region(id="a", box=(0, 0, 4, 4), jp="x", en="y", backdrop_tol=-1)
    with pytest.raises(ValueError, match="backdrop_despill"):
        Region(id="a", box=(0, 0, 4, 4), jp="x", en="y", backdrop_despill="yes")
    with pytest.raises(ValueError, match="erase_color"):
        Region(id="a", box=(0, 0, 4, 4), jp="x", en="y", erase_color="not-a-color")
    with pytest.raises(ValueError, match="pad_px"):
        Region(id="a", box=(0, 0, 4, 4), jp="x", en="y", pad_px=-1)
    with pytest.raises(ValueError, match="fit"):
        Region(id="a", box=(0, 0, 4, 4), jp="x", en="y", fit="stretch")

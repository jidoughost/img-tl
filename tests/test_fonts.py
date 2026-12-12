import json
import pytest
from imgtl.fonts import FontRegistry, discover_default_font, resolve_font


def test_resolve_returns_absolute_path(tmp_path):
    (tmp_path / "a.ttf").write_bytes(b"stub")
    reg = FontRegistry({"menu_sans": "a.ttf"}, base_dir=tmp_path)
    p = reg.resolve("menu_sans")
    assert p.name == "a.ttf" and p.is_absolute()


def test_unknown_name_errors(tmp_path):
    reg = FontRegistry({}, base_dir=tmp_path)
    with pytest.raises(ValueError, match="unknown font"):
        reg.resolve("nope")


def test_missing_file_errors(tmp_path):
    reg = FontRegistry({"x": "gone.ttf"}, base_dir=tmp_path)
    with pytest.raises(ValueError, match="not found"):
        reg.resolve("x")


def test_from_json(tmp_path):
    (tmp_path / "a.ttf").write_bytes(b"stub")
    (tmp_path / "fonts.json").write_text(json.dumps({"menu_sans": "a.ttf"}))
    reg = FontRegistry.from_json(tmp_path / "fonts.json")
    assert reg.resolve("menu_sans").name == "a.ttf"


def test_direct_font_path_without_registry(tmp_path):
    direct = tmp_path / "direct.ttf"
    direct.write_bytes(b"stub")
    assert resolve_font(str(direct), registry=None) == direct.resolve()
    reg = FontRegistry({}, base_dir=tmp_path)
    assert reg.resolve(str(direct)) == direct.resolve()


def test_default_font_fallback_without_registry():
    if discover_default_font() is None:
        pytest.skip("no system TrueType font available")
    p_none = resolve_font(None, registry=None)
    p_def = resolve_font("default", registry=None)
    assert p_none.is_file()
    assert p_def == p_none

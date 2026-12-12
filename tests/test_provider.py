from imgtl.provider import ImageProvider, CachingProvider


class CountingProvider(ImageProvider):
    def __init__(self):
        self.erase_calls = 0
        self.edit_calls = 0

    def cache_tag(self):
        return "counting-v1"

    def erase(self, png, hint):
        self.erase_calls += 1
        return b"ERASED:" + png

    def edit(self, png, prompt):
        self.edit_calls += 1
        return b"EDIT:" + prompt.encode() + b":" + png


def test_caching_avoids_second_call(tmp_path):
    inner = CountingProvider()
    prov = CachingProvider(inner, cache_dir=tmp_path)
    a = prov.erase(b"PNGBYTES", "erase all text")
    b = prov.erase(b"PNGBYTES", "erase all text")
    assert a == b == b"ERASED:PNGBYTES"
    assert inner.erase_calls == 1  # second served from cache


def test_cache_key_separates_ops_and_args(tmp_path):
    inner = CountingProvider()
    prov = CachingProvider(inner, cache_dir=tmp_path)
    prov.edit(b"P", "say A")
    prov.edit(b"P", "say B")   # different prompt -> new call
    prov.erase(b"P", "hint")   # different op -> new call
    assert inner.edit_calls == 2
    assert inner.erase_calls == 1


def test_cache_write_is_atomic_and_clean(tmp_path):
    inner = CountingProvider()
    prov = CachingProvider(inner, cache_dir=tmp_path)
    out = prov.erase(b"PNGBYTES", "hint")
    assert out == b"ERASED:PNGBYTES"
    files = list(tmp_path.iterdir())
    assert len(files) == 1                          # exactly one cache file
    assert not any(f.name.endswith(".tmp") for f in files)   # no temp residue
    assert files[0].read_bytes() == b"ERASED:PNGBYTES"       # complete + faithful
    assert prov.erase(b"PNGBYTES", "hint") == out            # served from cache
    assert inner.erase_calls == 1

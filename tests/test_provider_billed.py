from imgtl.provider import ImageProvider, CachingProvider


class Counter(ImageProvider):
    def cache_tag(self):
        return "counter-v1"

    def erase(self, png, hint):
        return b"E:" + png

    def edit(self, png, prompt):
        return b"X:" + png


def test_billed_calls_counts_only_misses(tmp_path):
    prov = CachingProvider(Counter(), cache_dir=tmp_path)
    assert prov.billed_calls == 0
    prov.erase(b"P", "h")           # miss -> +1
    assert prov.billed_calls == 1
    prov.erase(b"P", "h")           # hit -> unchanged
    assert prov.billed_calls == 1
    prov.edit(b"P", "prompt")       # miss -> +1
    assert prov.billed_calls == 2

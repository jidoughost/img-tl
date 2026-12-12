"""Image-gen provider behind a mockable interface, with an atomic on-disk cache
so expensive, non-deterministic model calls never re-bill on re-runs or A/B compares.

Talks to Gemini image models via the google-genai Interactions API
(`client.interactions.create`). Model IDs are configurable (see `cli.py`
defaults). Providers return raw PNG bytes; the pipeline resizes each result back
to the exact region box."""
from __future__ import annotations

import hashlib
import os
import uuid
from abc import ABC, abstractmethod
from pathlib import Path


class ImageProvider(ABC):
    @abstractmethod
    def erase(self, png: bytes, hint: str) -> bytes: ...

    @abstractmethod
    def edit(self, png: bytes, prompt: str) -> bytes: ...

    def cache_tag(self) -> str:
        return self.__class__.__name__


class CachingProvider(ImageProvider):
    def __init__(self, inner: ImageProvider, cache_dir):
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.billed_calls = 0

    def cache_tag(self) -> str:
        return self.inner.cache_tag()

    def _key(self, op: str, arg: str, png: bytes) -> Path:
        h = hashlib.sha256()
        for part in (op, self.inner.cache_tag(), arg):
            h.update(part.encode("utf-8"))
            h.update(b"\0")
        h.update(png)
        return self.cache_dir / f"{op}-{h.hexdigest()}.png"

    def _cached(self, op: str, arg: str, png: bytes, fn) -> bytes:
        key = self._key(op, arg, png)
        if key.exists():
            return key.read_bytes()
        self.billed_calls += 1
        out = fn(png, arg)
        tmp = key.with_name(f"{key.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
        try:
            tmp.write_bytes(out)
            os.replace(tmp, key)
        except Exception:
            if tmp.exists():
                tmp.unlink()
            raise
        return out

    def erase(self, png: bytes, hint: str) -> bytes:
        return self._cached("erase", hint, png, self.inner.erase)

    def edit(self, png: bytes, prompt: str) -> bytes:
        return self._cached("edit", prompt, png, self.inner.edit)


class NanoBananaProvider(ImageProvider):
    def __init__(self, api_key: str, edit_model: str, erase_model: str):
        self.api_key = api_key
        self.edit_model = edit_model
        self.erase_model = erase_model
        self._client = None

    def cache_tag(self) -> str:
        return f"nano:{self.edit_model}:{self.erase_model}"

    def _genai(self):
        if self._client is None:
            from google import genai  # lazy: only when actually calling the API
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _call(self, model: str, png: bytes, prompt: str) -> bytes:
        import base64
        client = self._genai()
        interaction = client.interactions.create(
            model=model,
            input=[
                {"type": "text", "text": prompt},
                {
                    "type": "image",
                    "data": base64.b64encode(png).decode("ascii"),
                    "mime_type": "image/png",
                },
            ],
        )
        out = getattr(interaction, "output_image", None)
        data = getattr(out, "data", None) if out is not None else None
        if not data:
            raise RuntimeError("image provider returned no image data")
        return base64.b64decode(data) if isinstance(data, str) else data

    def erase(self, png: bytes, hint: str) -> bytes:
        prompt = (
            f"Erase ALL text from this image and reconstruct the background "
            f"underneath it. Change nothing else. Context: {hint}"
        )
        return self._call(self.erase_model, png, prompt)

    def edit(self, png: bytes, prompt: str) -> bytes:
        return self._call(self.edit_model, png, prompt)

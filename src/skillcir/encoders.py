"""Optional OpenCLIP adapter; no model or optional dependency loads at import time.

Constructing ``OpenCLIPEncoder`` explicitly loads the requested pretrained model.
OpenCLIP may download public weights at that point.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Sequence

import numpy as np


class OpenCLIPEncoder:
    """Encode text and image paths into unit-normalized float32 arrays.

    ``pretrained`` must be an explicit public OpenCLIP pretrained tag or a local
    checkpoint path compatible with ``model_name``. Initialization is the only
    point at which this adapter asks OpenCLIP to load weights. ``encoder_id`` is
    descriptive metadata, not a guarantee that checkpoint contents are identical.
    """

    def __init__(
        self,
        model_name: str,
        pretrained: str,
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        for name, value in (
            ("model_name", model_name), ("pretrained", pretrained), ("device", device)
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        try:
            import open_clip
            import torch
        except ImportError as exc:
            raise ImportError(
                "OpenCLIPEncoder requires the optional open-clip-torch and torch packages"
            ) from exc

        self._torch = torch
        self.device = torch.device(device)
        self.batch_size = batch_size
        model, _, self._preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device, precision="fp32"
        )
        self._model = model.to(self.device).float().eval()
        self._tokenizer = open_clip.get_tokenizer(model_name)
        self.encoder_id = f"open_clip:{model_name}:{self._pretrained_id(pretrained)}"

    @staticmethod
    def _pretrained_id(pretrained: str) -> str:
        # Report local checkpoint paths as a short digest instead of the full path.
        if "/" in pretrained or "\\" in pretrained or Path(pretrained).is_file():
            digest = hashlib.sha256(pretrained.encode("utf-8")).hexdigest()[:12]
            return f"local:{digest}"
        return pretrained

    @staticmethod
    def _items(values: Sequence, label: str) -> list:
        if isinstance(values, (str, bytes, os.PathLike)):
            raise TypeError(f"{label} must be a sequence, not a single value")
        items = list(values)
        if not items:
            raise ValueError(f"{label} must not be empty")
        return items

    @staticmethod
    def _normalized(output, expected_rows: int) -> np.ndarray:
        array = np.asarray(output.detach().float().cpu().numpy(), dtype=np.float32)
        if array.ndim != 2 or array.shape[0] != expected_rows or array.shape[1] == 0:
            raise ValueError("Encoder output must have shape (batch_size, embedding_dimension)")
        if not np.isfinite(array).all():
            raise ValueError("Encoder output contains non-finite values")
        norms = np.linalg.norm(array.astype(np.float64), axis=1, keepdims=True)
        if (norms == 0).any():
            raise ValueError("Encoder output contains a zero-length embedding")
        return np.asarray(array / norms, dtype=np.float32)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Return embeddings in input order; reject empty or blank text input."""
        items = self._items(texts, "texts")
        if any(not isinstance(item, str) or not item.strip() for item in items):
            raise ValueError("Every text must be a non-empty string")
        batches = []
        with self._torch.inference_mode():
            for start in range(0, len(items), self.batch_size):
                batch = items[start : start + self.batch_size]
                tokens = self._tokenizer(batch).to(self.device)
                batches.append(self._normalized(self._model.encode_text(tokens), len(batch)))
        return np.concatenate(batches, axis=0)

    def encode_images(self, paths: Sequence[str | os.PathLike[str]]) -> np.ndarray:
        """Open RGB images, batch their transforms, and return input-order embeddings."""
        items = self._items(paths, "paths")
        if any(not isinstance(item, (str, os.PathLike)) or not os.fspath(item).strip()
               for item in items):
            raise ValueError("Every image path must be a non-empty string or PathLike")
        from PIL import Image

        batches = []
        with self._torch.inference_mode():
            for start in range(0, len(items), self.batch_size):
                batch = items[start : start + self.batch_size]
                tensors = []
                for path in batch:
                    with Image.open(path) as source:
                        rgb = source.convert("RGB")
                        try:
                            tensors.append(self._preprocess(rgb))
                        finally:
                            rgb.close()
                inputs = self._torch.stack(tensors).float().to(self.device)
                batches.append(self._normalized(self._model.encode_image(inputs), len(batch)))
        return np.concatenate(batches, axis=0)

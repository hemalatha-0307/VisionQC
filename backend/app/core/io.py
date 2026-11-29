"""Image loading. Syllabus: image decoding / colour spaces (BGR uint8 output)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class ImageLoadError(ValueError):
    """Raised when the input cannot be decoded as an image."""


def load_image(path_or_bytes: str | Path | bytes) -> np.ndarray:
    """Load an image as BGR uint8. Raises ImageLoadError for non-images."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        buffer = np.frombuffer(path_or_bytes, dtype=np.uint8)
        if buffer.size == 0:
            raise ImageLoadError("Empty file: cannot be decoded as an image.")
        img = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    else:
        path = Path(path_or_bytes)
        if not path.exists():
            raise ImageLoadError(f"File not found: {path}")
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if img is None:
        raise ImageLoadError("Could not decode input as an image (unsupported or corrupt format).")
    return img

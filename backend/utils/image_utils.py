"""Image processing helpers using Pillow and OpenCV."""

from __future__ import annotations

import io
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps


def ensure_rgb_image(image: Image.Image) -> Image.Image:
    """Convert any PIL Image mode cleanly to RGB while respecting EXIF orientation."""
    oriented = ImageOps.exif_transpose(image)
    if oriented.mode == "RGB":
        return oriented
    if oriented.mode in ("RGBA", "LA") or (oriented.mode == "P" and "transparency" in oriented.info):
        rgba = oriented.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    return oriented.convert("RGB")


def image_to_png_bytes(image: Image.Image) -> bytes:
    """Serialize a PIL Image into lossless PNG bytes."""
    rgb_image = ensure_rgb_image(image)
    buffer = io.BytesIO()
    rgb_image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def create_thumbnail(image: Image.Image, max_size: Tuple[int, int] = (512, 512)) -> Image.Image:
    """Create a high-quality Lanczos thumbnail preserving aspect ratio."""
    thumb = ensure_rgb_image(image).copy()
    thumb.thumbnail(max_size, Image.Resampling.LANCZOS)
    return thumb


def extract_dominant_colors(image: Image.Image, k: int = 4) -> list[str]:
    """Extract top k dominant hex colors from an image using OpenCV k-means."""
    rgb = ensure_rgb_image(image)
    small = rgb.resize((64, 64), Image.Resampling.BILINEAR)
    pixels = np.float32(np.asarray(small).reshape(-1, 3))

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    counts = np.bincount(labels.flatten(), minlength=k)
    ordered_indices = np.argsort(-counts)

    hex_colors: list[str] = []
    for idx in ordered_indices:
        r, g, b = [int(max(0, min(255, round(c)))) for c in centers[idx]]
        hex_colors.append(f"#{r:02X}{g:02X}{b:02X}")
    return hex_colors


def compute_image_sharpness(image: Image.Image) -> float:
    """Compute Laplacian variance as an objective sharpness indicator."""
    rgb = ensure_rgb_image(image)
    gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

"""Image storage, metadata extraction, and safe deletion service."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from PIL import Image

from backend.utils.image_utils import ensure_rgb_image, extract_dominant_colors, image_to_png_bytes
from backend.utils.validators import sanitize_filename

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SavedImageMetadata:
    """Metadata produced when a generated image is persisted to disk."""

    relative_path: str
    absolute_path: Path
    file_size_bytes: int
    dominant_colors: List[str]


class ImageService:
    """Handles safe PNG saving, loading, and deletion inside the output directory."""

    def __init__(self, output_directory: Path | str) -> None:
        self.output_directory = Path(output_directory).resolve()
        self.output_directory.mkdir(parents=True, exist_ok=True)

    def _resolve_safe_path(self, stored_path: str) -> Optional[Path]:
        """Resolve a stored relative or absolute path strictly within output_directory."""
        if not stored_path or not stored_path.strip():
            return None

        candidate = Path(stored_path)
        if not candidate.is_absolute():
            candidate = (self.output_directory / candidate).resolve()
        else:
            candidate = candidate.resolve()

        try:
            candidate.relative_to(self.output_directory)
        except ValueError:
            logger.warning("Blocked path access outside output_directory: %s", stored_path)
            return None

        return candidate

    def save_generated_image(
        self,
        image: Image.Image,
        garment_type: str,
        design_id: str,
    ) -> SavedImageMetadata:
        """Persist a generated PIL image as a PNG inside a dated subfolder."""
        clean_image = ensure_rgb_image(image)
        date_folder = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        target_dir = self.output_directory / date_folder
        target_dir.mkdir(parents=True, exist_ok=True)

        safe_garment = sanitize_filename(garment_type, default="garment")
        short_id = sanitize_filename(design_id[:8], default="id")
        filename = f"stylegen_{safe_garment}_{short_id}.png"
        absolute_path = (target_dir / filename).resolve()

        png_bytes = image_to_png_bytes(clean_image)
        absolute_path.write_bytes(png_bytes)

        dominant_colors = extract_dominant_colors(clean_image, k=4)
        relative_path = absolute_path.relative_to(self.output_directory).as_posix()

        return SavedImageMetadata(
            relative_path=relative_path,
            absolute_path=absolute_path,
            file_size_bytes=len(png_bytes),
            dominant_colors=dominant_colors,
        )

    def resolve_image_path(self, stored_path: str) -> Optional[Path]:
        """Return an existing Path for a stored image, or None if missing/unsafe."""
        resolved = self._resolve_safe_path(stored_path)
        if resolved and resolved.is_file():
            return resolved
        return None

    def load_image_bytes(self, stored_path: str) -> Optional[bytes]:
        """Read image bytes safely for Streamlit download buttons."""
        path = self.resolve_image_path(stored_path)
        if path is None:
            return None
        return path.read_bytes()

    def delete_image(self, stored_path: str) -> bool:
        """Safely delete an image file inside output_directory."""
        path = self.resolve_image_path(stored_path)
        if path is None:
            return False
        try:
            path.unlink()
            return True
        except OSError as exc:
            logger.warning("Failed to delete image %s: %s", path, exc)
            return False

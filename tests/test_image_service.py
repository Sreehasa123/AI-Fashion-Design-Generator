"""Tests for ImageService PNG saving, color extraction, and safe deletion."""

from PIL import Image

from backend.services.image_service import ImageService


def test_save_load_and_delete_image(tmp_path):
    service = ImageService(tmp_path / "generated_designs")
    sample_img = Image.new("RGBA", (128, 128), color=(181, 126, 220, 255))

    saved = service.save_generated_image(
        image=sample_img,
        garment_type="Anarkali Gown",
        design_id="12345678-abcd-ef00",
    )

    assert saved.absolute_path.is_file()
    assert saved.file_size_bytes > 0
    assert saved.relative_path.endswith(".png")
    assert len(saved.dominant_colors) == 4
    assert saved.dominant_colors[0].startswith("#")

    loaded_bytes = service.load_image_bytes(saved.relative_path)
    assert loaded_bytes is not None
    assert loaded_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    # Prevent path traversal outside output directory
    assert service.resolve_image_path("../../Windows/System32/drivers/etc/hosts") is None
    assert service.delete_image("../outside.png") is False

    # Safe deletion succeeds
    assert service.delete_image(saved.relative_path) is True
    assert service.resolve_image_path(saved.relative_path) is None

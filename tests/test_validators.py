"""Tests for input validation, dynamic garment rules, and upload checks."""

import io
from PIL import Image

from backend.utils.fashion_catalog import get_compatible_options, get_garments_for_collection
from backend.utils.validators import (
    MAX_CUSTOM_PROMPT_LENGTH,
    sanitize_filename,
    validate_design_inputs,
    validate_uploaded_image,
)


def _valid_anarkali_payload() -> dict:
    return {
        "collection": "Women",
        "garment_type": "Anarkali",
        "fabric": "Silk",
        "primary_color": "Lavender",
        "primary_color_hex": "#B57EDC",
        "secondary_color": "Gold",
        "secondary_color_hex": "#D4AF37",
        "occasion": "Wedding",
        "fashion_style": "Fusion",
        "sleeve_design": "Full Sleeves",
        "neck_design": "Round Neck",
        "pattern": "Embroidery",
        "fit_silhouette": "Flared",
        "presentation_mode": "Fashion Editorial Presentation",
        "custom_description": "Delicate golden embroidery with modern elegant silhouette.",
        "width": 1024,
        "height": 1024,
        "num_inference_steps": 4,
        "num_variations": 1,
    }


def test_valid_anarkali_payload_passes():
    result = validate_design_inputs(_valid_anarkali_payload())
    assert result.is_valid is True
    assert result.errors == []
    assert result.request is not None
    assert result.request.garment_type == "Anarkali"


def test_bottomwear_dynamic_options_and_validation():
    compat = get_compatible_options("Trousers")
    assert compat["supports_sleeves"] is False
    assert compat["supports_neck"] is False

    payload = {
        "collection": "Men",
        "garment_type": "Trousers",
        "fabric": "Linen",
        "primary_color": "Charcoal Grey",
        "primary_color_hex": "#3B3E45",
        "occasion": "Office",
        "fashion_style": "Minimalist",
        "sleeve_design": None,
        "neck_design": None,
        "pattern": "Plain",
        "fit_silhouette": "Slim Fit",
        "presentation_mode": "Product Photograph",
    }
    res = validate_design_inputs(payload)
    assert res.is_valid is True

    # Passing sleeve design for Trousers must fail validation
    bad_payload = dict(payload, sleeve_design="Full Sleeves")
    bad_res = validate_design_inputs(bad_payload)
    assert bad_res.is_valid is False
    assert any("not applicable" in err.lower() for err in bad_res.errors)


def test_rejects_incompatible_garment_and_neck_options():
    payload = _valid_anarkali_payload()
    payload["collection"] = "Men"  # Anarkali is not in Men's collection
    res = validate_design_inputs(payload)
    assert res.is_valid is False
    assert any("not valid for the 'Men' collection" in e for e in res.errors)

    suit_payload = {
        "collection": "Men",
        "garment_type": "Suit",
        "fabric": "Velvet",
        "primary_color": "Navy Blue",
        "occasion": "Party",
        "fashion_style": "Luxury",
        "sleeve_design": "Full Sleeves",
        "neck_design": "Off-Shoulder",  # incompatible with Suit
        "pattern": "Plain",
        "fit_silhouette": "Slim Fit",
    }
    suit_res = validate_design_inputs(suit_payload)
    assert suit_res.is_valid is False
    assert any("incompatible with Suit" in e for e in suit_res.errors)


def test_rejects_saree_options_on_tshirt():
    tshirt_payload = {
        "collection": "Men",
        "garment_type": "T-Shirt",
        "fabric": "Cotton",
        "primary_color": "Ivory White",
        "occasion": "Casual",
        "fashion_style": "Minimalist",
        "sleeve_design": "Half Sleeves",
        "neck_design": "Round Neck",
        "pattern": "Plain",
        "fit_silhouette": "Regular Fit",
        "saree_drape_style": "Classic Nivi Drape",
    }
    res = validate_design_inputs(tshirt_payload)
    assert res.is_valid is False
    assert any("Saree-specific" in e for e in res.errors)


def test_custom_prompt_length_and_safety():
    payload = _valid_anarkali_payload()
    payload["custom_description"] = "a" * (MAX_CUSTOM_PROMPT_LENGTH + 1)
    res = validate_design_inputs(payload)
    assert res.is_valid is False

    unsafe_payload = _valid_anarkali_payload()
    unsafe_payload["custom_description"] = "make it nsfw explicit"
    unsafe_res = validate_design_inputs(unsafe_payload)
    assert unsafe_res.is_valid is False
    assert any("disallowed term" in e.lower() for e in unsafe_res.errors)


def test_collection_garments_mapping():
    assert "Saree" in get_garments_for_collection("Women")
    assert "Sherwani" in get_garments_for_collection("Men")
    assert "Hoodie" in get_garments_for_collection("Unisex")


def test_uploaded_image_validation():
    img = Image.new("RGB", (64, 64), color=(180, 120, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    valid_bytes = buf.getvalue()

    ok, err = validate_uploaded_image(valid_bytes, "reference.png", max_size_mb=5)
    assert ok is True
    assert err is None

    ok_ext, err_ext = validate_uploaded_image(valid_bytes, "script.exe", max_size_mb=5)
    assert ok_ext is False
    assert "Unsupported image format" in err_ext

    ok_corrupt, err_corrupt = validate_uploaded_image(b"not an image", "bad.png", max_size_mb=5)
    assert ok_corrupt is False
    assert "not a valid image" in err_corrupt

    ok_size, err_size = validate_uploaded_image(b"x" * (2 * 1024 * 1024), "big.png", max_size_mb=1)
    assert ok_size is False
    assert "maximum allowed size" in err_size


def test_sanitize_filename():
    assert sanitize_filename("../../Evil Garment!@#") == "evil_garment"
    assert sanitize_filename("   ", default="fallback") == "fallback"

"""Tests for the intelligent fashion prompt generation engine."""

from backend.ai.prompt_builder import build_fashion_prompt
from backend.utils.validators import validate_design_inputs


def test_builds_detailed_anarkali_prompt():
    payload = {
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
        "custom_description": "Delicate golden floral embroidery on hem",
    }
    req = validate_design_inputs(payload).request
    assert req is not None

    built = build_fashion_prompt(req)
    prompt = built.positive_prompt.lower()
    assert "anarkali" in prompt
    assert "silk" in prompt
    assert "lavender" in prompt
    assert "gold" in prompt
    assert "wedding" in prompt
    assert "full sleeves" in prompt
    assert "round neck" in prompt
    assert "adult female fashion model" in prompt
    assert "delicate golden floral embroidery on hem" in prompt
    assert "watermark" in built.negative_prompt.lower()
    assert "extra limbs" in built.negative_prompt.lower()


def test_bottomwear_omits_sleeve_and_neck_phrases():
    payload = {
        "collection": "Women",
        "garment_type": "Palazzo",
        "fabric": "Georgette",
        "primary_color": "Ivory White",
        "occasion": "Party",
        "fashion_style": "Contemporary",
        "pattern": "Plain",
        "fit_silhouette": "Flared",
        "presentation_mode": "Product Photograph",
    }
    req = validate_design_inputs(payload).request
    assert req is not None

    built = build_fashion_prompt(req)
    assert "sleeves" not in built.positive_prompt.lower()
    assert "neckline" not in built.positive_prompt.lower()
    assert "palazzo" in built.positive_prompt.lower()


def test_saree_includes_drape_and_border_and_conflict_resolution():
    payload = {
        "collection": "Women",
        "garment_type": "Saree",
        "fabric": "Silk",
        "primary_color": "Crimson Red",
        "secondary_color": "Gold",
        "occasion": "Wedding",
        "fashion_style": "Traditional",
        "sleeve_design": "Half Sleeves",
        "neck_design": "Boat Neck",
        "pattern": "Plain",
        "fit_silhouette": "Regular Fit",
        "saree_drape_style": "Classic Nivi Drape",
        "saree_border_detail": "Zari Woven Border",
        "custom_description": "Subtle gold embroidery on pallu edge",
    }
    req = validate_design_inputs(payload).request
    assert req is not None

    built = build_fashion_prompt(req)
    assert "classic nivi drape" in built.positive_prompt.lower()
    assert "zari woven border" in built.positive_prompt.lower()
    assert len(built.conflicts_resolved) == 1

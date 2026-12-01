"""Fashion domain catalog and dynamic garment-compatibility rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


COLLECTIONS: Tuple[str, ...] = ("Women", "Men", "Unisex")

GARMENTS_BY_COLLECTION: Dict[str, Tuple[str, ...]] = {
    "Women": (
        "Saree",
        "Lehenga",
        "Anarkali",
        "Kurti",
        "Frock",
        "Maxi Dress",
        "Gown",
        "Crop Top",
        "Skirt",
        "Palazzo",
    ),
    "Men": (
        "Shirt",
        "T-Shirt",
        "Kurta",
        "Sherwani",
        "Suit",
        "Jacket",
        "Trousers",
    ),
    "Unisex": (
        "Hoodie",
        "Sweatshirt",
        "Oversized T-Shirt",
        "Casual Jacket",
    ),
}

FABRICS: Tuple[str, ...] = (
    "Silk",
    "Cotton",
    "Denim",
    "Chiffon",
    "Georgette",
    "Satin",
    "Linen",
    "Velvet",
    "Organza",
    "Crepe",
)

PRESET_COLORS: Dict[str, str] = {
    "Ivory White": "#F8F6F0",
    "Obsidian Black": "#1C1C21",
    "Lavender": "#B57EDC",
    "Gold": "#D4AF37",
    "Emerald Green": "#046307",
    "Royal Blue": "#2B4C8C",
    "Crimson Red": "#9E1B32",
    "Blush Pink": "#F2B8C6",
    "Champagne Beige": "#E5D3B3",
    "Navy Blue": "#1B2A4A",
    "Maroon": "#6D1A2B",
    "Sage Green": "#8DA38E",
    "Teal": "#186F78",
    "Mustard Yellow": "#D49B27",
    "Charcoal Grey": "#3B3E45",
    "Coral": "#E86F5C",
    "Plum Purple": "#5C2A5A",
    "Silver": "#C0C5CE",
}

OCCASIONS: Tuple[str, ...] = (
    "Wedding",
    "Engagement",
    "Party",
    "Casual",
    "Festival",
    "Office",
    "Traditional Event",
    "Fashion Show",
)

FASHION_STYLES: Tuple[str, ...] = (
    "Traditional",
    "Modern",
    "Western",
    "Indo-Western",
    "Minimalist",
    "Luxury",
    "Vintage",
    "Contemporary",
    "Fusion",
)

ALL_SLEEVE_DESIGNS: Tuple[str, ...] = (
    "Sleeveless",
    "Cap Sleeves",
    "Half Sleeves",
    "Three-Quarter Sleeves",
    "Full Sleeves",
    "Puff Sleeves",
    "Bell Sleeves",
)

ALL_NECK_DESIGNS: Tuple[str, ...] = (
    "Round Neck",
    "V-Neck",
    "Square Neck",
    "Boat Neck",
    "Sweetheart Neck",
    "High Neck",
    "Collared Neck",
    "Off-Shoulder",
)

PATTERNS: Tuple[str, ...] = (
    "Floral",
    "Geometric",
    "Abstract",
    "Stripes",
    "Polka Dots",
    "Embroidery",
    "Traditional Motifs",
    "Printed",
    "Plain",
    "Checks",
)

ALL_FITS: Tuple[str, ...] = (
    "Slim Fit",
    "Regular Fit",
    "Loose Fit",
    "A-Line",
    "Flared",
    "Bodycon",
    "Straight Cut",
    "Oversized",
)

SAREE_DRAPE_STYLES: Tuple[str, ...] = (
    "Classic Nivi Drape",
    "Contemporary Pleated Drape",
    "Lehenga-Style Drape",
    "Belted Fusion Drape",
)

SAREE_BORDER_DETAILS: Tuple[str, ...] = (
    "Zari Woven Border",
    "Embroidered Pallu",
    "Sequin Border",
    "Minimalist Clean Border",
)

PRESENTATION_MODES: Dict[str, str] = {
    "Fashion Editorial Presentation": (
        "professional luxury fashion editorial studio photograph featuring an adult fashion model "
        "in a poised full-length stance, soft directional studio lighting, clean minimalist backdrop"
    ),
    "Garment on a Mannequin": (
        "tailored garment displayed cleanly on a bespoke atelier dressmaker mannequin in a bright "
        "design studio, crisp lighting, sharp fabric detail"
    ),
    "Product Photograph": (
        "high-resolution commercial fashion product photograph on a clean neutral studio background, "
        "evenly lit garment showcase, true-to-life textile texture"
    ),
    "Front-View Garment Design": (
        "clear front-view full-length garment design presentation on an adult fashion model facing "
        "forward, symmetrical studio lighting, unobscured silhouette"
    ),
    "Full-Length Outfit Presentation": (
        "full-length head-to-hem luxury lookbook photograph on an adult fashion model showing complete "
        "outfit proportions and drape, neutral atelier background"
    ),
    "Clean Clothing-Focused Composition": (
        "clean clothing-focused studio composition highlighting garment construction, seams, pleats, "
        "and textile craftsmanship with minimal background distraction"
    ),
}


@dataclass(frozen=True)
class GarmentSpec:
    """Defines applicable customization options for a specific garment type."""

    garment_type: str
    supports_sleeves: bool
    sleeve_options: Tuple[str, ...]
    supports_neck: bool
    neck_options: Tuple[str, ...]
    fit_options: Tuple[str, ...]
    recommended_fabrics: Tuple[str, ...]
    supports_saree_details: bool = False
    sleeve_label: str = "Sleeve Design"
    neck_label: str = "Neck Design"


GARMENT_SPECS: Dict[str, GarmentSpec] = {
    # Women's Collection
    "Saree": GarmentSpec(
        garment_type="Saree",
        supports_sleeves=True,
        sleeve_options=ALL_SLEEVE_DESIGNS,
        supports_neck=True,
        neck_options=(
            "Round Neck",
            "V-Neck",
            "Square Neck",
            "Boat Neck",
            "Sweetheart Neck",
            "High Neck",
            "Off-Shoulder",
        ),
        fit_options=("Regular Fit", "Flared", "Straight Cut"),
        recommended_fabrics=("Silk", "Chiffon", "Georgette", "Organza", "Satin", "Cotton"),
        supports_saree_details=True,
        sleeve_label="Blouse Sleeve Design",
        neck_label="Blouse Neck Design",
    ),
    "Lehenga": GarmentSpec(
        garment_type="Lehenga",
        supports_sleeves=True,
        sleeve_options=ALL_SLEEVE_DESIGNS,
        supports_neck=True,
        neck_options=(
            "Round Neck",
            "V-Neck",
            "Square Neck",
            "Boat Neck",
            "Sweetheart Neck",
            "High Neck",
            "Off-Shoulder",
        ),
        fit_options=("Flared", "A-Line", "Regular Fit"),
        recommended_fabrics=("Silk", "Velvet", "Georgette", "Organza", "Satin", "Chiffon"),
        sleeve_label="Choli Sleeve Design",
        neck_label="Choli Neck Design",
    ),
    "Anarkali": GarmentSpec(
        garment_type="Anarkali",
        supports_sleeves=True,
        sleeve_options=ALL_SLEEVE_DESIGNS,
        supports_neck=True,
        neck_options=(
            "Round Neck",
            "V-Neck",
            "Square Neck",
            "Boat Neck",
            "Sweetheart Neck",
            "High Neck",
            "Collared Neck",
        ),
        fit_options=("Flared", "A-Line", "Regular Fit"),
        recommended_fabrics=("Silk", "Georgette", "Chiffon", "Organza", "Velvet", "Cotton"),
    ),
    "Kurti": GarmentSpec(
        garment_type="Kurti",
        supports_sleeves=True,
        sleeve_options=ALL_SLEEVE_DESIGNS,
        supports_neck=True,
        neck_options=(
            "Round Neck",
            "V-Neck",
            "Square Neck",
            "Boat Neck",
            "High Neck",
            "Collared Neck",
        ),
        fit_options=("Straight Cut", "A-Line", "Regular Fit", "Flared", "Loose Fit"),
        recommended_fabrics=("Cotton", "Linen", "Silk", "Georgette", "Crepe", "Chiffon"),
    ),
    "Frock": GarmentSpec(
        garment_type="Frock",
        supports_sleeves=True,
        sleeve_options=ALL_SLEEVE_DESIGNS,
        supports_neck=True,
        neck_options=(
            "Round Neck",
            "V-Neck",
            "Square Neck",
            "Boat Neck",
            "Sweetheart Neck",
            "Collared Neck",
            "Off-Shoulder",
        ),
        fit_options=("Flared", "A-Line", "Regular Fit"),
        recommended_fabrics=("Cotton", "Chiffon", "Organza", "Satin", "Crepe", "Linen"),
    ),
    "Maxi Dress": GarmentSpec(
        garment_type="Maxi Dress",
        supports_sleeves=True,
        sleeve_options=ALL_SLEEVE_DESIGNS,
        supports_neck=True,
        neck_options=ALL_NECK_DESIGNS,
        fit_options=("A-Line", "Flared", "Regular Fit", "Bodycon", "Loose Fit"),
        recommended_fabrics=("Chiffon", "Georgette", "Satin", "Crepe", "Cotton", "Linen"),
    ),
    "Gown": GarmentSpec(
        garment_type="Gown",
        supports_sleeves=True,
        sleeve_options=ALL_SLEEVE_DESIGNS,
        supports_neck=True,
        neck_options=(
            "Round Neck",
            "V-Neck",
            "Square Neck",
            "Boat Neck",
            "Sweetheart Neck",
            "High Neck",
            "Off-Shoulder",
        ),
        fit_options=("Flared", "A-Line", "Bodycon", "Regular Fit"),
        recommended_fabrics=("Satin", "Silk", "Velvet", "Organza", "Chiffon", "Georgette"),
    ),
    "Crop Top": GarmentSpec(
        garment_type="Crop Top",
        supports_sleeves=True,
        sleeve_options=ALL_SLEEVE_DESIGNS,
        supports_neck=True,
        neck_options=ALL_NECK_DESIGNS,
        fit_options=("Slim Fit", "Regular Fit", "Bodycon", "Loose Fit"),
        recommended_fabrics=("Cotton", "Satin", "Silk", "Crepe", "Denim", "Linen"),
    ),
    "Skirt": GarmentSpec(
        garment_type="Skirt",
        supports_sleeves=False,
        sleeve_options=(),
        supports_neck=False,
        neck_options=(),
        fit_options=("A-Line", "Flared", "Straight Cut", "Slim Fit", "Regular Fit"),
        recommended_fabrics=("Silk", "Satin", "Denim", "Cotton", "Organza", "Crepe"),
    ),
    "Palazzo": GarmentSpec(
        garment_type="Palazzo",
        supports_sleeves=False,
        sleeve_options=(),
        supports_neck=False,
        neck_options=(),
        fit_options=("Flared", "Loose Fit", "Straight Cut", "Regular Fit"),
        recommended_fabrics=("Georgette", "Crepe", "Cotton", "Linen", "Silk", "Chiffon"),
    ),
    # Men's Collection
    "Shirt": GarmentSpec(
        garment_type="Shirt",
        supports_sleeves=True,
        sleeve_options=("Half Sleeves", "Three-Quarter Sleeves", "Full Sleeves"),
        supports_neck=True,
        neck_options=("Collared Neck", "High Neck"),
        fit_options=("Slim Fit", "Regular Fit", "Loose Fit", "Oversized"),
        recommended_fabrics=("Cotton", "Linen", "Silk", "Denim", "Satin"),
    ),
    "T-Shirt": GarmentSpec(
        garment_type="T-Shirt",
        supports_sleeves=True,
        sleeve_options=("Sleeveless", "Half Sleeves", "Three-Quarter Sleeves", "Full Sleeves"),
        supports_neck=True,
        neck_options=("Round Neck", "V-Neck", "High Neck", "Collared Neck"),
        fit_options=("Slim Fit", "Regular Fit", "Loose Fit", "Oversized"),
        recommended_fabrics=("Cotton", "Linen", "Crepe"),
    ),
    "Kurta": GarmentSpec(
        garment_type="Kurta",
        supports_sleeves=True,
        sleeve_options=("Half Sleeves", "Three-Quarter Sleeves", "Full Sleeves"),
        supports_neck=True,
        neck_options=("Round Neck", "V-Neck", "High Neck", "Collared Neck"),
        fit_options=("Straight Cut", "Regular Fit", "Slim Fit", "Loose Fit"),
        recommended_fabrics=("Cotton", "Silk", "Linen", "Velvet"),
    ),
    "Sherwani": GarmentSpec(
        garment_type="Sherwani",
        supports_sleeves=True,
        sleeve_options=("Full Sleeves", "Three-Quarter Sleeves"),
        supports_neck=True,
        neck_options=("High Neck", "Collared Neck"),
        fit_options=("Straight Cut", "Slim Fit", "Regular Fit"),
        recommended_fabrics=("Silk", "Velvet", "Satin", "Cotton"),
    ),
    "Suit": GarmentSpec(
        garment_type="Suit",
        supports_sleeves=True,
        sleeve_options=("Full Sleeves",),
        supports_neck=True,
        neck_options=("Collared Neck", "V-Neck"),
        fit_options=("Slim Fit", "Regular Fit", "Straight Cut"),
        recommended_fabrics=("Silk", "Velvet", "Linen", "Cotton", "Crepe"),
    ),
    "Jacket": GarmentSpec(
        garment_type="Jacket",
        supports_sleeves=True,
        sleeve_options=("Full Sleeves", "Three-Quarter Sleeves"),
        supports_neck=True,
        neck_options=("Collared Neck", "High Neck", "V-Neck"),
        fit_options=("Slim Fit", "Regular Fit", "Oversized", "Straight Cut"),
        recommended_fabrics=("Denim", "Velvet", "Cotton", "Linen", "Silk"),
    ),
    "Trousers": GarmentSpec(
        garment_type="Trousers",
        supports_sleeves=False,
        sleeve_options=(),
        supports_neck=False,
        neck_options=(),
        fit_options=("Slim Fit", "Regular Fit", "Straight Cut", "Loose Fit"),
        recommended_fabrics=("Cotton", "Linen", "Denim", "Crepe", "Velvet"),
    ),
    # Unisex Collection
    "Hoodie": GarmentSpec(
        garment_type="Hoodie",
        supports_sleeves=True,
        sleeve_options=("Full Sleeves", "Three-Quarter Sleeves", "Half Sleeves"),
        supports_neck=True,
        neck_options=("High Neck", "Round Neck"),
        fit_options=("Regular Fit", "Oversized", "Loose Fit", "Slim Fit"),
        recommended_fabrics=("Cotton", "Velvet", "Denim"),
    ),
    "Sweatshirt": GarmentSpec(
        garment_type="Sweatshirt",
        supports_sleeves=True,
        sleeve_options=("Full Sleeves", "Three-Quarter Sleeves", "Half Sleeves"),
        supports_neck=True,
        neck_options=("Round Neck", "High Neck", "Collared Neck"),
        fit_options=("Regular Fit", "Oversized", "Loose Fit", "Slim Fit"),
        recommended_fabrics=("Cotton", "Velvet"),
    ),
    "Oversized T-Shirt": GarmentSpec(
        garment_type="Oversized T-Shirt",
        supports_sleeves=True,
        sleeve_options=("Half Sleeves", "Three-Quarter Sleeves", "Full Sleeves"),
        supports_neck=True,
        neck_options=("Round Neck", "V-Neck", "High Neck"),
        fit_options=("Oversized", "Loose Fit"),
        recommended_fabrics=("Cotton", "Linen"),
    ),
    "Casual Jacket": GarmentSpec(
        garment_type="Casual Jacket",
        supports_sleeves=True,
        sleeve_options=("Full Sleeves", "Three-Quarter Sleeves"),
        supports_neck=True,
        neck_options=("Collared Neck", "High Neck", "V-Neck"),
        fit_options=("Regular Fit", "Oversized", "Loose Fit", "Slim Fit"),
        recommended_fabrics=("Denim", "Cotton", "Linen", "Velvet"),
    ),
}


def get_garments_for_collection(collection: str) -> List[str]:
    """Return available garment types for a collection."""
    return list(GARMENTS_BY_COLLECTION.get(collection, ()))


def get_garment_spec(garment_type: str) -> Optional[GarmentSpec]:
    """Return the GarmentSpec for a given garment type, or None if unknown."""
    return GARMENT_SPECS.get(garment_type)


def get_compatible_options(garment_type: str) -> Dict[str, object]:
    """Return all dynamic form options permitted for the selected garment."""
    spec = get_garment_spec(garment_type)
    if spec is None:
        return {
            "supports_sleeves": True,
            "sleeve_options": list(ALL_SLEEVE_DESIGNS),
            "supports_neck": True,
            "neck_options": list(ALL_NECK_DESIGNS),
            "fit_options": list(ALL_FITS),
            "recommended_fabrics": list(FABRICS),
            "supports_saree_details": False,
            "sleeve_label": "Sleeve Design",
            "neck_label": "Neck Design",
        }
    return {
        "supports_sleeves": spec.supports_sleeves,
        "sleeve_options": list(spec.sleeve_options),
        "supports_neck": spec.supports_neck,
        "neck_options": list(spec.neck_options),
        "fit_options": list(spec.fit_options),
        "recommended_fabrics": list(spec.recommended_fabrics),
        "supports_saree_details": spec.supports_saree_details,
        "sleeve_label": spec.sleeve_label,
        "neck_label": spec.neck_label,
    }


def resolve_color_description(color_name: str, custom_color: str = "", hex_code: str = "") -> str:
    """Format a clear, natural-language color label from user selection and hex."""
    cleaned_custom = custom_color.strip()
    if cleaned_custom:
        if hex_code:
            return f"{cleaned_custom} ({hex_code.upper()})"
        return cleaned_custom
    return color_name.strip()

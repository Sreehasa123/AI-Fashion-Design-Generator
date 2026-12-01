"""Intelligent fashion prompt engineering module."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from backend.utils.fashion_catalog import PRESENTATION_MODES, resolve_color_description
from backend.utils.validators import DesignRequest

FABRIC_TEXTURE_DESCRIPTORS: Dict[str, str] = {
    "Silk": "lustrous pure silk fabric with natural fluid sheen and rich folds",
    "Cotton": "crisp breathable woven cotton textile with clean matte finish",
    "Denim": "structured heavy-gauge woven denim with refined seam topstitching",
    "Chiffon": "sheer airy lightweight chiffon layers with soft flowing movement",
    "Georgette": "lightly textured crinkled georgette with graceful fluid drape",
    "Satin": "smooth glossy satin surface catching soft studio highlights",
    "Linen": "natural textured linen weave with relaxed breathable tailoring",
    "Velvet": "plush deep-pile velvet textile with rich tonal depth",
    "Organza": "crisp translucent sheer organza with sculpted voluminous structure",
    "Crepe": "fine-grained matte crepe fabric with sleek tailored drape",
}

PATTERN_DESCRIPTORS: Dict[str, str] = {
    "Floral": "intricate botanical floral motif detailing",
    "Geometric": "crisp symmetrical geometric patternwork",
    "Abstract": "artistic contemporary abstract textile print",
    "Stripes": "clean precision-aligned vertical and tailored stripe detailing",
    "Polka Dots": "balanced classic polka dot motif",
    "Embroidery": "delicate handcrafted artisan thread and zari embroidery",
    "Traditional Motifs": "heritage paisley and ornate traditional motif ornamentation",
    "Printed": "high-definition bespoke couture textile print",
    "Plain": "clean solid unpatterned finish emphasizing tailoring and fabric drape",
    "Checks": "classic woven check pattern with aligned seams",
}

DEFAULT_NEGATIVE_PROMPT: str = (
    "distorted garment structure, asymmetrical broken seams, extra limbs, extra fingers, "
    "deformed hands, fused fingers, incorrect clothing geometry, floating fabric artifacts, "
    "unwanted text, watermark, signature, brand logo, blurry, low resolution, out of focus, "
    "unnatural plastic fabric texture, overexposed highlights, cropped head, cropped outfit, "
    "nsfw, explicit, revealing, low quality"
)


@dataclass(frozen=True)
class BuiltPrompt:
    """Structured prompt output containing positive prompt, negative prompt, and metadata."""

    positive_prompt: str
    negative_prompt: str
    summary_tags: List[str] = field(default_factory=list)
    conflicts_resolved: List[str] = field(default_factory=list)


def _subject_phrase(request: DesignRequest) -> str:
    """Build an age-appropriate, tasteful presentation phrase based on collection & mode."""
    base_presentation = PRESENTATION_MODES[request.presentation_mode]

    # Tailor human model phrasing cleanly to collection when the mode uses an adult model
    if "adult fashion model" in base_presentation:
        if request.collection == "Women":
            return base_presentation.replace("adult fashion model", "adult female fashion model")
        if request.collection == "Men":
            return base_presentation.replace("adult fashion model", "adult male fashion model")
    return base_presentation


def build_fashion_prompt(
    request: DesignRequest,
    custom_negative_prompt: str = "",
) -> BuiltPrompt:
    """Convert validated fashion selections into a coherent natural-language diffusion prompt."""
    conflicts_resolved: List[str] = []
    tags: List[str] = [
        request.collection,
        request.garment_type,
        request.fabric,
        request.occasion,
        request.fashion_style,
    ]

    primary_color_desc = resolve_color_description(
        request.primary_color,
        hex_code="",
    )
    if request.primary_color_hex and request.primary_color_hex.upper() not in primary_color_desc.upper():
        primary_color_phrase = f"{primary_color_desc} ({request.primary_color_hex.upper()})"
    else:
        primary_color_phrase = primary_color_desc

    color_clause = f"in a primary {primary_color_phrase} palette"
    if request.secondary_color:
        sec_desc = request.secondary_color
        if request.secondary_color_hex and request.secondary_color_hex.upper() not in sec_desc.upper():
            sec_desc = f"{sec_desc} ({request.secondary_color_hex.upper()})"
        color_clause += f" accented with {sec_desc} highlights and trim"

    fabric_desc = FABRIC_TEXTURE_DESCRIPTORS.get(
        request.fabric, f"high-quality {request.fabric.lower()} fabric"
    )
    pattern_desc = PATTERN_DESCRIPTORS.get(
        request.pattern, f"{request.pattern.lower()} surface detailing"
    )

    # Resolve subtle descriptor clashes cleanly
    if request.pattern == "Plain" and "embroidery" in request.custom_description.lower():
        conflicts_resolved.append(
            "Pattern set to Plain while custom notes mention embroidery: framed as minimal base with targeted accent work."
        )
        pattern_desc = "clean solid plain base fabric with restrained accent detailing noted below"

    construction_parts: List[str] = [
        f"{request.fit_silhouette.lower()} silhouette",
    ]

    if request.sleeve_design:
        if request.garment_type in ("Saree", "Lehenga"):
            prefix = "matching blouse with "
            construction_parts.append(f"{prefix}{request.sleeve_design.lower()}")
        else:
            construction_parts.append(request.sleeve_design.lower())

    if request.neck_design:
        if request.garment_type in ("Saree", "Lehenga"):
            construction_parts.append(f"{request.neck_design.lower()} blouse neckline")
        else:
            construction_parts.append(request.neck_design.lower())

    if request.garment_type == "Saree":
        if request.saree_drape_style:
            construction_parts.append(f"{request.saree_drape_style.lower()}")
        if request.saree_border_detail:
            construction_parts.append(f"{request.saree_border_detail.lower()}")

    construction_clause = ", ".join(construction_parts)
    presentation_clause = _subject_phrase(request)

    collection_context = (
        "womenswear"
        if request.collection == "Women"
        else "menswear"
        if request.collection == "Men"
        else "unisex"
    )

    sentences: List[str] = [
        (
            f"A bespoke {request.fashion_style.lower()} {collection_context} "
            f"{request.garment_type} designed for a {request.occasion.lower()} occasion, "
            f"crafted from {fabric_desc}, {color_clause}."
        ),
        (
            f"Tailored with a {construction_clause}, featuring {pattern_desc} "
            f"and refined couture finishing."
        ),
        f"Presented as a {presentation_clause}.",
    ]

    if request.custom_description:
        sentences.append(f"Additional bespoke design details: {request.custom_description}.")

    sentences.append(
        "Sharp focus on textile weave, clean garment symmetry, realistic fabric drape, "
        "8k haute couture fashion photography, no text or watermarks."
    )

    positive_prompt = " ".join(sentences)
    negative_prompt = custom_negative_prompt.strip() or DEFAULT_NEGATIVE_PROMPT

    return BuiltPrompt(
        positive_prompt=positive_prompt,
        negative_prompt=negative_prompt,
        summary_tags=tags,
        conflicts_resolved=conflicts_resolved,
    )

"""Input validation, safety checks, and filename sanitization for STYLEGEN AI."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, UnidentifiedImageError

from backend.utils.fashion_catalog import (
    COLLECTIONS,
    FABRICS,
    FASHION_STYLES,
    GARMENTS_BY_COLLECTION,
    OCCASIONS,
    PATTERNS,
    PRESENTATION_MODES,
    SAREE_BORDER_DETAILS,
    SAREE_DRAPE_STYLES,
    get_garment_spec,
)

HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
SAFE_COLOR_TEXT_RE = re.compile(r"^[a-zA-Z0-9\s\-/#,()]{1,40}$")
SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9_\-]")

MAX_CUSTOM_PROMPT_LENGTH = 500

DISALLOWED_TERMS = (
    "nude",
    "naked",
    "nsfw",
    "lingerie",
    "erotic",
    "explicit",
    "porn",
    "sexual",
    "topless",
    "underwear",
    "bikini",
    "boudoir",
    "gore",
    "blood",
    "violence",
)


class ValidationError(ValueError):
    """Raised when user-submitted fashion design parameters fail validation."""

    def __init__(self, errors: List[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


@dataclass
class DesignRequest:
    """Validated and normalized fashion design specification."""

    collection: str
    garment_type: str
    fabric: str
    primary_color: str
    primary_color_hex: str = ""
    secondary_color: str = ""
    secondary_color_hex: str = ""
    occasion: str = ""
    fashion_style: str = ""
    sleeve_design: Optional[str] = None
    neck_design: Optional[str] = None
    pattern: str = "Plain"
    fit_silhouette: str = "Regular Fit"
    presentation_mode: str = "Fashion Editorial Presentation"
    saree_drape_style: Optional[str] = None
    saree_border_detail: Optional[str] = None
    custom_description: str = ""
    width: int = 1024
    height: int = 1024
    num_inference_steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    seed: Optional[int] = None
    num_variations: int = 1

    def to_dict(self) -> Dict[str, Any]:
        """Serialize request into a JSON-compatible dictionary."""
        return {
            "collection": self.collection,
            "garment_type": self.garment_type,
            "fabric": self.fabric,
            "primary_color": self.primary_color,
            "primary_color_hex": self.primary_color_hex,
            "secondary_color": self.secondary_color,
            "secondary_color_hex": self.secondary_color_hex,
            "occasion": self.occasion,
            "fashion_style": self.fashion_style,
            "sleeve_design": self.sleeve_design,
            "neck_design": self.neck_design,
            "pattern": self.pattern,
            "fit_silhouette": self.fit_silhouette,
            "presentation_mode": self.presentation_mode,
            "saree_drape_style": self.saree_drape_style,
            "saree_border_detail": self.saree_border_detail,
            "custom_description": self.custom_description,
            "width": self.width,
            "height": self.height,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "seed": self.seed,
            "num_variations": self.num_variations,
        }


@dataclass
class ValidationResult:
    """Result object returned by validation functions."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    request: Optional[DesignRequest] = None


def sanitize_filename(name: str, default: str = "design") -> str:
    """Convert arbitrary text into a safe filesystem filename stem."""
    cleaned = SAFE_FILENAME_RE.sub("_", name.strip().lower()).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned[:60] if cleaned else default


def is_valid_hex_color(value: str) -> bool:
    """Validate #RGB or #RRGGBB hex color strings."""
    return bool(value and HEX_COLOR_RE.match(value.strip()))


def validate_color_value(color_name: str, hex_value: str = "", required: bool = True) -> Optional[str]:
    """Validate a color name/custom string and optional hex value. Return error or None."""
    cleaned_name = (color_name or "").strip()
    cleaned_hex = (hex_value or "").strip()

    if required and not cleaned_name and not cleaned_hex:
        return "Primary colour must be selected or entered."

    if cleaned_name and not SAFE_COLOR_TEXT_RE.match(cleaned_name):
        return f"Colour '{cleaned_name}' contains unsupported characters or exceeds 40 characters."

    if cleaned_hex and not is_valid_hex_color(cleaned_hex):
        return f"Invalid hex colour code '{cleaned_hex}'. Expected format #RRGGBB."

    return None


def contains_disallowed_terms(text: str) -> Optional[str]:
    """Check text for unsafe or explicit terms that violate fashion design guidelines."""
    lowered = text.lower()
    for term in DISALLOWED_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", lowered):
            return term
    return None


def validate_design_inputs(payload: Dict[str, Any]) -> ValidationResult:
    """Validate all fashion design form inputs and compatibility constraints."""
    errors: List[str] = []

    collection = str(payload.get("collection", "")).strip()
    if collection not in COLLECTIONS:
        errors.append(f"Collection must be one of: {', '.join(COLLECTIONS)}.")

    garment_type = str(payload.get("garment_type", "")).strip()
    if not garment_type:
        errors.append("Garment type must be selected.")
    elif collection in GARMENTS_BY_COLLECTION and garment_type not in GARMENTS_BY_COLLECTION[collection]:
        errors.append(f"Garment '{garment_type}' is not valid for the '{collection}' collection.")

    fabric = str(payload.get("fabric", "")).strip()
    if not fabric:
        errors.append("Fabric must be selected.")
    elif fabric not in FABRICS:
        errors.append(f"Fabric '{fabric}' is not supported.")

    primary_color = str(payload.get("primary_color", "")).strip()
    primary_color_hex = str(payload.get("primary_color_hex", "")).strip()
    primary_err = validate_color_value(primary_color, primary_color_hex, required=True)
    if primary_err:
        errors.append(primary_err)

    secondary_color = str(payload.get("secondary_color", "")).strip()
    secondary_color_hex = str(payload.get("secondary_color_hex", "")).strip()
    if secondary_color.lower() == "none":
        secondary_color = ""
    if secondary_color or secondary_color_hex:
        sec_err = validate_color_value(secondary_color or "Accent", secondary_color_hex, required=False)
        if sec_err:
            errors.append(sec_err)

    occasion = str(payload.get("occasion", "")).strip()
    if not occasion:
        errors.append("Occasion must be selected.")
    elif occasion not in OCCASIONS:
        errors.append(f"Occasion '{occasion}' is not supported.")

    fashion_style = str(payload.get("fashion_style", "")).strip()
    if not fashion_style:
        errors.append("Fashion style must be selected.")
    elif fashion_style not in FASHION_STYLES:
        errors.append(f"Fashion style '{fashion_style}' is not supported.")

    pattern = str(payload.get("pattern", "")).strip()
    if not pattern:
        errors.append("Pattern must be selected.")
    elif pattern not in PATTERNS:
        errors.append(f"Pattern '{pattern}' is not supported.")

    presentation_mode = str(payload.get("presentation_mode", "Fashion Editorial Presentation")).strip()
    if presentation_mode not in PRESENTATION_MODES:
        errors.append(f"Presentation mode '{presentation_mode}' is not supported.")

    # Garment-specific compatibility checks
    spec = get_garment_spec(garment_type)
    raw_sleeve = payload.get("sleeve_design")
    sleeve_design = str(raw_sleeve).strip() if raw_sleeve not in (None, "", "Not Applicable") else None

    raw_neck = payload.get("neck_design")
    neck_design = str(raw_neck).strip() if raw_neck not in (None, "", "Not Applicable") else None

    fit_silhouette = str(payload.get("fit_silhouette", "")).strip()

    saree_drape = payload.get("saree_drape_style")
    saree_drape_style = str(saree_drape).strip() if saree_drape not in (None, "") else None

    saree_border = payload.get("saree_border_detail")
    saree_border_detail = str(saree_border).strip() if saree_border not in (None, "") else None

    if spec is not None:
        if spec.supports_sleeves:
            if not sleeve_design:
                errors.append(f"{spec.sleeve_label} is required for {garment_type}.")
            elif sleeve_design not in spec.sleeve_options:
                errors.append(
                    f"'{sleeve_design}' is incompatible with {garment_type}. "
                    f"Allowed options: {', '.join(spec.sleeve_options)}."
                )
        else:
            if sleeve_design is not None:
                errors.append(f"Sleeve design is not applicable to {garment_type}.")

        if spec.supports_neck:
            if not neck_design:
                errors.append(f"{spec.neck_label} is required for {garment_type}.")
            elif neck_design not in spec.neck_options:
                errors.append(
                    f"'{neck_design}' is incompatible with {garment_type}. "
                    f"Allowed options: {', '.join(spec.neck_options)}."
                )
        else:
            if neck_design is not None:
                errors.append(f"Neck design is not applicable to {garment_type}.")

        if not fit_silhouette:
            errors.append("Fit and silhouette must be selected.")
        elif fit_silhouette not in spec.fit_options:
            errors.append(
                f"Fit '{fit_silhouette}' is incompatible with {garment_type}. "
                f"Allowed options: {', '.join(spec.fit_options)}."
            )

        if not spec.supports_saree_details:
            if saree_drape_style or saree_border_detail:
                errors.append(f"Saree-specific styling options are not applicable to {garment_type}.")
        else:
            if saree_drape_style and saree_drape_style not in SAREE_DRAPE_STYLES:
                errors.append(f"Unsupported saree drape style '{saree_drape_style}'.")
            if saree_border_detail and saree_border_detail not in SAREE_BORDER_DETAILS:
                errors.append(f"Unsupported saree border detail '{saree_border_detail}'.")

    # Custom description validation
    custom_description = re.sub(r"\s+", " ", str(payload.get("custom_description", "")).strip())
    if len(custom_description) > MAX_CUSTOM_PROMPT_LENGTH:
        errors.append(
            f"Additional customization must be {MAX_CUSTOM_PROMPT_LENGTH} characters or fewer "
            f"(currently {len(custom_description)})."
        )
    if custom_description:
        flagged = contains_disallowed_terms(custom_description)
        if flagged:
            errors.append(
                f"Additional customization contains disallowed term '{flagged}'. "
                "Please keep descriptions focused on tasteful, professional fashion design."
            )

    # Generation parameter validation
    try:
        width = int(payload.get("width", 1024))
        height = int(payload.get("height", 1024))
    except (TypeError, ValueError):
        errors.append("Image width and height must be valid integers.")
        width, height = 1024, 1024
    else:
        if not (512 <= width <= 1536 and width % 64 == 0):
            errors.append("Image width must be between 512 and 1536 pixels (multiple of 64).")
        if not (512 <= height <= 1536 and height % 64 == 0):
            errors.append("Image height must be between 512 and 1536 pixels (multiple of 64).")

    num_variations = payload.get("num_variations", 1)
    try:
        num_variations = int(num_variations)
        if not 1 <= num_variations <= 4:
            errors.append("Number of variations must be between 1 and 4.")
    except (TypeError, ValueError):
        errors.append("Number of variations must be an integer between 1 and 4.")
        num_variations = 1

    raw_steps = payload.get("num_inference_steps")
    num_inference_steps: Optional[int] = None
    if raw_steps is not None and raw_steps != "":
        try:
            num_inference_steps = int(raw_steps)
            if not 1 <= num_inference_steps <= 60:
                errors.append("Inference steps must be between 1 and 60.")
        except (TypeError, ValueError):
            errors.append("Inference steps must be an integer.")

    raw_guidance = payload.get("guidance_scale")
    guidance_scale: Optional[float] = None
    if raw_guidance is not None and raw_guidance != "":
        try:
            guidance_scale = float(raw_guidance)
            if not 0.0 <= guidance_scale <= 20.0:
                errors.append("Guidance scale must be between 0.0 and 20.0.")
        except (TypeError, ValueError):
            errors.append("Guidance scale must be a numeric value.")

    raw_seed = payload.get("seed")
    seed: Optional[int] = None
    if raw_seed is not None and str(raw_seed).strip() != "":
        try:
            seed = int(raw_seed)
            if not 0 <= seed <= 2_147_483_647:
                errors.append("Seed must be between 0 and 2,147,483,647.")
        except (TypeError, ValueError):
            errors.append("Seed must be a non-negative integer.")

    if errors:
        return ValidationResult(is_valid=False, errors=errors, request=None)

    request = DesignRequest(
        collection=collection,
        garment_type=garment_type,
        fabric=fabric,
        primary_color=primary_color or primary_color_hex,
        primary_color_hex=primary_color_hex,
        secondary_color=secondary_color,
        secondary_color_hex=secondary_color_hex,
        occasion=occasion,
        fashion_style=fashion_style,
        sleeve_design=sleeve_design,
        neck_design=neck_design,
        pattern=pattern,
        fit_silhouette=fit_silhouette,
        presentation_mode=presentation_mode,
        saree_drape_style=saree_drape_style,
        saree_border_detail=saree_border_detail,
        custom_description=custom_description,
        width=width,
        height=height,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        seed=seed,
        num_variations=num_variations,
    )
    return ValidationResult(is_valid=True, errors=[], request=request)


def validate_uploaded_image(
    file_bytes: bytes,
    filename: str,
    max_size_mb: int = 5,
    allowed_formats: Tuple[str, ...] = ("png", "jpg", "jpeg", "webp"),
) -> Tuple[bool, Optional[str]]:
    """Validate uploaded image extension, size limit, and decoded image integrity."""
    if not file_bytes:
        return False, "Uploaded file is empty."

    max_bytes = max_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        return False, f"File exceeds the maximum allowed size of {max_size_mb} MB."

    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in allowed_formats:
        return False, f"Unsupported image format '.{ext}'. Allowed formats: {', '.join(allowed_formats)}."

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, f"Uploaded file is not a valid image: {exc}"

    return True, None

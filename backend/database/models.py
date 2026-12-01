"""Data models for persisted fashion design records."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class DesignRecord:
    """Represents a stored fashion design generation record in SQLite."""

    design_id: str
    created_at: str
    status: str  # "success" or "failed"
    collection: str
    garment_type: str
    fabric: str
    primary_color: str
    primary_color_hex: str
    secondary_color: str
    secondary_color_hex: str
    occasion: str
    fashion_style: str
    sleeve_design: Optional[str]
    neck_design: Optional[str]
    pattern: str
    fit_silhouette: str
    presentation_mode: str
    saree_drape_style: Optional[str]
    saree_border_detail: Optional[str]
    custom_description: str
    generated_prompt: str
    negative_prompt: str
    ai_provider: str
    model_id: str
    inference_provider: str
    width: int
    height: int
    num_inference_steps: Optional[int]
    guidance_scale: Optional[float]
    seed_used: Optional[int]
    elapsed_seconds: float
    image_path: str
    file_size_bytes: int = 0
    dominant_colors: List[str] = field(default_factory=list)
    error_message: str = ""

    def to_row_params(self) -> Dict[str, Any]:
        """Convert record into SQLite named-parameter dictionary."""
        return {
            "design_id": self.design_id,
            "created_at": self.created_at,
            "status": self.status,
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
            "generated_prompt": self.generated_prompt,
            "negative_prompt": self.negative_prompt,
            "ai_provider": self.ai_provider,
            "model_id": self.model_id,
            "inference_provider": self.inference_provider,
            "width": self.width,
            "height": self.height,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "seed_used": self.seed_used,
            "elapsed_seconds": self.elapsed_seconds,
            "image_path": self.image_path,
            "file_size_bytes": self.file_size_bytes,
            "dominant_colors_json": json.dumps(self.dominant_colors),
            "error_message": self.error_message,
        }

    @classmethod
    def from_row(cls, row: Dict[str, Any]) -> "DesignRecord":
        """Construct a DesignRecord from a SQLite row mapping."""
        raw_colors = row.get("dominant_colors_json") or "[]"
        try:
            dominant_colors = json.loads(raw_colors)
        except json.JSONDecodeError:
            dominant_colors = []

        return cls(
            design_id=row["design_id"],
            created_at=row["created_at"],
            status=row["status"],
            collection=row["collection"],
            garment_type=row["garment_type"],
            fabric=row["fabric"],
            primary_color=row["primary_color"],
            primary_color_hex=row.get("primary_color_hex") or "",
            secondary_color=row.get("secondary_color") or "",
            secondary_color_hex=row.get("secondary_color_hex") or "",
            occasion=row["occasion"],
            fashion_style=row["fashion_style"],
            sleeve_design=row.get("sleeve_design"),
            neck_design=row.get("neck_design"),
            pattern=row["pattern"],
            fit_silhouette=row["fit_silhouette"],
            presentation_mode=row["presentation_mode"],
            saree_drape_style=row.get("saree_drape_style"),
            saree_border_detail=row.get("saree_border_detail"),
            custom_description=row.get("custom_description") or "",
            generated_prompt=row["generated_prompt"],
            negative_prompt=row.get("negative_prompt") or "",
            ai_provider=row["ai_provider"],
            model_id=row["model_id"],
            inference_provider=row.get("inference_provider") or "",
            width=int(row["width"]),
            height=int(row["height"]),
            num_inference_steps=row.get("num_inference_steps"),
            guidance_scale=row.get("guidance_scale"),
            seed_used=row.get("seed_used"),
            elapsed_seconds=float(row.get("elapsed_seconds") or 0.0),
            image_path=row.get("image_path") or "",
            file_size_bytes=int(row.get("file_size_bytes") or 0),
            dominant_colors=dominant_colors,
            error_message=row.get("error_message") or "",
        )

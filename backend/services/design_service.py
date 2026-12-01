"""End-to-end fashion design orchestration service."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from backend.ai.image_generator import ImageGenerator
from backend.ai.model_config import ModelCapabilities, get_model_capabilities
from backend.ai.prompt_builder import BuiltPrompt, build_fashion_prompt
from backend.ai.providers.base_provider import AIProviderError
from backend.database.db import DesignRepository
from backend.database.models import DesignRecord
from backend.services.image_service import ImageService
from backend.utils.validators import DesignRequest, ValidationError, validate_design_inputs
from config import AppConfig

logger = logging.getLogger(__name__)


@dataclass
class DesignCreationResult:
    """Result returned after running AI generation and persisting metadata."""

    built_prompt: BuiltPrompt
    records: List[DesignRecord] = field(default_factory=list)


class DesignService:
    """Coordinates validation, prompt engineering, AI generation, storage, and DB history."""

    def __init__(
        self,
        config: AppConfig,
        repository: Optional[DesignRepository] = None,
        image_service: Optional[ImageService] = None,
    ) -> None:
        self.config = config
        self.repository = repository or DesignRepository(config.database_path)
        self.image_service = image_service or ImageService(config.output_directory)

    def preview_prompt(
        self,
        payload: Dict[str, Any],
        custom_negative_prompt: str = "",
    ) -> BuiltPrompt:
        """Validate inputs and build the prompt preview without invoking the AI API."""
        validation = validate_design_inputs(payload)
        if not validation.is_valid or validation.request is None:
            raise ValidationError(validation.errors)
        return build_fashion_prompt(
            request=validation.request,
            custom_negative_prompt=custom_negative_prompt,
        )

    def get_active_capabilities(self, override_model_id: Optional[str] = None) -> ModelCapabilities:
        """Return capabilities for the active or selected model ID."""
        model_id = (override_model_id or self.config.active_model_id).strip()
        return get_model_capabilities(model_id)

    def generate_and_save(
        self,
        payload: Dict[str, Any],
        custom_prompt_override: Optional[str] = None,
        custom_negative_prompt: str = "",
        override_model_id: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> DesignCreationResult:
        """Validate inputs, run real AI image generation, save PNGs, and record history."""
        validation = validate_design_inputs(payload)
        if not validation.is_valid or validation.request is None:
            raise ValidationError(validation.errors)

        request: DesignRequest = validation.request
        built_prompt = build_fashion_prompt(
            request=request,
            custom_negative_prompt=custom_negative_prompt,
        )
        effective_prompt = (custom_prompt_override or "").strip() or built_prompt.positive_prompt

        try:
            generator = ImageGenerator.from_config(
                self.config,
                override_model_id=override_model_id,
            )
            batch = generator.generate_designs(
                request=request,
                custom_prompt_override=effective_prompt,
                custom_negative_prompt=built_prompt.negative_prompt,
                progress_callback=progress_callback,
            )
        except Exception as exc:
            # Record failed generation as status='failed' (never as a successful result)
            failed_record = DesignRecord(
                design_id=str(uuid.uuid4()),
                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                status="failed",
                collection=request.collection,
                garment_type=request.garment_type,
                fabric=request.fabric,
                primary_color=request.primary_color,
                primary_color_hex=request.primary_color_hex,
                secondary_color=request.secondary_color,
                secondary_color_hex=request.secondary_color_hex,
                occasion=request.occasion,
                fashion_style=request.fashion_style,
                sleeve_design=request.sleeve_design,
                neck_design=request.neck_design,
                pattern=request.pattern,
                fit_silhouette=request.fit_silhouette,
                presentation_mode=request.presentation_mode,
                saree_drape_style=request.saree_drape_style,
                saree_border_detail=request.saree_border_detail,
                custom_description=request.custom_description,
                generated_prompt=effective_prompt,
                negative_prompt=built_prompt.negative_prompt,
                ai_provider=self.config.ai_provider,
                model_id=(override_model_id or self.config.active_model_id),
                inference_provider=self.config.hf_inference_provider,
                width=request.width,
                height=request.height,
                num_inference_steps=request.num_inference_steps,
                guidance_scale=request.guidance_scale,
                seed_used=request.seed,
                elapsed_seconds=0.0,
                image_path="",
                file_size_bytes=0,
                dominant_colors=[],
                error_message=str(exc),
            )
            try:
                self.repository.insert_design(failed_record)
            except Exception:
                logger.exception("Could not log failed design record to SQLite")
            raise

        saved_records: List[DesignRecord] = []
        for output in batch.outputs:
            design_id = str(uuid.uuid4())
            saved_img = self.image_service.save_generated_image(
                image=output.image,
                garment_type=request.garment_type,
                design_id=design_id,
            )

            record = DesignRecord(
                design_id=design_id,
                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                status="success",
                collection=request.collection,
                garment_type=request.garment_type,
                fabric=request.fabric,
                primary_color=request.primary_color,
                primary_color_hex=request.primary_color_hex,
                secondary_color=request.secondary_color,
                secondary_color_hex=request.secondary_color_hex,
                occasion=request.occasion,
                fashion_style=request.fashion_style,
                sleeve_design=request.sleeve_design,
                neck_design=request.neck_design,
                pattern=request.pattern,
                fit_silhouette=request.fit_silhouette,
                presentation_mode=request.presentation_mode,
                saree_drape_style=request.saree_drape_style,
                saree_border_detail=request.saree_border_detail,
                custom_description=request.custom_description,
                generated_prompt=effective_prompt,
                negative_prompt=(
                    built_prompt.negative_prompt
                    if output.applied_parameters.get("negative_prompt_used")
                    else ""
                ),
                ai_provider=output.provider_name,
                model_id=output.model_id,
                inference_provider=str(output.applied_parameters.get("inference_provider", "")),
                width=int(output.applied_parameters.get("width", request.width)),
                height=int(output.applied_parameters.get("height", request.height)),
                num_inference_steps=output.applied_parameters.get("num_inference_steps"),
                guidance_scale=output.applied_parameters.get("guidance_scale"),
                seed_used=output.seed_used,
                elapsed_seconds=output.elapsed_seconds,
                image_path=saved_img.relative_path,
                file_size_bytes=saved_img.file_size_bytes,
                dominant_colors=saved_img.dominant_colors,
                error_message="",
            )
            self.repository.insert_design(record)
            saved_records.append(record)

        return DesignCreationResult(built_prompt=built_prompt, records=saved_records)

    def list_gallery_designs(
        self,
        collection: str = "All",
        garment_type: str = "All",
        occasion: str = "All",
        search_query: str = "",
        limit: int = 100,
    ) -> List[DesignRecord]:
        """Return successful design records whose image files exist on disk."""
        records = self.repository.list_designs(
            status="success",
            collection=collection,
            garment_type=garment_type,
            occasion=occasion,
            search_query=search_query,
            limit=limit,
        )
        return [
            rec
            for rec in records
            if self.image_service.resolve_image_path(rec.image_path) is not None
        ]

    def list_history_records(
        self,
        status_filter: str = "All",
        limit: int = 200,
    ) -> List[DesignRecord]:
        """Return generation history records (successful and/or failed)."""
        status_arg = None if status_filter == "All" else status_filter.lower()
        return self.repository.list_designs(status=status_arg, limit=limit)

    def delete_design(self, design_id: str) -> bool:
        """Delete a design record from SQLite and remove its local PNG image if present."""
        deleted = self.repository.delete_design(design_id)
        if deleted is None:
            return False
        if deleted.image_path:
            self.image_service.delete_image(deleted.image_path)
        return True

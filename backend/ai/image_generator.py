"""High-level AI image generation orchestrator and provider factory."""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from backend.ai.model_config import (
    ModelCapabilities,
    ModelConfigurationError,
    validate_provider_and_model,
)
from backend.ai.prompt_builder import BuiltPrompt, build_fashion_prompt
from backend.ai.providers.base_provider import (
    BaseImageProvider,
    GenerationOutput,
    GenerationParams,
)
from backend.ai.providers.huggingface_provider import HuggingFaceProvider
from backend.ai.providers.local_diffusers_provider import LocalDiffusersProvider
from backend.utils.validators import DesignRequest
from config import AppConfig

logger = logging.getLogger(__name__)


@dataclass
class BatchGenerationResult:
    """Collection of generated variations and prompt metadata."""

    built_prompt: BuiltPrompt
    outputs: List[GenerationOutput] = field(default_factory=list)
    capabilities: Optional[ModelCapabilities] = None


def create_provider(
    config: AppConfig,
    override_model_id: Optional[str] = None,
) -> BaseImageProvider:
    """Instantiate the configured AI image provider without silent model substitution."""
    provider_name = config.ai_provider.strip().lower()
    model_id = (override_model_id or config.active_model_id).strip()

    validate_provider_and_model(provider_name, model_id)

    if provider_name == "huggingface":
        return HuggingFaceProvider(
            api_token=config.hf_token,
            model_id=model_id,
            inference_provider=config.hf_inference_provider,
            timeout=config.ai_request_timeout,
        )
    if provider_name == "local_diffusers":
        return LocalDiffusersProvider(
            model_id=model_id,
            hf_token=config.hf_token,
        )

    raise ModelConfigurationError(f"Unsupported AI provider: '{provider_name}'.")


class ImageGenerator:
    """Coordinates prompt building and real AI generation across 1..N variations."""

    def __init__(self, provider: BaseImageProvider, capabilities: ModelCapabilities) -> None:
        self.provider = provider
        self.capabilities = capabilities

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        override_model_id: Optional[str] = None,
    ) -> "ImageGenerator":
        """Build an ImageGenerator from AppConfig."""
        model_id = (override_model_id or config.active_model_id).strip()
        capabilities = validate_provider_and_model(config.ai_provider, model_id)
        provider = create_provider(config, override_model_id=model_id)
        return cls(provider=provider, capabilities=capabilities)

    def generate_designs(
        self,
        request: DesignRequest,
        custom_prompt_override: Optional[str] = None,
        custom_negative_prompt: str = "",
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> BatchGenerationResult:
        """Generate one or more fashion design variations for a validated request."""
        built_prompt = build_fashion_prompt(
            request=request,
            custom_negative_prompt=custom_negative_prompt,
        )
        effective_prompt = (custom_prompt_override or "").strip() or built_prompt.positive_prompt

        outputs: List[GenerationOutput] = []
        base_seed = request.seed

        for index in range(request.num_variations):
            variation_seed = (
                (base_seed + index)
                if base_seed is not None
                else random.randint(1, 2_147_483_647)
            )
            if progress_callback:
                progress_callback(
                    index + 1,
                    request.num_variations,
                    f"Generating design variation {index + 1} of {request.num_variations}...",
                )

            params = GenerationParams(
                prompt=effective_prompt,
                negative_prompt=(
                    built_prompt.negative_prompt
                    if self.capabilities.supports_negative_prompt
                    else None
                ),
                width=request.width,
                height=request.height,
                num_inference_steps=request.num_inference_steps,
                guidance_scale=(
                    request.guidance_scale
                    if self.capabilities.supports_guidance_scale
                    else None
                ),
                seed=variation_seed,
            )

            output = self.provider.generate(params)
            outputs.append(output)
            logger.info(
                "Generated variation %d/%d via %s (%s) in %.2fs",
                index + 1,
                request.num_variations,
                output.provider_name,
                output.model_id,
                output.elapsed_seconds,
            )

        return BatchGenerationResult(
            built_prompt=built_prompt,
            outputs=outputs,
            capabilities=self.capabilities,
        )

"""Model registry, capability metadata, and provider/model validation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


SUPPORTED_PROVIDERS: Tuple[str, ...] = (
    "huggingface",
    "pollinations",
    "together",
    "fal",
    "local_diffusers",
)

PROVIDER_LABELS: Dict[str, str] = {
    "huggingface": "Hugging Face Inference Providers",
    "pollinations": "Pollinations AI (gen.pollinations.ai)",
    "together": "Together AI (Images API)",
    "fal": "Fal.ai (Serverless Inference)",
    "local_diffusers": "Local Diffusers (PyTorch GPU/CPU)",
}

HF_REPO_ID_RE = re.compile(r"^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$")
FAL_MODEL_ID_RE = re.compile(r"^[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)+$")
SLUG_MODEL_ID_RE = re.compile(r"^[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*$")


class ModelConfigurationError(ValueError):
    """Raised when the configured AI provider or model ID is invalid or unsupported."""


@dataclass(frozen=True)
class ModelCapabilities:
    """Explicit capability profile so the UI never promises unsupported model parameters."""

    model_id: str
    display_name: str
    provider_types: Tuple[str, ...]
    license_name: str
    license_url: str
    description: str
    hardware_requirement: str
    cost_note: str
    supports_negative_prompt: bool
    supports_guidance_scale: bool
    supports_num_inference_steps: bool
    supports_seed: bool
    supports_dimensions: bool
    default_steps: int
    min_steps: int
    max_steps: int
    default_guidance_scale: float
    max_guidance_scale: float
    supported_dimensions: Tuple[Tuple[int, int], ...]


MODEL_REGISTRY: Dict[str, ModelCapabilities] = {
    # Hugging Face & Local Diffusers Models
    "black-forest-labs/FLUX.1-schnell": ModelCapabilities(
        model_id="black-forest-labs/FLUX.1-schnell",
        display_name="FLUX.1-schnell (Hugging Face / Local)",
        provider_types=("huggingface", "together", "local_diffusers"),
        license_name="Apache-2.0",
        license_url="https://huggingface.co/black-forest-labs/FLUX.1-schnell/blob/main/LICENSE.md",
        description=(
            "12B rectified-flow diffusion transformer distilled for fast 1-4 step high-detail "
            "fashion imagery, fabric texture fidelity, and prompt adherence."
        ),
        hardware_requirement="Hosted API: None (CPU/Cloud) | Local Diffusers: >= 24 GB VRAM GPU",
        cost_note="Hosted via Hugging Face Inference Providers or Together AI (credits/pay-as-you-go)",
        supports_negative_prompt=False,
        supports_guidance_scale=False,
        supports_num_inference_steps=True,
        supports_seed=True,
        supports_dimensions=True,
        default_steps=4,
        min_steps=1,
        max_steps=8,
        default_guidance_scale=0.0,
        max_guidance_scale=0.0,
        supported_dimensions=(
            (1024, 1024),
            (768, 1024),
            (896, 1152),
            (1024, 768),
        ),
    ),
    "stabilityai/stable-diffusion-xl-base-1.0": ModelCapabilities(
        model_id="stabilityai/stable-diffusion-xl-base-1.0",
        display_name="Stable Diffusion XL Base 1.0",
        provider_types=("huggingface", "local_diffusers"),
        license_name="CreativeML Open RAIL++-M",
        license_url="https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md",
        description=(
            "3.5B-parameter latent diffusion model with full negative prompt and classifier-free "
            "guidance control for detailed garment styling."
        ),
        hardware_requirement="Hosted API: None (CPU/Cloud) | Local Diffusers: >= 8 GB VRAM GPU",
        cost_note="Hosted via Hugging Face Inference Providers (credits/pay-as-you-go)",
        supports_negative_prompt=True,
        supports_guidance_scale=True,
        supports_num_inference_steps=True,
        supports_seed=True,
        supports_dimensions=True,
        default_steps=30,
        min_steps=10,
        max_steps=50,
        default_guidance_scale=7.5,
        max_guidance_scale=15.0,
        supported_dimensions=(
            (1024, 1024),
            (896, 1152),
            (768, 1024),
            (1024, 768),
        ),
    ),
    "black-forest-labs/FLUX.1-dev": ModelCapabilities(
        model_id="black-forest-labs/FLUX.1-dev",
        display_name="FLUX.1-dev",
        provider_types=("huggingface", "together", "local_diffusers"),
        license_name="FLUX.1 [dev] Non-Commercial License",
        license_url="https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md",
        description=(
            "High-precision 12B guidance-distilled flow model for editorial fashion photography "
            "and intricate couture detail (non-commercial license)."
        ),
        hardware_requirement="Hosted API: None (CPU/Cloud) | Local Diffusers: >= 24 GB VRAM GPU",
        cost_note="Hosted via Hugging Face / Together AI (partner pay-as-you-go)",
        supports_negative_prompt=False,
        supports_guidance_scale=True,
        supports_num_inference_steps=True,
        supports_seed=True,
        supports_dimensions=True,
        default_steps=28,
        min_steps=10,
        max_steps=50,
        default_guidance_scale=3.5,
        max_guidance_scale=10.0,
        supported_dimensions=(
            (1024, 1024),
            (768, 1024),
            (896, 1152),
            (1024, 768),
        ),
    ),
    "stabilityai/stable-diffusion-3.5-large": ModelCapabilities(
        model_id="stabilityai/stable-diffusion-3.5-large",
        display_name="Stable Diffusion 3.5 Large",
        provider_types=("huggingface", "local_diffusers"),
        license_name="Stability AI Community License",
        license_url="https://huggingface.co/stabilityai/stable-diffusion-3.5-large/blob/main/LICENSE.md",
        description=(
            "8B Multimodal Diffusion Transformer (MMDiT) supporting negative prompts, fine color "
            "adherence, and multi-subject fashion composition."
        ),
        hardware_requirement="Hosted API: None (CPU/Cloud) | Local Diffusers: >= 16 GB VRAM GPU",
        cost_note="Hosted via Hugging Face Inference Providers (partner pay-as-you-go)",
        supports_negative_prompt=True,
        supports_guidance_scale=True,
        supports_num_inference_steps=True,
        supports_seed=True,
        supports_dimensions=True,
        default_steps=28,
        min_steps=10,
        max_steps=50,
        default_guidance_scale=4.5,
        max_guidance_scale=12.0,
        supported_dimensions=(
            (1024, 1024),
            (768, 1024),
            (896, 1152),
            (1024, 768),
        ),
    ),
    # Pollinations AI Models
    "flux": ModelCapabilities(
        model_id="flux",
        display_name="Pollinations FLUX (Default)",
        provider_types=("pollinations",),
        license_name="Pollinations API Terms / FLUX Model Terms",
        license_url="https://enter.pollinations.ai",
        description=(
            "FLUX text-to-image routing via Pollinations AI (`gen.pollinations.ai`). "
            "Supports free-tier API keys from enter.pollinations.ai."
        ),
        hardware_requirement="Hosted API: None (CPU/Cloud)",
        cost_note="Free starter tier / quest credits via enter.pollinations.ai",
        supports_negative_prompt=False,
        supports_guidance_scale=False,
        supports_num_inference_steps=False,
        supports_seed=True,
        supports_dimensions=True,
        default_steps=4,
        min_steps=1,
        max_steps=4,
        default_guidance_scale=0.0,
        max_guidance_scale=0.0,
        supported_dimensions=(
            (1024, 1024),
            (768, 1024),
            (896, 1152),
            (1024, 768),
        ),
    ),
    "zimage": ModelCapabilities(
        model_id="zimage",
        display_name="Pollinations Z-Image",
        provider_types=("pollinations",),
        license_name="Pollinations API Terms",
        license_url="https://enter.pollinations.ai",
        description="Fast image generation model hosted on Pollinations AI.",
        hardware_requirement="Hosted API: None (CPU/Cloud)",
        cost_note="Free starter tier / quest credits via enter.pollinations.ai",
        supports_negative_prompt=False,
        supports_guidance_scale=False,
        supports_num_inference_steps=False,
        supports_seed=True,
        supports_dimensions=True,
        default_steps=4,
        min_steps=1,
        max_steps=4,
        default_guidance_scale=0.0,
        max_guidance_scale=0.0,
        supported_dimensions=(
            (1024, 1024),
            (768, 1024),
            (1024, 768),
        ),
    ),
    # Together AI Free / Serverless Models
    "black-forest-labs/FLUX.1-schnell-Free": ModelCapabilities(
        model_id="black-forest-labs/FLUX.1-schnell-Free",
        display_name="FLUX.1-schnell-Free (Together AI)",
        provider_types=("together",),
        license_name="Apache-2.0",
        license_url="https://huggingface.co/black-forest-labs/FLUX.1-schnell/blob/main/LICENSE.md",
        description=(
            "Together AI's free/low-cost serverless FLUX.1-schnell endpoint for fast 1-4 step "
            "fashion design rendering."
        ),
        hardware_requirement="Hosted API: None (CPU/Cloud)",
        cost_note="Together AI API key required (free/promotional tier where available)",
        supports_negative_prompt=False,
        supports_guidance_scale=False,
        supports_num_inference_steps=True,
        supports_seed=True,
        supports_dimensions=True,
        default_steps=4,
        min_steps=1,
        max_steps=4,
        default_guidance_scale=0.0,
        max_guidance_scale=0.0,
        supported_dimensions=(
            (1024, 1024),
            (768, 1024),
            (1024, 768),
        ),
    ),
    # Fal.ai Models
    "fal-ai/flux/schnell": ModelCapabilities(
        model_id="fal-ai/flux/schnell",
        display_name="Fal FLUX.1-schnell",
        provider_types=("fal",),
        license_name="Apache-2.0",
        license_url="https://huggingface.co/black-forest-labs/FLUX.1-schnell/blob/main/LICENSE.md",
        description="High-speed FLUX.1-schnell hosted directly on Fal.ai serverless GPUs.",
        hardware_requirement="Hosted API: None (CPU/Cloud)",
        cost_note="Fal.ai API key (FAL_KEY) with pay-as-you-go / starter credits",
        supports_negative_prompt=False,
        supports_guidance_scale=False,
        supports_num_inference_steps=True,
        supports_seed=True,
        supports_dimensions=True,
        default_steps=4,
        min_steps=1,
        max_steps=8,
        default_guidance_scale=0.0,
        max_guidance_scale=0.0,
        supported_dimensions=(
            (1024, 1024),
            (768, 1024),
            (896, 1152),
            (1024, 768),
        ),
    ),
    "fal-ai/flux/dev": ModelCapabilities(
        model_id="fal-ai/flux/dev",
        display_name="Fal FLUX.1-dev",
        provider_types=("fal",),
        license_name="FLUX.1 [dev] Non-Commercial License",
        license_url="https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md",
        description="High-detail FLUX.1-dev hosted directly on Fal.ai.",
        hardware_requirement="Hosted API: None (CPU/Cloud)",
        cost_note="Fal.ai API key (FAL_KEY) pay-as-you-go",
        supports_negative_prompt=False,
        supports_guidance_scale=True,
        supports_num_inference_steps=True,
        supports_seed=True,
        supports_dimensions=True,
        default_steps=28,
        min_steps=10,
        max_steps=50,
        default_guidance_scale=3.5,
        max_guidance_scale=10.0,
        supported_dimensions=(
            (1024, 1024),
            (768, 1024),
            (896, 1152),
            (1024, 768),
        ),
    ),
}


def get_models_for_provider(provider_name: str) -> List[str]:
    """Return all registered model IDs compatible with the given provider."""
    normalized = (provider_name or "").strip().lower()
    return [
        model_id
        for model_id, caps in MODEL_REGISTRY.items()
        if normalized in caps.provider_types
    ]


def get_model_capabilities(model_id: str) -> ModelCapabilities:
    """Return capability metadata for a known model or conservative defaults for custom IDs."""
    cleaned = model_id.strip()
    if cleaned in MODEL_REGISTRY:
        return MODEL_REGISTRY[cleaned]

    return ModelCapabilities(
        model_id=cleaned,
        display_name=f"Custom Model ({cleaned})",
        provider_types=SUPPORTED_PROVIDERS,
        license_name="Check provider/model card license",
        license_url=f"https://huggingface.co/{cleaned}" if HF_REPO_ID_RE.match(cleaned) else "",
        description="User-configured custom text-to-image model.",
        hardware_requirement="Depends on selected model and provider",
        cost_note="Depends on selected provider plan or credits",
        supports_negative_prompt=True,
        supports_guidance_scale=True,
        supports_num_inference_steps=True,
        supports_seed=True,
        supports_dimensions=True,
        default_steps=25,
        min_steps=1,
        max_steps=50,
        default_guidance_scale=7.0,
        max_guidance_scale=15.0,
        supported_dimensions=((1024, 1024), (768, 1024), (1024, 768)),
    )


def validate_provider_and_model(provider_name: str, model_id: str) -> ModelCapabilities:
    """Validate that the configured provider and model ID are valid and compatible.

    Never silently substitutes another model if incompatible.
    """
    normalized_provider = (provider_name or "").strip().lower()
    if normalized_provider not in SUPPORTED_PROVIDERS:
        raise ModelConfigurationError(
            f"Unsupported AI_PROVIDER '{provider_name}'. "
            f"Supported providers are: {', '.join(SUPPORTED_PROVIDERS)}."
        )

    cleaned_model = (model_id or "").strip()
    if not cleaned_model:
        raise ModelConfigurationError(
            f"Model ID cannot be empty for provider '{normalized_provider}'."
        )

    if normalized_provider in ("huggingface", "together"):
        if not HF_REPO_ID_RE.match(cleaned_model):
            raise ModelConfigurationError(
                f"Invalid model identifier '{cleaned_model}' for provider '{normalized_provider}'. "
                "Expected a repository ID in 'owner/model-name' format."
            )
    elif normalized_provider == "fal":
        if not FAL_MODEL_ID_RE.match(cleaned_model):
            raise ModelConfigurationError(
                f"Invalid model identifier '{cleaned_model}' for provider 'fal'. "
                "Expected a Fal endpoint ID such as 'fal-ai/flux/schnell'."
            )
    elif normalized_provider == "pollinations":
        if not SLUG_MODEL_ID_RE.match(cleaned_model):
            raise ModelConfigurationError(
                f"Invalid model identifier '{cleaned_model}' for provider 'pollinations'. "
                "Expected a valid model slug such as 'flux' or 'zimage'."
            )
    elif normalized_provider == "local_diffusers":
        is_hf_repo = bool(HF_REPO_ID_RE.match(cleaned_model))
        is_local_dir = Path(cleaned_model).exists()
        if not is_hf_repo and not is_local_dir:
            raise ModelConfigurationError(
                f"Invalid model identifier '{cleaned_model}' for provider 'local_diffusers'. "
                "Expected a Hugging Face repository ID ('owner/model-name') or existing local directory."
            )

    capabilities = get_model_capabilities(cleaned_model)
    if normalized_provider not in capabilities.provider_types:
        raise ModelConfigurationError(
            f"Model '{cleaned_model}' is not supported by provider '{normalized_provider}'. "
            f"Supported providers for this model: {', '.join(capabilities.provider_types)}."
        )

    return capabilities

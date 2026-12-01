"""Optional local Diffusers provider for GPU-equipped environments."""

from __future__ import annotations

import logging
import random
import time
from typing import Any, Dict, Optional

from backend.ai.model_config import ModelCapabilities, ModelConfigurationError, validate_provider_and_model
from backend.ai.providers.base_provider import (
    BaseImageProvider,
    GenerationFailedError,
    GenerationOutput,
    GenerationParams,
    ModelUnavailableError,
)
from backend.utils.image_utils import ensure_rgb_image

logger = logging.getLogger(__name__)


class LocalDiffusersProvider(BaseImageProvider):
    """Runs local text-to-image inference using Hugging Face Diffusers + PyTorch."""

    provider_name = "local_diffusers"

    def __init__(self, model_id: str, hf_token: str = "") -> None:
        self.model_id = (model_id or "").strip()
        self.hf_token = (hf_token or "").strip()
        self.capabilities: ModelCapabilities = validate_provider_and_model(
            self.provider_name,
            self.model_id,
        )
        self._pipeline: Optional[Any] = None
        self._device: Optional[str] = None

    def _import_dependencies(self) -> tuple[Any, Any]:
        """Import torch and diffusers lazily so cloud/CPU installs stay lightweight."""
        try:
            import torch  # type: ignore
            import diffusers  # type: ignore
        except ImportError as exc:
            raise ModelConfigurationError(
                "Local Diffusers inference requires `torch` and `diffusers`, which are not installed."
            ) from exc
        return torch, diffusers

    def _detect_device(self, torch_module: Any) -> tuple[str, Any]:
        """Select CUDA or MPS when available, falling back to CPU float32."""
        if torch_module.cuda.is_available():
            return "cuda", torch_module.float16
        if hasattr(torch_module.backends, "mps") and torch_module.backends.mps.is_available():
            return "mps", torch_module.float16
        return "cpu", torch_module.float32

    def _load_pipeline(self) -> tuple[Any, Any, str]:
        """Load and cache the Diffusers pipeline on the detected device."""
        torch_module, diffusers_module = self._import_dependencies()
        if self._pipeline is not None and self._device is not None:
            return self._pipeline, torch_module, self._device

        device, dtype = self._detect_device(torch_module)
        logger.info("Loading local Diffusers pipeline model=%s on device=%s", self.model_id, device)

        load_kwargs: Dict[str, Any] = {"torch_dtype": dtype}
        if self.hf_token:
            load_kwargs["token"] = self.hf_token

        try:
            pipeline = diffusers_module.DiffusionPipeline.from_pretrained(self.model_id, **load_kwargs)
            pipeline = pipeline.to(device)
        except Exception as exc:
            raise ModelUnavailableError(
                f"Failed to load local Diffusers model '{self.model_id}': {exc}",
                remediation=(
                    "Ensure you have sufficient disk space, RAM/VRAM, and valid Hugging Face access "
                    "if the model requires authentication."
                ),
            ) from exc

        self._pipeline = pipeline
        self._device = device
        return pipeline, torch_module, device

    def generate(self, params: GenerationParams) -> GenerationOutput:
        """Run local diffusion inference and return the generated image."""
        pipeline, torch_module, device = self._load_pipeline()
        seed_to_use = params.seed if params.seed is not None else random.randint(1, 2_147_483_647)

        generator = torch_module.Generator(device="cpu").manual_seed(seed_to_use)
        steps = params.num_inference_steps or self.capabilities.default_steps
        steps = max(self.capabilities.min_steps, min(self.capabilities.max_steps, steps))

        call_kwargs: Dict[str, Any] = {
            "prompt": params.prompt,
            "width": params.width,
            "height": params.height,
            "num_inference_steps": steps,
            "generator": generator,
        }
        applied: Dict[str, Any] = {
            "model": self.model_id,
            "device": device,
            "width": params.width,
            "height": params.height,
            "num_inference_steps": steps,
            "seed": seed_to_use,
        }

        if self.capabilities.supports_negative_prompt and params.negative_prompt:
            call_kwargs["negative_prompt"] = params.negative_prompt
            applied["negative_prompt_used"] = True

        if self.capabilities.supports_guidance_scale and params.guidance_scale is not None:
            call_kwargs["guidance_scale"] = params.guidance_scale
            applied["guidance_scale"] = params.guidance_scale

        start_time = time.perf_counter()
        try:
            result = pipeline(**call_kwargs)
            image = result.images[0]
        except Exception as exc:
            raise GenerationFailedError(
                f"Local Diffusers generation failed on device '{device}': {exc}",
                remediation="Consider switching `AI_PROVIDER=huggingface` for serverless GPU inference.",
            ) from exc

        elapsed = round(time.perf_counter() - start_time, 2)
        return GenerationOutput(
            image=ensure_rgb_image(image),
            provider_name=self.provider_name,
            model_id=self.model_id,
            seed_used=seed_to_use,
            elapsed_seconds=elapsed,
            applied_parameters=applied,
        )

    def health_check(self) -> Dict[str, Any]:
        """Return local Diffusers runtime availability without forcing model download."""
        try:
            torch_module, _ = self._import_dependencies()
            device, _ = self._detect_device(torch_module)
            return {
                "provider": self.provider_name,
                "model_id": self.model_id,
                "ready": True,
                "device": device,
            }
        except ModelConfigurationError as exc:
            return {
                "provider": self.provider_name,
                "model_id": self.model_id,
                "ready": False,
                "error": str(exc),
            }

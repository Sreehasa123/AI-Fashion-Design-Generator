"""Fal.ai REST API provider for text-to-image generation."""

from __future__ import annotations

import io
import logging
import random
import time
from typing import Any, Dict

import requests
from PIL import Image, UnidentifiedImageError

from backend.ai.model_config import ModelCapabilities, validate_provider_and_model
from backend.ai.providers.base_provider import (
    BaseImageProvider,
    GenerationFailedError,
    GenerationOutput,
    GenerationParams,
    InvalidCredentialsError,
    MissingCredentialsError,
    ModelUnavailableError,
    NetworkTimeoutError,
    PaymentRequiredError,
    RateLimitError,
)
from backend.utils.image_utils import ensure_rgb_image

logger = logging.getLogger(__name__)

FAL_RUN_BASE_URL = "https://fal.run"


class FalProvider(BaseImageProvider):
    """Hosted text-to-image generation via Fal.ai synchronous REST endpoint."""

    provider_name = "fal"

    def __init__(
        self,
        api_key: str,
        model_id: str = "fal-ai/flux/schnell",
        timeout: int = 120,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model_id = (model_id or "fal-ai/flux/schnell").strip()
        self.timeout = max(10, int(timeout))
        self.capabilities: ModelCapabilities = validate_provider_and_model(
            self.provider_name,
            self.model_id,
        )

    def generate(self, params: GenerationParams) -> GenerationOutput:
        """Submit a text-to-image request to https://fal.run/<model_id>."""
        if not self.api_key:
            raise MissingCredentialsError(
                "Fal.ai API key (FAL_KEY) is not configured.",
                remediation=(
                    "1. Create an API key at https://fal.ai/dashboard/keys.\n"
                    "2. Paste it into the sidebar **Fal.ai API Key** box or set `FAL_KEY=...` in `.env`."
                ),
            )

        steps = params.num_inference_steps or self.capabilities.default_steps
        steps = max(self.capabilities.min_steps, min(self.capabilities.max_steps, steps))
        seed_to_use = params.seed if params.seed is not None else random.randint(1, 2_147_483_647)

        payload: Dict[str, Any] = {
            "prompt": params.prompt,
            "image_size": {"width": params.width, "height": params.height},
            "num_inference_steps": steps,
            "num_images": 1,
            "seed": seed_to_use,
            "enable_safety_checker": True,
        }
        applied: Dict[str, Any] = {
            "model": self.model_id,
            "width": params.width,
            "height": params.height,
            "num_inference_steps": steps,
            "seed": seed_to_use,
            "negative_prompt_used": False,
        }

        if self.capabilities.supports_guidance_scale and params.guidance_scale is not None:
            payload["guidance_scale"] = params.guidance_scale
            applied["guidance_scale"] = params.guidance_scale

        headers = {
            "Authorization": f"Key {self.api_key}",
            "Content-Type": "application/json",
        }
        endpoint = f"{FAL_RUN_BASE_URL}/{self.model_id.lstrip('/')}"

        logger.info("Submitting text-to-image request to provider=%s model=%s", self.provider_name, self.model_id)
        start_time = time.perf_counter()

        try:
            response = requests.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
        except requests.Timeout as exc:
            raise NetworkTimeoutError(
                f"Fal.ai request timed out after {self.timeout} seconds.",
                remediation="Increase `AI_REQUEST_TIMEOUT` in `.env` and retry.",
            ) from exc
        except requests.RequestException as exc:
            raise NetworkTimeoutError(
                f"Network error contacting Fal.ai: {exc}",
                remediation="Verify your internet connection and retry.",
            ) from exc

        elapsed = round(time.perf_counter() - start_time, 2)

        if response.status_code in (401, 403):
            raise InvalidCredentialsError(
                "Fal.ai rejected your API key (HTTP 401/403).",
                remediation="Verify `FAL_KEY` in the sidebar or `.env`.",
                status_code=response.status_code,
            )
        if response.status_code == 402:
            raise PaymentRequiredError(
                "Fal.ai returned HTTP 402 Payment Required: insufficient credits or balance exhausted.",
                remediation=(
                    "Add credits at https://fal.ai/dashboard/billing or switch `AI_PROVIDER` in the sidebar."
                ),
                status_code=402,
            )
        if response.status_code == 429:
            raise RateLimitError(
                "Fal.ai rate limit reached (HTTP 429).",
                remediation="Wait briefly before retrying.",
                status_code=429,
            )
        if response.status_code in (404, 502, 503, 504):
            raise ModelUnavailableError(
                f"Fal.ai model '{self.model_id}' is unavailable (HTTP {response.status_code}).",
                remediation="Check `FAL_MODEL_ID` (default: `fal-ai/flux/schnell`).",
                status_code=response.status_code,
            )
        if response.status_code >= 400:
            raise GenerationFailedError(
                f"Fal.ai generation failed (HTTP {response.status_code}): {response.text[:240]}",
                status_code=response.status_code,
            )

        try:
            data = response.json()
            images = data.get("images") or []
            if not images or not images[0].get("url"):
                raise GenerationFailedError("Fal.ai response did not contain a generated image URL.")
            img_resp = requests.get(images[0]["url"], timeout=self.timeout)
            img_resp.raise_for_status()
            with Image.open(io.BytesIO(img_resp.content)) as img:
                clean_image = ensure_rgb_image(img)
        except GenerationFailedError:
            raise
        except (ValueError, requests.RequestException, UnidentifiedImageError, OSError) as exc:
            raise GenerationFailedError(f"Failed to retrieve Fal.ai generated image: {exc}") from exc

        return GenerationOutput(
            image=clean_image,
            provider_name=self.provider_name,
            model_id=self.model_id,
            seed_used=data.get("seed", seed_to_use),
            elapsed_seconds=elapsed,
            applied_parameters=applied,
        )

    def health_check(self) -> Dict[str, Any]:
        """Return safe readiness metadata for Fal.ai."""
        return {
            "provider": self.provider_name,
            "model_id": self.model_id,
            "credentials_present": bool(self.api_key),
            "ready": bool(self.api_key),
            "timeout_seconds": self.timeout,
        }

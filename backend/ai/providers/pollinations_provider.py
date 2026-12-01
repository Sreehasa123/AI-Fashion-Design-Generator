"""Pollinations AI provider (gen.pollinations.ai) for text-to-image generation."""

from __future__ import annotations

import io
import logging
import random
import time
from typing import Any, Dict
from urllib.parse import quote

import requests
from PIL import Image, UnidentifiedImageError

from backend.ai.model_config import ModelCapabilities, validate_provider_and_model
from backend.ai.providers.base_provider import (
    BaseImageProvider,
    GenerationFailedError,
    GenerationOutput,
    GenerationParams,
    InvalidCredentialsError,
    ModelUnavailableError,
    NetworkTimeoutError,
    PaymentRequiredError,
    RateLimitError,
)
from backend.utils.image_utils import ensure_rgb_image

logger = logging.getLogger(__name__)

POLLINATIONS_IMAGE_BASE_URL = "https://gen.pollinations.ai/image"


class PollinationsProvider(BaseImageProvider):
    """Hosted text-to-image generation via Pollinations AI (gen.pollinations.ai)."""

    provider_name = "pollinations"

    def __init__(
        self,
        model_id: str = "flux",
        api_key: str = "",
        timeout: int = 120,
    ) -> None:
        self.model_id = (model_id or "flux").strip()
        self.api_key = (api_key or "").strip()
        self.timeout = max(10, int(timeout))
        self.capabilities: ModelCapabilities = validate_provider_and_model(
            self.provider_name,
            self.model_id,
        )

    def generate(self, params: GenerationParams) -> GenerationOutput:
        """Request an image from gen.pollinations.ai and decode it strictly via Pillow."""
        seed_to_use = params.seed if params.seed is not None else random.randint(1, 2_147_483_647)
        encoded_prompt = quote(params.prompt, safe="")
        url = f"{POLLINATIONS_IMAGE_BASE_URL}/{encoded_prompt}"

        query_params: Dict[str, Any] = {
            "model": self.model_id,
            "width": params.width,
            "height": params.height,
            "seed": seed_to_use,
            "nologo": "true",
            "safe": "true",
        }
        headers: Dict[str, str] = {"Accept": "image/*"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        applied: Dict[str, Any] = {
            "model": self.model_id,
            "width": params.width,
            "height": params.height,
            "seed": seed_to_use,
            "negative_prompt_used": False,
        }

        logger.info("Submitting text-to-image request to provider=%s model=%s", self.provider_name, self.model_id)
        start_time = time.perf_counter()

        try:
            response = requests.get(
                url,
                params=query_params,
                headers=headers,
                timeout=self.timeout,
            )
        except requests.Timeout as exc:
            raise NetworkTimeoutError(
                f"Pollinations AI request timed out after {self.timeout} seconds.",
                remediation="Increase `AI_REQUEST_TIMEOUT` in `.env` or retry shortly.",
            ) from exc
        except requests.RequestException as exc:
            raise NetworkTimeoutError(
                f"Network error contacting Pollinations AI: {exc}",
                remediation="Check your internet connectivity and retry.",
            ) from exc

        elapsed = round(time.perf_counter() - start_time, 2)

        if response.status_code in (401, 403):
            raise InvalidCredentialsError(
                "Pollinations AI rejected the request (authentication or API key required).",
                remediation=(
                    "Get a free API key at https://enter.pollinations.ai, paste it into "
                    "`POLLINATIONS_API_KEY` (sidebar or `.env`), and retry."
                ),
                status_code=response.status_code,
            )
        if response.status_code == 402:
            raise PaymentRequiredError(
                "Pollinations AI returned HTTP 402 Payment Required (insufficient balance/credits).",
                remediation=(
                    "Top up credits or complete free quests at https://enter.pollinations.ai, "
                    "or switch to another configured provider in the sidebar."
                ),
                status_code=402,
            )
        if response.status_code == 429:
            raise RateLimitError(
                "Pollinations AI rate limit reached.",
                remediation="Wait a few seconds and retry, or add a personal `POLLINATIONS_API_KEY` from https://enter.pollinations.ai.",
                status_code=429,
            )
        if response.status_code in (404, 502, 503, 504):
            raise ModelUnavailableError(
                f"Pollinations AI model '{self.model_id}' is temporarily unavailable (HTTP {response.status_code}).",
                remediation="Try again shortly or verify `POLLINATIONS_MODEL_ID` (e.g., `flux` or `zimage`).",
                status_code=response.status_code,
            )
        if response.status_code >= 400:
            raise GenerationFailedError(
                f"Pollinations AI returned HTTP {response.status_code}: {response.text[:240]}",
                remediation="Verify your prompt length and provider configuration, or try another provider.",
                status_code=response.status_code,
            )

        try:
            with Image.open(io.BytesIO(response.content)) as img:
                clean_image = ensure_rgb_image(img)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise GenerationFailedError(
                f"Pollinations AI did not return a valid image payload: {exc}",
                remediation="Verify `POLLINATIONS_API_KEY` or switch providers.",
            ) from exc

        return GenerationOutput(
            image=clean_image,
            provider_name=self.provider_name,
            model_id=self.model_id,
            seed_used=seed_to_use,
            elapsed_seconds=elapsed,
            applied_parameters=applied,
        )

    def health_check(self) -> Dict[str, Any]:
        """Return safe readiness metadata for Pollinations AI."""
        return {
            "provider": self.provider_name,
            "model_id": self.model_id,
            "api_key_present": bool(self.api_key),
            "ready": True,
            "timeout_seconds": self.timeout,
        }

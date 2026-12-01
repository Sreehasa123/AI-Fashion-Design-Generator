"""Hugging Face Inference Providers implementation for text-to-image generation."""

from __future__ import annotations

import inspect
import logging
import random
import time
from typing import Any, Dict, Optional

import requests
from huggingface_hub import InferenceClient
from huggingface_hub.errors import HfHubHTTPError
from PIL import Image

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


class HuggingFaceProvider(BaseImageProvider):
    """Hosted text-to-image generation via Hugging Face Inference Providers."""

    provider_name = "huggingface"

    def __init__(
        self,
        api_token: str,
        model_id: str,
        inference_provider: str = "auto",
        timeout: int = 120,
    ) -> None:
        self.api_token = (api_token or "").strip()
        self.model_id = (model_id or "").strip()
        self.inference_provider = (inference_provider or "auto").strip() or "auto"
        self.timeout = max(10, int(timeout))
        self.capabilities: ModelCapabilities = validate_provider_and_model(
            self.provider_name,
            self.model_id,
        )

    def _build_client(self) -> InferenceClient:
        """Create an authenticated InferenceClient instance with configured timeout."""
        if not self.api_token:
            raise MissingCredentialsError(
                "Hugging Face API token (HF_TOKEN) is not configured.",
                remediation=(
                    "1. Visit https://huggingface.co/settings/tokens and create a Fine-Grained or "
                    "User Access Token with 'Make calls to Inference Providers' permission.\n"
                    "2. Copy `.env.example` to `.env` in the project root.\n"
                    "3. Set `HF_TOKEN=hf_your_token_here` and restart the application."
                ),
            )

        client_kwargs: Dict[str, Any] = {
            "token": self.api_token,
            "timeout": self.timeout,
        }
        sig = inspect.signature(InferenceClient.__init__)
        if "provider" in sig.parameters and self.inference_provider:
            client_kwargs["provider"] = self.inference_provider

        return InferenceClient(**client_kwargs)

    def _build_call_kwargs(self, params: GenerationParams, client: InferenceClient) -> tuple[Dict[str, Any], Dict[str, Any]]:
        """Assemble only parameters supported by both the model and InferenceClient."""
        sig = inspect.signature(client.text_to_image)
        accepted_params = sig.parameters
        accepts_var_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in accepted_params.values()
        )

        def supports_arg(name: str) -> bool:
            return accepts_var_kwargs or name in accepted_params

        kwargs: Dict[str, Any] = {
            "prompt": params.prompt,
            "model": self.model_id,
        }
        applied: Dict[str, Any] = {
            "model": self.model_id,
            "inference_provider": self.inference_provider,
        }

        if self.capabilities.supports_negative_prompt and params.negative_prompt:
            if supports_arg("negative_prompt"):
                kwargs["negative_prompt"] = params.negative_prompt
                applied["negative_prompt_used"] = True
            else:
                applied["negative_prompt_used"] = False
        else:
            applied["negative_prompt_used"] = False

        if self.capabilities.supports_dimensions:
            if supports_arg("width"):
                kwargs["width"] = params.width
                applied["width"] = params.width
            if supports_arg("height"):
                kwargs["height"] = params.height
                applied["height"] = params.height

        steps = params.num_inference_steps or self.capabilities.default_steps
        steps = max(self.capabilities.min_steps, min(self.capabilities.max_steps, steps))
        if self.capabilities.supports_num_inference_steps and supports_arg("num_inference_steps"):
            kwargs["num_inference_steps"] = steps
            applied["num_inference_steps"] = steps

        if self.capabilities.supports_guidance_scale and params.guidance_scale is not None:
            if supports_arg("guidance_scale"):
                clamped_guidance = max(0.0, min(self.capabilities.max_guidance_scale, params.guidance_scale))
                kwargs["guidance_scale"] = clamped_guidance
                applied["guidance_scale"] = clamped_guidance

        seed_to_use = params.seed if params.seed is not None else random.randint(1, 2_147_483_647)
        if self.capabilities.supports_seed:
            if supports_arg("seed"):
                kwargs["seed"] = seed_to_use
                applied["seed"] = seed_to_use
            elif "extra_body" in accepted_params:
                kwargs["extra_body"] = {"seed": seed_to_use}
                applied["seed"] = seed_to_use

        return kwargs, applied

    def _map_http_error(self, exc: HfHubHTTPError) -> Exception:
        """Translate Hugging Face HTTP errors into domain-specific exceptions."""
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
        detail = str(exc)

        if status_code in (401, 403):
            return InvalidCredentialsError(
                "Hugging Face rejected your API token (authentication or permission error).",
                remediation=(
                    "Verify that `HF_TOKEN` in `.env` is valid, not expired, and has "
                    "'Make calls to Inference Providers' permission enabled."
                ),
                status_code=status_code,
            )
        if status_code == 402:
            return PaymentRequiredError(
                "Hugging Face returned HTTP 402 Payment Required: your account has insufficient "
                "or exhausted inference credits for this model.",
                remediation=(
                    "1. Switch **AI Provider** in the left sidebar (or `AI_PROVIDER` in `.env`) to "
                    "`pollinations`, `together`, `fal`, or `local_diffusers`.\n"
                    "2. Or add Inference Providers credits / upgrade to Hugging Face PRO at "
                    "https://huggingface.co/settings/billing."
                ),
                status_code=402,
            )
        if status_code == 429:
            return RateLimitError(
                "Hugging Face Inference API rate limit or monthly credit quota reached.",
                remediation="Wait briefly and retry, or check your Hugging Face Inference Providers billing/quota.",
                status_code=429,
            )
        if status_code == 404:
            return ModelUnavailableError(
                f"Model '{self.model_id}' was not found or is not available on provider '{self.inference_provider}'.",
                remediation=(
                    "Verify `HF_MODEL_ID` and `HF_INFERENCE_PROVIDER` in `.env`. "
                    "Recommended default: `HF_MODEL_ID=black-forest-labs/FLUX.1-schnell` with `HF_INFERENCE_PROVIDER=auto`."
                ),
                status_code=404,
            )
        if status_code in (400, 422):
            return ModelUnavailableError(
                f"Model '{self.model_id}' rejected the request parameters: {detail}",
                remediation="Try default dimensions (1024x1024) or verify that the selected model supports text-to-image.",
                status_code=status_code,
            )
        if status_code in (502, 503, 504):
            return ModelUnavailableError(
                f"Model '{self.model_id}' is temporarily unavailable or warming up (HTTP {status_code}).",
                remediation="Please retry in 15-30 seconds while the serverless inference worker initializes.",
                status_code=status_code,
            )

        return GenerationFailedError(
            f"Hugging Face inference failed (HTTP {status_code}): {detail}",
            remediation="Check your network connection and Hugging Face Inference status.",
            status_code=status_code,
        )

    def generate(self, params: GenerationParams) -> GenerationOutput:
        """Call Hugging Face InferenceClient.text_to_image and return a validated PIL image."""
        client = self._build_client()
        kwargs, applied = self._build_call_kwargs(params, client)

        logger.info(
            "Submitting text-to-image request to provider=%s subprovider=%s model=%s",
            self.provider_name,
            self.inference_provider,
            self.model_id,
        )
        start_time = time.perf_counter()

        try:
            result = client.text_to_image(**kwargs)
        except HfHubHTTPError as exc:
            logger.warning("Hugging Face HTTP error: %s", exc)
            raise self._map_http_error(exc) from exc
        except (requests.Timeout, TimeoutError) as exc:
            logger.warning("Hugging Face request timed out after %ss", self.timeout)
            raise NetworkTimeoutError(
                f"Image generation request timed out after {self.timeout} seconds.",
                remediation="Increase `AI_REQUEST_TIMEOUT` in `.env` or retry during lower load.",
            ) from exc
        except (requests.ConnectionError, OSError) as exc:
            logger.warning("Network failure reaching Hugging Face: %s", exc)
            raise NetworkTimeoutError(
                f"Network error while contacting Hugging Face Inference API: {exc}",
                remediation="Verify your internet connection, proxy settings, and firewall access to router.huggingface.co.",
            ) from exc
        except Exception as exc:
            exc_name = type(exc).__name__
            if "Timeout" in exc_name:
                raise NetworkTimeoutError(
                    f"Image generation timed out ({exc_name}).",
                    remediation="Increase `AI_REQUEST_TIMEOUT` in `.env` and try again.",
                ) from exc
            if "Connect" in exc_name or "Network" in exc_name:
                raise NetworkTimeoutError(
                    f"Network connection failed ({exc_name}): {exc}",
                    remediation="Check your internet connectivity and retry.",
                ) from exc
            if "401" in str(exc) or "403" in str(exc) or "Unauthorized" in str(exc):
                raise InvalidCredentialsError(
                    "Authentication failed with Hugging Face Inference API.",
                    remediation="Verify your `HF_TOKEN` in `.env` has Inference Providers access.",
                ) from exc
            lowered_err = str(exc).lower()
            if (
                "402" in lowered_err
                or "payment required" in lowered_err
                or "prepaid credits" in lowered_err
                or "monthly included credits" in lowered_err
                or "insufficient" in lowered_err
            ):
                raise PaymentRequiredError(
                    "Hugging Face returned HTTP 402 Payment Required: insufficient inference credits.",
                    remediation=(
                        "Switch **AI Provider** in the sidebar (or `AI_PROVIDER` in `.env`) to "
                        "`pollinations`, `together`, `fal`, or `local_diffusers`, or add Hugging Face "
                        "billing credits at https://huggingface.co/settings/billing."
                    ),
                    status_code=402,
                ) from exc
            if "429" in str(exc):
                raise RateLimitError(
                    "Hugging Face rate limit reached.",
                    remediation="Wait a moment and retry, or check your HF account inference quota.",
                    status_code=429,
                ) from exc
            logger.exception("Unexpected error during Hugging Face generation")
            raise GenerationFailedError(
                f"Image generation failed unexpectedly: {exc}",
                remediation="Verify your model configuration and try again.",
            ) from exc

        elapsed = round(time.perf_counter() - start_time, 2)

        if not isinstance(result, Image.Image):
            raise GenerationFailedError(
                f"Provider returned unexpected object type '{type(result).__name__}' instead of an image.",
                remediation="Verify that the configured model supports text-to-image output.",
            )

        clean_image = ensure_rgb_image(result)
        return GenerationOutput(
            image=clean_image,
            provider_name=self.provider_name,
            model_id=self.model_id,
            seed_used=applied.get("seed"),
            elapsed_seconds=elapsed,
            applied_parameters=applied,
        )

    def health_check(self) -> Dict[str, Any]:
        """Return safe readiness metadata for Hugging Face Inference."""
        return {
            "provider": self.provider_name,
            "inference_provider": self.inference_provider,
            "model_id": self.model_id,
            "credentials_present": bool(self.api_token),
            "ready": bool(self.api_token),
            "timeout_seconds": self.timeout,
        }

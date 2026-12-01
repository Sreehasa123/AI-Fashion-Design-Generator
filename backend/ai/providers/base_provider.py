"""Base provider interface and structured AI error taxonomy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from PIL import Image


class AIProviderError(RuntimeError):
    """Base exception for all AI image generation provider failures."""

    def __init__(self, message: str, remediation: str = "", status_code: Optional[int] = None) -> None:
        self.remediation = remediation
        self.status_code = status_code
        super().__init__(message)


class MissingCredentialsError(AIProviderError):
    """Raised when required API credentials are absent."""


class InvalidCredentialsError(AIProviderError):
    """Raised when API credentials are rejected (HTTP 401/403)."""


class RateLimitError(AIProviderError):
    """Raised when the provider rate limit or quota is exceeded (HTTP 429)."""


class PaymentRequiredError(AIProviderError):
    """Raised when the provider requires payment or has insufficient credits (HTTP 402)."""


class ModelUnavailableError(AIProviderError):
    """Raised when a model endpoint is unavailable, loading, or unsupported (HTTP 404/503)."""


class NetworkTimeoutError(AIProviderError):
    """Raised when a provider request fails due to network issues or timeout."""


class GenerationFailedError(AIProviderError):
    """Raised when inference completes abnormally or returns an invalid image payload."""


@dataclass(frozen=True)
class GenerationParams:
    """Parameters passed to a text-to-image provider."""

    prompt: str
    negative_prompt: Optional[str] = None
    width: int = 1024
    height: int = 1024
    num_inference_steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    seed: Optional[int] = None


@dataclass
class GenerationOutput:
    """Result returned by a text-to-image provider."""

    image: Image.Image
    provider_name: str
    model_id: str
    seed_used: Optional[int]
    elapsed_seconds: float
    applied_parameters: Dict[str, Any] = field(default_factory=dict)


class BaseImageProvider(ABC):
    """Abstract contract implemented by all image generation providers."""

    provider_name: str = "base"

    @abstractmethod
    def generate(self, params: GenerationParams) -> GenerationOutput:
        """Generate a single PIL image from text prompt and parameters."""

    @abstractmethod
    def health_check(self) -> Dict[str, Any]:
        """Return provider readiness status without exposing secrets."""

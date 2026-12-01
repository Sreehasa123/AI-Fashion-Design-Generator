"""Tests for AI provider configuration, error handling, and mocked generation."""

from unittest.mock import MagicMock, patch

import pytest
import requests
from huggingface_hub.errors import HfHubHTTPError
from PIL import Image

from backend.ai.model_config import ModelConfigurationError, validate_provider_and_model
from backend.ai.providers.base_provider import (
    GenerationFailedError,
    GenerationParams,
    InvalidCredentialsError,
    MissingCredentialsError,
    ModelUnavailableError,
    NetworkTimeoutError,
    RateLimitError,
)
from backend.ai.providers.huggingface_provider import HuggingFaceProvider
from backend.services.design_service import DesignService
from config import AppConfig


def _make_test_config(tmp_path, token: str = "hf_test_token", model_id: str = "black-forest-labs/FLUX.1-schnell") -> AppConfig:
    return AppConfig(
        app_name="STYLEGEN AI",
        app_subtitle="Test",
        ai_provider="huggingface",
        hf_token=token,
        hf_model_id=model_id,
        hf_inference_provider="auto",
        local_model_id="stabilityai/stable-diffusion-xl-base-1.0",
        ai_request_timeout=30,
        output_directory=tmp_path / "generated_designs",
        database_path=tmp_path / "test.db",
        log_level="INFO",
        max_upload_size_mb=5,
    )


def test_provider_and_model_validation():
    caps = validate_provider_and_model("huggingface", "black-forest-labs/FLUX.1-schnell")
    assert caps.supports_negative_prompt is False
    assert caps.supports_guidance_scale is False

    sdxl_caps = validate_provider_and_model("huggingface", "stabilityai/stable-diffusion-xl-base-1.0")
    assert sdxl_caps.supports_negative_prompt is True
    assert sdxl_caps.supports_guidance_scale is True

    with pytest.raises(ModelConfigurationError, match="Unsupported AI_PROVIDER"):
        validate_provider_and_model("unknown_provider", "black-forest-labs/FLUX.1-schnell")

    with pytest.raises(ModelConfigurationError, match="owner/model-name"):
        validate_provider_and_model("huggingface", "invalid-model-no-slash")


def test_missing_hf_token_raises_clear_error():
    provider = HuggingFaceProvider(
        api_token="",
        model_id="black-forest-labs/FLUX.1-schnell",
    )
    with pytest.raises(MissingCredentialsError, match="HF_TOKEN"):
        provider.generate(GenerationParams(prompt="A silk saree"))


def test_huggingface_provider_respects_model_capabilities():
    flux_provider = HuggingFaceProvider(
        api_token="hf_dummy",
        model_id="black-forest-labs/FLUX.1-schnell",
    )
    mock_client = MagicMock()
    mock_client.text_to_image.return_value = Image.new("RGB", (512, 512), color=(100, 50, 150))

    with patch.object(flux_provider, "_build_client", return_value=mock_client):
        out = flux_provider.generate(
            GenerationParams(
                prompt="Lavender silk Anarkali",
                negative_prompt="blurry",
                guidance_scale=7.5,
                num_inference_steps=4,
                seed=123,
            )
        )
    assert out.seed_used == 123
    call_kwargs = mock_client.text_to_image.call_args.kwargs
    # FLUX.1-schnell must NOT receive unsupported negative_prompt or guidance_scale
    assert "negative_prompt" not in call_kwargs
    assert "guidance_scale" not in call_kwargs
    assert call_kwargs["num_inference_steps"] == 4


def _make_hf_http_error(status_code: int) -> HfHubHTTPError:
    response = MagicMock()
    response.status_code = status_code
    response.headers = {}
    err = HfHubHTTPError(f"HTTP {status_code}", response=response)
    err.response = response
    return err


@pytest.mark.parametrize(
    "status_code,expected_exc",
    [
        (401, InvalidCredentialsError),
        (403, InvalidCredentialsError),
        (429, RateLimitError),
        (404, ModelUnavailableError),
        (503, ModelUnavailableError),
    ],
)
def test_huggingface_http_error_mapping(status_code, expected_exc):
    provider = HuggingFaceProvider(
        api_token="hf_dummy",
        model_id="stabilityai/stable-diffusion-xl-base-1.0",
    )
    mock_client = MagicMock()
    mock_client.text_to_image.side_effect = _make_hf_http_error(status_code)

    with patch.object(provider, "_build_client", return_value=mock_client):
        with pytest.raises(expected_exc):
            provider.generate(GenerationParams(prompt="Silk gown"))


def test_huggingface_network_timeout_and_invalid_payload():
    provider = HuggingFaceProvider(
        api_token="hf_dummy",
        model_id="black-forest-labs/FLUX.1-schnell",
    )
    mock_client = MagicMock()
    mock_client.text_to_image.side_effect = requests.Timeout("timed out")

    with patch.object(provider, "_build_client", return_value=mock_client):
        with pytest.raises(NetworkTimeoutError):
            provider.generate(GenerationParams(prompt="Cotton kurti"))

    mock_client.text_to_image.side_effect = None
    mock_client.text_to_image.return_value = "not-an-image"
    with patch.object(provider, "_build_client", return_value=mock_client):
        with pytest.raises(GenerationFailedError):
            provider.generate(GenerationParams(prompt="Cotton kurti"))


def test_design_service_end_to_end_mocked_success_and_failure(tmp_path):
    cfg = _make_test_config(tmp_path)
    service = DesignService(config=cfg)

    payload = {
        "collection": "Women",
        "garment_type": "Anarkali",
        "fabric": "Silk",
        "primary_color": "Lavender",
        "primary_color_hex": "#B57EDC",
        "secondary_color": "Gold",
        "secondary_color_hex": "#D4AF37",
        "occasion": "Wedding",
        "fashion_style": "Fusion",
        "sleeve_design": "Full Sleeves",
        "neck_design": "Round Neck",
        "pattern": "Embroidery",
        "fit_silhouette": "Flared",
        "presentation_mode": "Fashion Editorial Presentation",
        "custom_description": "Golden hem border",
        "width": 1024,
        "height": 1024,
        "num_inference_steps": 4,
        "seed": 100,
        "num_variations": 2,
    }

    fake_img = Image.new("RGB", (1024, 1024), color=(181, 126, 220))
    with patch("huggingface_hub.InferenceClient.text_to_image", return_value=fake_img):
        result = service.generate_and_save(payload)

    assert len(result.records) == 2
    assert result.records[0].seed_used == 100
    assert result.records[1].seed_used == 101
    assert len(service.list_gallery_designs()) == 2

    # Failure must NOT be saved as successful
    with patch("huggingface_hub.InferenceClient.text_to_image", side_effect=_make_hf_http_error(429)):
        with pytest.raises(RateLimitError):
            service.generate_and_save(payload)

    assert len(service.list_gallery_designs()) == 2
    failed_history = service.list_history_records(status_filter="Failed")
    assert len(failed_history) == 1
    assert failed_history[0].status == "failed"
    assert failed_history[0].image_path == ""

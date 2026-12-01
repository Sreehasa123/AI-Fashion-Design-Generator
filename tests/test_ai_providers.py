"""Tests for AI provider configuration, error handling, and mocked generation."""

import base64
import io
from unittest.mock import MagicMock, patch

import pytest
import requests
from huggingface_hub.errors import HfHubHTTPError
from PIL import Image

from backend.ai.image_generator import create_provider
from backend.ai.model_config import ModelConfigurationError, validate_provider_and_model
from backend.ai.providers.base_provider import (
    GenerationFailedError,
    GenerationParams,
    InvalidCredentialsError,
    MissingCredentialsError,
    ModelUnavailableError,
    NetworkTimeoutError,
    PaymentRequiredError,
    RateLimitError,
)
from backend.ai.providers.fal_provider import FalProvider
from backend.ai.providers.huggingface_provider import HuggingFaceProvider
from backend.ai.providers.pollinations_provider import PollinationsProvider
from backend.ai.providers.together_provider import TogetherProvider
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
        (402, PaymentRequiredError),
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


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(180, 120, 210)).save(buf, format="PNG")
    return buf.getvalue()


def test_huggingface_402_string_fallback_raises_payment_required():
    provider = HuggingFaceProvider(
        api_token="hf_dummy",
        model_id="black-forest-labs/FLUX.1-schnell",
    )
    mock_client = MagicMock()
    mock_client.text_to_image.side_effect = RuntimeError(
        "402 Client Error: Payment Required — you have exceeded your monthly included credits"
    )
    with patch.object(provider, "_build_client", return_value=mock_client):
        with pytest.raises(PaymentRequiredError, match="402"):
            provider.generate(GenerationParams(prompt="Silk Anarkali"))


def test_pollinations_provider_success_and_errors():
    provider = PollinationsProvider(model_id="flux", api_key="sk_test")

    ok_resp = MagicMock(status_code=200, content=_png_bytes())
    with patch("backend.ai.providers.pollinations_provider.requests.get", return_value=ok_resp):
        out = provider.generate(GenerationParams(prompt="Lavender silk saree", seed=77))
    assert out.provider_name == "pollinations"
    assert out.seed_used == 77

    pay_resp = MagicMock(status_code=402, text="Payment Required")
    with patch("backend.ai.providers.pollinations_provider.requests.get", return_value=pay_resp):
        with pytest.raises(PaymentRequiredError):
            provider.generate(GenerationParams(prompt="Lavender silk saree"))

    bad_resp = MagicMock(status_code=200, content=b"not-an-image")
    with patch("backend.ai.providers.pollinations_provider.requests.get", return_value=bad_resp):
        with pytest.raises(GenerationFailedError):
            provider.generate(GenerationParams(prompt="Lavender silk saree"))


def test_together_provider_success_and_errors():
    missing = TogetherProvider(api_key="", model_id="black-forest-labs/FLUX.1-schnell-Free")
    with pytest.raises(MissingCredentialsError):
        missing.generate(GenerationParams(prompt="Silk kurti"))

    provider = TogetherProvider(api_key="together_test", model_id="black-forest-labs/FLUX.1-schnell-Free")
    b64_img = base64.b64encode(_png_bytes()).decode("ascii")
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"data": [{"b64_json": b64_img}]}

    with patch("backend.ai.providers.together_provider.requests.post", return_value=ok_resp):
        out = provider.generate(GenerationParams(prompt="Silk kurti", seed=55))
    assert out.provider_name == "together"
    assert out.seed_used == 55

    pay_resp = MagicMock(status_code=402, text="Insufficient credits")
    with patch("backend.ai.providers.together_provider.requests.post", return_value=pay_resp):
        with pytest.raises(PaymentRequiredError):
            provider.generate(GenerationParams(prompt="Silk kurti"))


def test_fal_provider_success_and_errors():
    missing = FalProvider(api_key="", model_id="fal-ai/flux/schnell")
    with pytest.raises(MissingCredentialsError):
        missing.generate(GenerationParams(prompt="Velvet sherwani"))

    provider = FalProvider(api_key="fal_test", model_id="fal-ai/flux/schnell")
    post_resp = MagicMock(status_code=200)
    post_resp.json.return_value = {"images": [{"url": "https://cdn.fal.media/out.png"}], "seed": 99}
    img_resp = MagicMock(status_code=200, content=_png_bytes())
    img_resp.raise_for_status = MagicMock()

    with patch("backend.ai.providers.fal_provider.requests.post", return_value=post_resp):
        with patch("backend.ai.providers.fal_provider.requests.get", return_value=img_resp):
            out = provider.generate(GenerationParams(prompt="Velvet sherwani", seed=99))
    assert out.provider_name == "fal"
    assert out.seed_used == 99

    pay_resp = MagicMock(status_code=402, text="Balance exhausted")
    with patch("backend.ai.providers.fal_provider.requests.post", return_value=pay_resp):
        with pytest.raises(PaymentRequiredError):
            provider.generate(GenerationParams(prompt="Velvet sherwani"))


def test_create_provider_switches_between_backends(tmp_path):
    for prov_name, expected_cls in [
        ("huggingface", HuggingFaceProvider),
        ("pollinations", PollinationsProvider),
        ("together", TogetherProvider),
        ("fal", FalProvider),
    ]:
        cfg = AppConfig(
            app_name="STYLEGEN AI",
            app_subtitle="Test",
            ai_provider=prov_name,
            hf_token="hf_t",
            hf_model_id="black-forest-labs/FLUX.1-schnell",
            hf_inference_provider="auto",
            local_model_id="stabilityai/stable-diffusion-xl-base-1.0",
            ai_request_timeout=30,
            output_directory=tmp_path / "gen",
            database_path=tmp_path / "db.sqlite",
            log_level="INFO",
            max_upload_size_mb=5,
            pollinations_api_key="sk_p",
            together_api_key="t_k",
            fal_key="f_k",
        )
        instance = create_provider(cfg)
        assert isinstance(instance, expected_cls)

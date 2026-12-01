"""Application configuration and environment management for STYLEGEN AI."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from dotenv import dotenv_values, load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


def _get_setting(key: str, default: str = "") -> str:
    """Read a setting from os.environ, falling back to non-empty .env or Streamlit secrets."""
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val

    env_file = BASE_DIR / ".env"
    if env_file.is_file():
        file_val = str(dotenv_values(env_file).get(key) or "").strip()
        if file_val:
            return file_val

    try:
        import streamlit as st

        secret_val = str(st.secrets.get(key, "")).strip()
        if secret_val:
            return secret_val
    except Exception:
        pass

    return default


def _parse_int(value: str | None, default: int, minimum: int = 1) -> int:
    """Safely parse an integer environment variable with a lower bound."""
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value.strip())
        return max(minimum, parsed)
    except ValueError:
        return default


def _resolve_path(raw_path: str, default_relative: str) -> Path:
    """Resolve a configured relative or absolute path anchored at BASE_DIR."""
    candidate = Path(raw_path.strip()) if raw_path and raw_path.strip() else Path(default_relative)
    if not candidate.is_absolute():
        candidate = (BASE_DIR / candidate).resolve()
    return candidate


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration loaded from environment variables."""

    app_name: str
    app_subtitle: str
    ai_provider: str
    hf_token: str
    hf_model_id: str
    hf_inference_provider: str
    local_model_id: str
    ai_request_timeout: int
    output_directory: Path
    database_path: Path
    log_level: str
    max_upload_size_mb: int
    supported_image_formats: tuple[str, ...] = ("png", "jpg", "jpeg", "webp")
    pollinations_api_key: str = ""
    pollinations_model_id: str = "flux"
    together_api_key: str = ""
    together_model_id: str = "black-forest-labs/FLUX.1-schnell-Free"
    fal_key: str = ""
    fal_model_id: str = "fal-ai/flux/schnell"

    @property
    def has_hf_token(self) -> bool:
        """Return True when a non-empty Hugging Face token is configured."""
        return bool(self.hf_token and self.hf_token.strip())

    @property
    def has_together_api_key(self) -> bool:
        """Return True when a non-empty Together AI API key is configured."""
        return bool(self.together_api_key and self.together_api_key.strip())

    @property
    def has_fal_key(self) -> bool:
        """Return True when a non-empty Fal.ai API key is configured."""
        return bool(self.fal_key and self.fal_key.strip())

    @property
    def has_pollinations_api_key(self) -> bool:
        """Return True when a non-empty Pollinations API key is configured."""
        return bool(self.pollinations_api_key and self.pollinations_api_key.strip())

    @property
    def active_provider_has_credentials(self) -> bool:
        """Return True if the currently selected provider has required credentials."""
        provider = self.ai_provider.strip().lower()
        if provider == "huggingface":
            return self.has_hf_token
        if provider == "together":
            return self.has_together_api_key
        if provider == "fal":
            return self.has_fal_key
        if provider in ("pollinations", "local_diffusers"):
            return True
        return False

    @property
    def active_model_id(self) -> str:
        """Return the active model identifier for the configured provider."""
        provider = self.ai_provider.strip().lower()
        if provider == "local_diffusers":
            return self.local_model_id
        if provider == "pollinations":
            return self.pollinations_model_id
        if provider == "together":
            return self.together_model_id
        if provider == "fal":
            return self.fal_model_id
        return self.hf_model_id

    def public_summary(self) -> Dict[str, object]:
        """Return non-sensitive configuration details safe for UI display."""
        return {
            "app_name": self.app_name,
            "ai_provider": self.ai_provider,
            "active_model_id": self.active_model_id,
            "hf_inference_provider": self.hf_inference_provider,
            "has_hf_token": self.has_hf_token,
            "has_pollinations_api_key": self.has_pollinations_api_key,
            "has_together_api_key": self.has_together_api_key,
            "has_fal_key": self.has_fal_key,
            "request_timeout_sec": self.ai_request_timeout,
            "output_directory": str(self.output_directory),
            "database_path": str(self.database_path),
            "max_upload_size_mb": self.max_upload_size_mb,
        }


def load_config() -> AppConfig:
    """Load configuration from environment variables, .env, or Streamlit secrets."""
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

    ai_provider = _get_setting("AI_PROVIDER", "huggingface").lower() or "huggingface"
    hf_token = _get_setting("HF_TOKEN", "")
    hf_model_id = _get_setting("HF_MODEL_ID", "black-forest-labs/FLUX.1-schnell")
    hf_inference_provider = _get_setting("HF_INFERENCE_PROVIDER", "auto") or "auto"
    local_model_id = _get_setting("LOCAL_MODEL_ID", "stabilityai/stable-diffusion-xl-base-1.0")
    pollinations_api_key = _get_setting("POLLINATIONS_API_KEY", "")
    pollinations_model_id = _get_setting("POLLINATIONS_MODEL_ID", "flux")
    together_api_key = _get_setting("TOGETHER_API_KEY", "")
    together_model_id = _get_setting("TOGETHER_MODEL_ID", "black-forest-labs/FLUX.1-schnell-Free")
    fal_key = _get_setting("FAL_KEY", "")
    fal_model_id = _get_setting("FAL_MODEL_ID", "fal-ai/flux/schnell")

    timeout = _parse_int(_get_setting("AI_REQUEST_TIMEOUT"), default=120, minimum=10)
    output_dir = _resolve_path(_get_setting("OUTPUT_DIRECTORY", "generated_designs"), "generated_designs")
    db_path = _resolve_path(_get_setting("DATABASE_PATH", "data/stylegen.db"), "data/stylegen.db")
    log_level = _get_setting("LOG_LEVEL", "INFO").upper() or "INFO"
    max_upload_mb = _parse_int(_get_setting("MAX_UPLOAD_SIZE_MB"), default=5, minimum=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    return AppConfig(
        app_name="STYLEGEN AI",
        app_subtitle="Intelligent Fashion Design Generator",
        ai_provider=ai_provider,
        hf_token=hf_token,
        hf_model_id=hf_model_id,
        hf_inference_provider=hf_inference_provider,
        local_model_id=local_model_id,
        ai_request_timeout=timeout,
        output_directory=output_dir,
        database_path=db_path,
        log_level=log_level,
        max_upload_size_mb=max_upload_mb,
        pollinations_api_key=pollinations_api_key,
        pollinations_model_id=pollinations_model_id,
        together_api_key=together_api_key,
        together_model_id=together_model_id,
        fal_key=fal_key,
        fal_model_id=fal_model_id,
    )


def configure_logging(level_name: str = "INFO") -> None:
    """Configure root logging with a clean, consistent format without secrets."""
    numeric_level = getattr(logging, level_name.upper(), logging.INFO)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=numeric_level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    else:
        root_logger.setLevel(numeric_level)


def save_env_setting(key: str, value: str, env_path: Path | None = None) -> Path:
    """Persist an environment setting safely into the local git-ignored .env file."""
    clean_key = key.strip()
    clean_val = value.replace("\r", "").replace("\n", "").strip()
    if not clean_key:
        raise ValueError("Setting key cannot be empty.")

    target = env_path or (BASE_DIR / ".env")
    if not target.exists():
        example = BASE_DIR / ".env.example"
        if example.is_file():
            target.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            target.write_text(f"AI_PROVIDER=huggingface\n{clean_key}=\n", encoding="utf-8")

    lines = target.read_text(encoding="utf-8").splitlines()
    updated = False
    new_lines: list[str] = []
    for line in lines:
        if line.strip().startswith(f"{clean_key}="):
            new_lines.append(f"{clean_key}={clean_val}")
            updated = True
        else:
            new_lines.append(line)

    if not updated:
        new_lines.append(f"{clean_key}={clean_val}")

    target.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return target


def save_hf_token_to_env(token: str, env_path: Path | None = None) -> Path:
    """Persist a Hugging Face token safely into the local git-ignored .env file."""
    cleaned = token.replace("\r", "").replace("\n", "").strip()
    if not cleaned:
        raise ValueError("Hugging Face token cannot be empty.")
    return save_env_setting("HF_TOKEN", cleaned, env_path=env_path)

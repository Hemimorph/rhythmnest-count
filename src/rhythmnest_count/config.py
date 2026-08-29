from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Self, cast

import json5
from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

ENV_FILE_NAME = ".env.json5"

DEFAULTS: dict[str, object] = {
    "RHYTHMNEST_HOST": "0.0.0.0",
    "RHYTHMNEST_PORT": 8000,
    "RHYTHMNEST_LOG_LEVEL": "INFO",
    "RHYTHMNEST_FETCH_TIMEOUT_SECONDS": 30.0,
    "RHYTHMNEST_MODEL_TIMEOUT_SECONDS": 180.0,
    "RHYTHMNEST_HEARTBEAT_INTERVAL_SECONDS": 5.0,
    "RHYTHMNEST_RETRIES": 2,
    "RHYTHMNEST_MAX_PARALLEL_ROOMS": 4,
    "DEEPSEEK_BASE_URL": "https://api.deepseek.com",
    "DEEPSEEK_MODEL": "deepseek-v4-flash-vision-exp",
    "DEEPSEEK_THINKING": "enabled",
    "DEEPSEEK_REASONING_EFFORT": "low",
    "DEEPSEEK_MAX_TOKENS": 16_384,
}
REQUIRED_KEYS = frozenset({"DEEPSEEK_API_KEY", "RHYTHMNEST_ROOMS_JSON"})
ALLOWED_KEYS = frozenset(DEFAULTS) | REQUIRED_KEYS


class ConfigurationError(ValueError):
    """Configuration could not be loaded safely."""


class RoomConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    name: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    cameras: tuple[AnyHttpUrl, ...] = Field(min_length=1, max_length=600)

    @model_validator(mode="after")
    def camera_urls_are_unique(self) -> Self:
        urls = [str(camera) for camera in self.cameras]
        if len(urls) != len(set(urls)):
            raise ValueError("camera URLs must be unique within a room")
        return self


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    api_key: SecretStr = Field(alias="DEEPSEEK_API_KEY", min_length=1)
    rooms: tuple[RoomConfig, ...] = Field(
        alias="RHYTHMNEST_ROOMS_JSON", min_length=1
    )
    host: str = Field(alias="RHYTHMNEST_HOST", min_length=1)
    port: int = Field(alias="RHYTHMNEST_PORT", ge=1, le=65535)
    log_level: Literal["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"] = Field(
        alias="RHYTHMNEST_LOG_LEVEL"
    )
    fetch_timeout_seconds: float = Field(
        alias="RHYTHMNEST_FETCH_TIMEOUT_SECONDS", gt=0
    )
    model_timeout_seconds: float = Field(
        alias="RHYTHMNEST_MODEL_TIMEOUT_SECONDS", gt=0
    )
    heartbeat_interval_seconds: float = Field(
        alias="RHYTHMNEST_HEARTBEAT_INTERVAL_SECONDS", gt=0
    )
    retries: int = Field(alias="RHYTHMNEST_RETRIES", ge=0, le=10)
    max_parallel_rooms: int = Field(
        alias="RHYTHMNEST_MAX_PARALLEL_ROOMS", ge=1, le=100
    )
    deepseek_base_url: AnyHttpUrl = Field(alias="DEEPSEEK_BASE_URL")
    deepseek_model: str = Field(alias="DEEPSEEK_MODEL", min_length=1)
    deepseek_thinking: Literal["enabled", "disabled"] = Field(
        alias="DEEPSEEK_THINKING"
    )
    deepseek_reasoning_effort: Literal["low", "high", "max"] = Field(
        alias="DEEPSEEK_REASONING_EFFORT"
    )
    deepseek_max_tokens: int = Field(alias="DEEPSEEK_MAX_TOKENS", ge=1, le=384_000)

    @field_validator("host", "deepseek_model", mode="before")
    @classmethod
    def strip_nonempty_strings(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: object) -> object:
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("deepseek_thinking", "deepseek_reasoning_effort", mode="before")
    @classmethod
    def normalize_lowercase_choices(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

    @model_validator(mode="after")
    def room_names_are_unique(self) -> Self:
        names = [room.name for room in self.rooms]
        if len(names) != len(set(names)):
            raise ValueError("room names must be unique")
        return self


def _load_env_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    if not path.is_file():
        raise ConfigurationError(f"{ENV_FILE_NAME} is not a regular file")

    try:
        with path.open("r", encoding="utf-8") as file_handle:
            raw_value: object = json5.load(file_handle)
    except ValueError:
        raise ConfigurationError(f"{ENV_FILE_NAME} contains invalid JSON5") from None
    except OSError as exc:
        message = exc.strerror or "I/O error"
        raise ConfigurationError(f"cannot read {ENV_FILE_NAME}: {message}") from None

    if not isinstance(raw_value, dict):
        raise ConfigurationError(f"{ENV_FILE_NAME} must contain a JSON5 object")

    value = cast(dict[str, Any], raw_value)

    unknown_keys = sorted(set(value) - ALLOWED_KEYS)
    if unknown_keys:
        raise ConfigurationError(
            f"{ENV_FILE_NAME} contains unknown keys: {', '.join(unknown_keys)}"
        )
    return value


def _decode_rooms(value: object) -> object:
    if not isinstance(value, str):
        return value
    try:
        decoded: object = json5.loads(value)
    except ValueError:
        raise ConfigurationError("RHYTHMNEST_ROOMS_JSON contains invalid JSON5") from None
    return decoded


def load_config(
    *,
    environ: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> RuntimeConfig:
    """Load defaults, optional .env.json5, then process environment overrides."""

    environment = os.environ if environ is None else environ
    working_directory = Path.cwd() if cwd is None else cwd

    merged: dict[str, object] = dict(DEFAULTS)
    merged.update(_load_env_file(working_directory / ENV_FILE_NAME))
    for key in ALLOWED_KEYS:
        if key in environment:
            merged[key] = environment[key]

    missing = sorted(key for key in REQUIRED_KEYS if key not in merged)
    if missing:
        raise ConfigurationError(f"missing required configuration: {', '.join(missing)}")

    merged["RHYTHMNEST_ROOMS_JSON"] = _decode_rooms(merged["RHYTHMNEST_ROOMS_JSON"])
    return RuntimeConfig.model_validate(merged)


def format_validation_error(exc: ValidationError) -> str:
    """Format validation errors without echoing secrets or other input values."""

    messages: list[str] = []
    for error in exc.errors(include_input=False, include_url=False):
        location = ".".join(str(part) for part in error["loc"])
        messages.append(f"{location}: {error['msg']}")
    return "; ".join(messages)

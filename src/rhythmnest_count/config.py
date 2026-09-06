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
    "RHYTHMNEST_BODY_COUNT_TIMEOUT_SECONDS": 30.0,
    "RHYTHMNEST_OSS_SIGNED_URL_EXPIRES_SECONDS": 600,
    "RHYTHMNEST_ROOMS_JSON": (),
    "RHYTHMNEST_BODY_COUNT_TARGETS_JSON": (),
    "DEEPSEEK_BASE_URL": "https://api.deepseek.com",
    "DEEPSEEK_MODEL": "deepseek-v4-flash-vision-exp",
    "DEEPSEEK_THINKING": "enabled",
    "DEEPSEEK_REASONING_EFFORT": "low",
    "DEEPSEEK_MAX_TOKENS": 16_384,
    "ALIBABA_CLOUD_FACEBODY_ENDPOINT": "https://facebody.cn-shanghai.aliyuncs.com",
    "ALIBABA_CLOUD_OSS_ENDPOINT": "https://oss-cn-shanghai.aliyuncs.com",
    "ALIBABA_CLOUD_OSS_REGION": "cn-shanghai",
}
OPTIONAL_KEYS = frozenset(
    {
        "DEEPSEEK_API_KEY",
        "ALIBABA_CLOUD_ACCESS_KEY_ID",
        "ALIBABA_CLOUD_ACCESS_KEY_SECRET",
        "ALIBABA_CLOUD_OSS_BUCKET",
    }
)
ALLOWED_KEYS = frozenset(DEFAULTS) | OPTIONAL_KEYS


class ConfigurationError(ValueError):
    """Configuration could not be loaded safely."""


class RoomConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    name: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    cameras: tuple[AnyHttpUrl, ...] = Field(min_length=1, max_length=600)


class BodyCountTargetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    name: str = Field(min_length=1)
    url: AnyHttpUrl


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    api_key: SecretStr | None = Field(
        default=None, alias="DEEPSEEK_API_KEY", min_length=1
    )
    rooms: tuple[RoomConfig, ...] = Field(
        default=(), alias="RHYTHMNEST_ROOMS_JSON"
    )
    body_count_targets: tuple[BodyCountTargetConfig, ...] = Field(
        default=(), alias="RHYTHMNEST_BODY_COUNT_TARGETS_JSON", max_length=600
    )
    aliyun_access_key_id: SecretStr | None = Field(
        default=None, alias="ALIBABA_CLOUD_ACCESS_KEY_ID", min_length=1
    )
    aliyun_access_key_secret: SecretStr | None = Field(
        default=None, alias="ALIBABA_CLOUD_ACCESS_KEY_SECRET", min_length=1
    )
    aliyun_oss_bucket: str | None = Field(
        default=None,
        alias="ALIBABA_CLOUD_OSS_BUCKET",
        min_length=3,
        max_length=63,
        pattern=r"^[a-z0-9][a-z0-9-]*[a-z0-9]$",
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
    body_count_timeout_seconds: float = Field(
        default=30.0, alias="RHYTHMNEST_BODY_COUNT_TIMEOUT_SECONDS", gt=0
    )
    oss_signed_url_expires_seconds: int = Field(
        default=600,
        alias="RHYTHMNEST_OSS_SIGNED_URL_EXPIRES_SECONDS",
        ge=60,
        le=3600,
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
    aliyun_facebody_endpoint: AnyHttpUrl = Field(
        default=AnyHttpUrl("https://facebody.cn-shanghai.aliyuncs.com"),
        alias="ALIBABA_CLOUD_FACEBODY_ENDPOINT",
    )
    aliyun_oss_endpoint: AnyHttpUrl = Field(
        default=AnyHttpUrl("https://oss-cn-shanghai.aliyuncs.com"),
        alias="ALIBABA_CLOUD_OSS_ENDPOINT",
    )
    aliyun_oss_region: str = Field(
        default="cn-shanghai", alias="ALIBABA_CLOUD_OSS_REGION", min_length=1
    )

    @field_validator(
        "host", "deepseek_model", "aliyun_oss_bucket", "aliyun_oss_region", mode="before"
    )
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

    @property
    def deepseek_enabled(self) -> bool:
        return self.api_key is not None

    @property
    def body_count_enabled(self) -> bool:
        return (
            self.aliyun_access_key_id is not None
            and self.aliyun_access_key_secret is not None
        )

    @model_validator(mode="after")
    def validate_services_and_names(self) -> Self:
        names = [room.name for room in self.rooms]
        if len(names) != len(set(names)):
            raise ValueError("room names must be unique")

        target_names = [target.name for target in self.body_count_targets]
        if len(target_names) != len(set(target_names)):
            raise ValueError("body count target names must be unique")

        has_access_key_id = self.aliyun_access_key_id is not None
        has_access_key_secret = self.aliyun_access_key_secret is not None
        if has_access_key_id != has_access_key_secret:
            raise ValueError(
                "ALIBABA_CLOUD_ACCESS_KEY_ID and "
                "ALIBABA_CLOUD_ACCESS_KEY_SECRET must be configured together"
            )
        if self.deepseek_enabled and not self.rooms:
            raise ValueError(
                "RHYTHMNEST_ROOMS_JSON is required when DEEPSEEK_API_KEY is configured"
            )
        if self.body_count_enabled and not self.body_count_targets:
            raise ValueError(
                "RHYTHMNEST_BODY_COUNT_TARGETS_JSON is required when Alibaba Cloud "
                "credentials are configured"
            )
        if self.body_count_enabled and self.aliyun_oss_bucket is None:
            raise ValueError(
                "ALIBABA_CLOUD_OSS_BUCKET is required when Alibaba Cloud "
                "credentials are configured"
            )
        if not self.deepseek_enabled and not self.body_count_enabled:
            raise ValueError(
                "configure DEEPSEEK_API_KEY or Alibaba Cloud AccessKey credentials"
            )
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


def _decode_json5(value: object, key: str) -> object:
    if not isinstance(value, str):
        return value
    try:
        decoded: object = json5.loads(value)
    except ValueError:
        raise ConfigurationError(f"{key} contains invalid JSON5") from None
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

    for key in ("RHYTHMNEST_ROOMS_JSON", "RHYTHMNEST_BODY_COUNT_TARGETS_JSON"):
        merged[key] = _decode_json5(merged[key], key)
    return RuntimeConfig.model_validate(merged)


def format_validation_error(exc: ValidationError) -> str:
    """Format validation errors without echoing secrets or other input values."""

    messages: list[str] = []
    for error in exc.errors(include_input=False, include_url=False):
        location = ".".join(str(part) for part in error["loc"])
        messages.append(f"{location}: {error['msg']}")
    return "; ".join(messages)

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from rhythmnest_count.config import ConfigurationError, load_config


def room_data(name: str = "一号房") -> list[dict[str, object]]:
    return [
        {
            "name": name,
            "prompt": "统计人数",
            "cameras": ["http://camera.local/snapshot.jpg"],
        }
    ]


def required_environment() -> dict[str, str]:
    return {
        "DEEPSEEK_API_KEY": "test-key",
        "RHYTHMNEST_ROOMS_JSON": json.dumps(room_data(), ensure_ascii=False),
    }


def test_defaults_are_applied(tmp_path) -> None:
    config = load_config(environ=required_environment(), cwd=tmp_path)

    assert config.host == "0.0.0.0"
    assert config.port == 8000
    assert config.fetch_timeout_seconds == 30
    assert config.heartbeat_interval_seconds == 5
    assert config.deepseek_model == "deepseek-v4-flash-vision-exp"
    assert config.deepseek_max_tokens == 16_384
    assert config.rooms[0].name == "一号房"
    assert config.api_key.get_secret_value() == "test-key"


def test_env_file_accepts_native_room_array(tmp_path) -> None:
    (tmp_path / ".env.json5").write_text(
        """
        {
          // JSON5 comments and trailing commas are accepted.
          DEEPSEEK_API_KEY: 'file-key',
          RHYTHMNEST_PORT: 9000,
          RHYTHMNEST_ROOMS_JSON: [{
            name: '一号房',
            prompt: '统计人数',
            cameras: ['http://camera.local/snapshot.jpg'],
          }],
        }
        """,
        encoding="utf-8",
    )

    config = load_config(environ={}, cwd=tmp_path)

    assert config.port == 9000
    assert str(config.rooms[0].cameras[0]) == "http://camera.local/snapshot.jpg"


def test_process_environment_overrides_env_file(tmp_path) -> None:
    (tmp_path / ".env.json5").write_text(
        json.dumps(
            {
                "DEEPSEEK_API_KEY": "file-key",
                "RHYTHMNEST_PORT": 9000,
                "RHYTHMNEST_ROOMS_JSON": room_data("文件房间"),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    environment = required_environment() | {"RHYTHMNEST_PORT": "8123"}

    config = load_config(environ=environment, cwd=tmp_path)

    assert config.port == 8123
    assert config.rooms[0].name == "一号房"
    assert config.api_key.get_secret_value() == "test-key"


def test_unknown_env_file_key_is_rejected(tmp_path) -> None:
    (tmp_path / ".env.json5").write_text("{TYPO: true}", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="unknown keys: TYPO"):
        load_config(environ=required_environment(), cwd=tmp_path)


def test_invalid_env_file_json5_is_rejected(tmp_path) -> None:
    (tmp_path / ".env.json5").write_text("{", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="invalid JSON5"):
        load_config(environ=required_environment(), cwd=tmp_path)


def test_missing_required_configuration_is_rejected(tmp_path) -> None:
    with pytest.raises(ConfigurationError, match="DEEPSEEK_API_KEY"):
        load_config(environ={}, cwd=tmp_path)


def test_duplicate_room_names_are_rejected(tmp_path) -> None:
    rooms = room_data() + room_data()
    environment = required_environment() | {
        "RHYTHMNEST_ROOMS_JSON": json.dumps(rooms, ensure_ascii=False)
    }

    with pytest.raises(ValidationError, match="room names must be unique"):
        load_config(environ=environment, cwd=tmp_path)


def test_duplicate_camera_urls_are_rejected(tmp_path) -> None:
    rooms = room_data()
    rooms[0]["cameras"] = [
        "http://camera.local/snapshot.jpg",
        "http://camera.local/snapshot.jpg",
    ]
    environment = required_environment() | {
        "RHYTHMNEST_ROOMS_JSON": json.dumps(rooms, ensure_ascii=False)
    }

    with pytest.raises(ValidationError, match="camera URLs must be unique"):
        load_config(environ=environment, cwd=tmp_path)


def test_rooms_environment_accepts_json5(tmp_path) -> None:
    environment = {
        "DEEPSEEK_API_KEY": "test-key",
        "RHYTHMNEST_ROOMS_JSON": """
          [{name: 'JSON5房间', prompt: '统计人数',
            cameras: ['http://camera.local/snapshot.jpg'],}]
        """,
    }

    config = load_config(environ=environment, cwd=tmp_path)

    assert config.rooms[0].name == "JSON5房间"


def test_nonpositive_heartbeat_interval_is_rejected(tmp_path) -> None:
    environment = required_environment() | {
        "RHYTHMNEST_HEARTBEAT_INTERVAL_SECONDS": "0"
    }

    with pytest.raises(ValidationError, match="RHYTHMNEST_HEARTBEAT_INTERVAL_SECONDS"):
        load_config(environ=environment, cwd=tmp_path)

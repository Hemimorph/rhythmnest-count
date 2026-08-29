from __future__ import annotations

import logging

import uvicorn
from pydantic import ValidationError

from .app import create_app
from .config import ConfigurationError, format_validation_error, load_config


def main() -> None:
    try:
        config = load_config()
    except ConfigurationError as exc:
        raise SystemExit(f"配置错误: {exc}") from None
    except ValidationError as exc:
        raise SystemExit(f"配置错误: {format_validation_error(exc)}") from None

    logging.basicConfig(
        level=config.log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    uvicorn.run(
        create_app(config),
        host=config.host,
        port=config.port,
        log_level=config.log_level.lower(),
    )


if __name__ == "__main__":
    main()

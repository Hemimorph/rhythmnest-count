from __future__ import annotations

import asyncio
import base64
import io
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx
from PIL import Image, UnidentifiedImageError
from pydantic import AnyHttpUrl

from .config import RoomConfig, RuntimeConfig

LOGGER = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_REQUEST_IMAGE_BYTES = 64 * 1024 * 1024
MAX_IMAGE_DIMENSION = 8192
MAX_MANY_IMAGE_DIMENSION = 4096
MANY_IMAGES_THRESHOLD = 15


def _log_room_stage_timing(
    room_name: str,
    stage: str,
    stage_started: float,
    task_started: float,
) -> float:
    finished = time.perf_counter()
    LOGGER.info(
        "room stage finished room=%s stage=%s latency_ms=%.1f total_latency_ms=%.1f",
        room_name,
        stage,
        (finished - stage_started) * 1000,
        (finished - task_started) * 1000,
    )
    return finished


class CameraFetchError(Exception):
    def __init__(self, public_message: str, *, retryable: bool = False) -> None:
        super().__init__(public_message)
        self.public_message = public_message
        self.retryable = retryable


class ModelCallError(Exception):
    def __init__(self, public_message: str, *, retryable: bool = False) -> None:
        super().__init__(public_message)
        self.public_message = public_message
        self.retryable = retryable


@dataclass(frozen=True, slots=True)
class CapturedImage:
    camera_index: int
    media_type: str
    data: bytes
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class RoomResult:
    room_name: str
    conclusion: str | None = None
    warnings: tuple[str, ...] = ()
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.conclusion is not None and self.error is None


def validate_image(camera_index: int, data: bytes) -> CapturedImage:
    if not data:
        raise CameraFetchError("返回了空图片")
    if len(data) > MAX_IMAGE_BYTES:
        raise CameraFetchError("图片超过32MiB限制")

    try:
        with Image.open(io.BytesIO(data)) as image:
            image_format = image.format
            width, height = image.size
            image.verify()
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise CameraFetchError("不是有效的受支持图片") from None

    media_types = {
        "JPEG": "image/jpeg",
        "PNG": "image/png",
        "GIF": "image/gif",
        "WEBP": "image/webp",
    }
    if image_format not in media_types:
        raise CameraFetchError("图片格式不受支持")
    if width <= 0 or height <= 0 or width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
        raise CameraFetchError("图片尺寸超过模型限制")

    return CapturedImage(
        camera_index=camera_index,
        media_type=media_types[image_format],
        data=data,
        width=width,
        height=height,
    )


async def _retry_delay(attempt: int) -> None:
    await asyncio.sleep(min(0.25 * (2**attempt), 2.0))


async def fetch_camera_image(
    client: httpx.AsyncClient,
    camera_url: AnyHttpUrl,
    camera_index: int,
    *,
    timeout_seconds: float,
    retries: int,
) -> CapturedImage:
    last_error = CameraFetchError("图片获取失败")
    for attempt in range(retries + 1):
        try:
            async with client.stream(
                "GET", str(camera_url), timeout=timeout_seconds
            ) as response:
                if response.status_code >= 400:
                    retryable = (
                        response.status_code in {408, 425, 429}
                        or response.status_code >= 500
                    )
                    raise CameraFetchError("图片服务器返回异常状态", retryable=retryable)

                content_length = response.headers.get("content-length")
                if content_length is not None:
                    try:
                        if int(content_length) > MAX_IMAGE_BYTES:
                            raise CameraFetchError("图片超过32MiB限制")
                    except ValueError:
                        pass

                chunks: list[bytes] = []
                received = 0
                async for chunk in response.aiter_bytes():
                    received += len(chunk)
                    if received > MAX_IMAGE_BYTES:
                        raise CameraFetchError("图片超过32MiB限制")
                    chunks.append(chunk)
                return validate_image(camera_index, b"".join(chunks))
        except httpx.TimeoutException:
            last_error = CameraFetchError("图片获取超时", retryable=True)
        except httpx.TransportError:
            last_error = CameraFetchError("图片网络连接失败", retryable=True)
        except CameraFetchError as exc:
            last_error = exc

        if not last_error.retryable or attempt == retries:
            raise last_error
        await _retry_delay(attempt)

    raise last_error


def _apply_request_image_limits(
    images: list[CapturedImage], warnings: list[str]
) -> list[CapturedImage]:
    usable = images
    if len(usable) >= MANY_IMAGES_THRESHOLD:
        normal_size = [
            image
            for image in usable
            if image.width <= MAX_MANY_IMAGE_DIMENSION
            and image.height <= MAX_MANY_IMAGE_DIMENSION
        ]
        if len(normal_size) >= MANY_IMAGES_THRESHOLD:
            omitted = [image for image in usable if image not in normal_size]
            usable = normal_size
        else:
            usable = usable[: MANY_IMAGES_THRESHOLD - 1]
            omitted = images[MANY_IMAGES_THRESHOLD - 1 :]
        warnings.extend(
            f"机位{image.camera_index}因多图尺寸限制未参与分析" for image in omitted
        )

    within_total_limit: list[CapturedImage] = []
    total_bytes = 0
    for image in usable:
        if total_bytes + len(image.data) > MAX_REQUEST_IMAGE_BYTES:
            warnings.append(f"机位{image.camera_index}因图片总大小限制未参与分析")
            continue
        within_total_limit.append(image)
        total_bytes += len(image.data)
    return within_total_limit


def _model_error_for_status(status_code: int) -> ModelCallError:
    if status_code == 401:
        return ModelCallError("模型认证失败")
    if status_code == 402:
        return ModelCallError("模型账户余额不足")
    if status_code == 429:
        return ModelCallError("模型服务限流", retryable=True)
    if status_code in {500, 503}:
        return ModelCallError("模型服务暂时不可用", retryable=True)
    if status_code in {400, 422}:
        return ModelCallError("模型请求参数无效")
    return ModelCallError("模型服务返回异常状态")


def _parse_model_response(response: httpx.Response) -> str:
    try:
        payload = response.json()
        choice = payload["choices"][0]
        finish_reason = choice["finish_reason"]
        content = choice["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise ModelCallError("模型响应格式无效") from None

    if finish_reason != "stop":
        if finish_reason == "length":
            raise ModelCallError("模型结论被截断")
        if finish_reason == "content_filter":
            raise ModelCallError("模型结论被内容过滤")
        raise ModelCallError("模型未正常完成结论")
    if not isinstance(content, str) or not content.strip():
        raise ModelCallError("模型返回了空结论")

    conclusion = "".join(content.splitlines()).strip()
    if not conclusion:
        raise ModelCallError("模型返回了空结论")
    return conclusion


def _build_model_payload(
    config: RuntimeConfig, room: RoomConfig, images: list[CapturedImage]
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "text", "text": room.prompt}]
    for image in images:
        encoded = base64.b64encode(image.data).decode("ascii")
        content.extend(
            [
                {"type": "text", "text": f"机位序号: {image.camera_index}"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{image.media_type};base64,{encoded}",
                        "detail": "original",
                    },
                },
            ]
        )

    payload: dict[str, Any] = {
        "model": config.deepseek_model,
        "messages": [{"role": "user", "content": content}],
        "thinking": {"type": config.deepseek_thinking},
        "max_tokens": config.deepseek_max_tokens,
        "stream": False,
    }
    if config.deepseek_thinking == "enabled":
        payload["reasoning_effort"] = config.deepseek_reasoning_effort
    return payload


async def call_deepseek(
    client: httpx.AsyncClient,
    config: RuntimeConfig,
    room: RoomConfig,
    images: list[CapturedImage],
) -> str:
    payload = _build_model_payload(config, room, images)
    endpoint = f"{str(config.deepseek_base_url).rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {config.api_key.get_secret_value()}",
        "Content-Type": "application/json",
    }

    last_error = ModelCallError("模型调用失败")
    for attempt in range(config.retries + 1):
        try:
            response = await client.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=config.model_timeout_seconds,
            )
            if response.status_code >= 400:
                raise _model_error_for_status(response.status_code)
            return _parse_model_response(response)
        except httpx.TimeoutException:
            last_error = ModelCallError("模型调用超时", retryable=True)
        except httpx.TransportError:
            last_error = ModelCallError("模型网络连接失败", retryable=True)
        except ModelCallError as exc:
            last_error = exc

        if not last_error.retryable or attempt == config.retries:
            raise last_error
        await _retry_delay(attempt)

    raise last_error


class RoomAnalyzer:
    def __init__(
        self,
        config: RuntimeConfig,
        image_client: httpx.AsyncClient,
        model_client: httpx.AsyncClient,
    ) -> None:
        self._config = config
        self._image_client = image_client
        self._model_client = model_client

    async def analyze_room(
        self,
        room: RoomConfig,
        *,
        model_semaphore: asyncio.Semaphore | None = None,
    ) -> RoomResult:
        task_started = time.perf_counter()
        status = "exception"
        try:
            result = await self._analyze_room(
                room,
                task_started=task_started,
                model_semaphore=model_semaphore,
            )
            status = "success" if result.succeeded else "error"
            return result
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        finally:
            LOGGER.info(
                "room task finished room=%s status=%s total_latency_ms=%.1f",
                room.name,
                status,
                (time.perf_counter() - task_started) * 1000,
            )

    async def _analyze_room(
        self,
        room: RoomConfig,
        *,
        task_started: float,
        model_semaphore: asyncio.Semaphore | None,
    ) -> RoomResult:
        capture_started = time.perf_counter()
        capture_results = await asyncio.gather(
            *(
                fetch_camera_image(
                    self._image_client,
                    camera_url,
                    camera_index,
                    timeout_seconds=self._config.fetch_timeout_seconds,
                    retries=self._config.retries,
                )
                for camera_index, camera_url in enumerate(room.cameras, start=1)
            ),
            return_exceptions=True,
        )
        _log_room_stage_timing(
            room.name, "image_fetch", capture_started, task_started
        )

        images: list[CapturedImage] = []
        warnings: list[str] = []
        for camera_index, result in enumerate(capture_results, start=1):
            if isinstance(result, CapturedImage):
                images.append(result)
            elif isinstance(result, CameraFetchError):
                warnings.append(f"机位{camera_index}抓取失败：{result.public_message}")
                LOGGER.warning(
                    "camera capture failed room=%s camera_index=%d",
                    room.name,
                    camera_index,
                )
            elif isinstance(result, Exception):
                warnings.append(f"机位{camera_index}抓取失败：内部处理错误")
                LOGGER.error(
                    "unexpected camera capture failure room=%s camera_index=%d",
                    room.name,
                    camera_index,
                )
            else:
                raise result

        if not images:
            return RoomResult(
                room_name=room.name,
                error="所有机位均不可用",
            )

        images = _apply_request_image_limits(images, warnings)
        if not images:
            return RoomResult(
                room_name=room.name,
                error="所有机位均超过模型图片限制",
            )

        model_queue_started = time.perf_counter()

        async def invoke_model() -> str:
            model_started = _log_room_stage_timing(
                room.name, "model_queue", model_queue_started, task_started
            )
            try:
                return await call_deepseek(
                    self._model_client, self._config, room, images
                )
            finally:
                _log_room_stage_timing(
                    room.name, "model_call", model_started, task_started
                )

        try:
            if model_semaphore is None:
                conclusion = await invoke_model()
            else:
                async with model_semaphore:
                    conclusion = await invoke_model()
        except ModelCallError as exc:
            LOGGER.warning("model call failed room=%s", room.name)
            return RoomResult(
                room_name=room.name,
                warnings=tuple(warnings),
                error=exc.public_message,
            )

        return RoomResult(
            room_name=room.name,
            conclusion=conclusion,
            warnings=tuple(warnings),
        )

    async def analyze_all(self) -> list[RoomResult]:
        semaphore = asyncio.Semaphore(self._config.max_parallel_rooms)

        async def guarded(room: RoomConfig) -> RoomResult:
            try:
                return await self.analyze_room(room, model_semaphore=semaphore)
            except asyncio.CancelledError:
                raise
            except Exception:
                LOGGER.error("unexpected room analysis failure room=%s", room.name)
                return RoomResult(room_name=room.name, error="内部处理错误")

        return await asyncio.gather(*(guarded(room) for room in self._config.rooms))


def format_results(results: list[RoomResult]) -> str:
    lines: list[str] = []
    for result in results:
        if result.succeeded:
            line = f"{result.room_name}：{result.conclusion}"
        else:
            line = f"{result.room_name}：错误：{result.error or '未知错误'}"
        if result.warnings:
            line += f"（{'；'.join(result.warnings)}）"
        lines.append(line)
    return "\n\n".join(lines)

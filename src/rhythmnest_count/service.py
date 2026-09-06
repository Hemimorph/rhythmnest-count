from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import io
import logging
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Protocol
from urllib.parse import quote, urlencode, urlsplit
from uuid import uuid4

import httpx
import oss2  # type: ignore[import-untyped]
from PIL import Image, UnidentifiedImageError
from pydantic import AnyHttpUrl

from .config import RoomConfig, RuntimeConfig

LOGGER = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_REQUEST_IMAGE_BYTES = 64 * 1024 * 1024
MAX_IMAGE_DIMENSION = 8192
MAX_MANY_IMAGE_DIMENSION = 4096
MANY_IMAGES_THRESHOLD = 15
MAX_BODY_COUNT_IMAGE_BYTES = 3 * 1024 * 1024
BODY_COUNT_MEDIA_TYPES = frozenset({"image/jpeg", "image/png", "image/bmp"})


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


class BodyCountCallError(Exception):
    def __init__(self, public_message: str, *, retryable: bool = False) -> None:
        super().__init__(public_message)
        self.public_message = public_message
        self.retryable = retryable


class OssObjectError(Exception):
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
class UploadedObject:
    signed_url: AnyHttpUrl
    version_id: str | None = None


class TemporaryObjectStore(Protocol):
    async def upload(
        self, object_key: str, image: CapturedImage
    ) -> UploadedObject: ...

    async def delete(self, object_key: str, version_id: str | None) -> None: ...


@dataclass(frozen=True, slots=True)
class RoomResult:
    room_name: str
    conclusion: str | None = None
    warnings: tuple[str, ...] = ()
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.conclusion is not None and self.error is None


@dataclass(frozen=True, slots=True)
class BodyCountResult:
    target_name: str
    person_number: int | None = None
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.person_number is not None and self.error is None


@dataclass(frozen=True, slots=True)
class AnalysisResults:
    body_counts: tuple[BodyCountResult, ...] = ()
    model_outputs: tuple[RoomResult, ...] = ()

    @property
    def succeeded(self) -> bool:
        return any(result.succeeded for result in self.body_counts) or any(
            result.succeeded for result in self.model_outputs
        )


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
        "BMP": "image/bmp",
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


def _oss_error_for_exception(exc: BaseException, operation: str) -> OssObjectError:
    LOGGER.warning(
        "OSS operation failed operation=%s status=%s code=%s request_id=%s",
        operation,
        getattr(exc, "status", None),
        getattr(exc, "code", None),
        getattr(exc, "request_id", None),
    )
    if isinstance(exc, oss2.exceptions.RequestError):
        return OssObjectError(f"OSS临时图片{operation}网络连接失败", retryable=True)

    status = getattr(exc, "status", None)
    if status in {401, 403}:
        return OssObjectError(f"OSS临时图片{operation}认证或授权失败")
    if status == 404:
        return OssObjectError("OSS Bucket不存在或地域配置错误")
    if status in {408, 425, 429} or isinstance(status, int) and status >= 500:
        return OssObjectError(f"OSS临时图片{operation}服务暂时不可用", retryable=True)
    if isinstance(exc, oss2.exceptions.ClientError) or (
        isinstance(status, int) and 400 <= status < 500
    ):
        return OssObjectError(f"OSS临时图片{operation}请求无效")
    return OssObjectError(f"OSS临时图片{operation}失败")


class AliyunOssTemporaryObjectStore:
    def __init__(self, config: RuntimeConfig) -> None:
        access_key_id = config.aliyun_access_key_id
        access_key_secret = config.aliyun_access_key_secret
        bucket_name = config.aliyun_oss_bucket
        if access_key_id is None or access_key_secret is None or bucket_name is None:
            raise OssObjectError("未完整配置阿里云 OSS")

        self._access_key_id = access_key_id.get_secret_value()
        self._access_key_secret = access_key_secret.get_secret_value()
        self._bucket_name = bucket_name
        self._endpoint = str(config.aliyun_oss_endpoint)
        self._region = config.aliyun_oss_region
        self._timeout_seconds = config.body_count_timeout_seconds
        self._expires_seconds = config.oss_signed_url_expires_seconds
        self._retries = config.retries

    def _bucket(self) -> Any:
        auth = oss2.AuthV4(self._access_key_id, self._access_key_secret)
        return oss2.Bucket(
            auth,
            self._endpoint,
            self._bucket_name,
            connect_timeout=self._timeout_seconds,
            region=self._region,
        )

    def _upload_sync(self, object_key: str, image: CapturedImage) -> UploadedObject:
        bucket = self._bucket()
        signed_url = bucket.sign_url(
            "GET", object_key, self._expires_seconds, slash_safe=True
        )
        result = bucket.put_object(
            object_key,
            image.data,
            headers={
                "Content-Type": image.media_type,
                "x-oss-object-acl": "private",
                "x-oss-forbid-overwrite": "true",
            },
        )
        return UploadedObject(
            signed_url=AnyHttpUrl(signed_url),
            version_id=getattr(result, "versionid", None),
        )

    async def upload(self, object_key: str, image: CapturedImage) -> UploadedObject:
        last_error = OssObjectError("OSS临时图片上传失败")
        for attempt in range(self._retries + 1):
            try:
                return await asyncio.to_thread(self._upload_sync, object_key, image)
            except OssObjectError as exc:
                last_error = exc
            except oss2.exceptions.OssError as exc:
                last_error = _oss_error_for_exception(exc, "上传")

            if not last_error.retryable or attempt == self._retries:
                raise last_error
            await _retry_delay(attempt)
        raise last_error

    def _delete_sync(self, object_key: str, version_id: str | None) -> None:
        params = {"versionId": version_id} if version_id is not None else None
        result = self._bucket().delete_object(object_key, params=params)
        if result.status not in {200, 204}:
            raise OssObjectError("OSS临时图片删除失败", retryable=True)

    async def delete(self, object_key: str, version_id: str | None) -> None:
        last_error = OssObjectError("OSS临时图片删除失败")
        for attempt in range(self._retries + 1):
            try:
                await asyncio.to_thread(self._delete_sync, object_key, version_id)
                return
            except OssObjectError as exc:
                last_error = exc
            except oss2.exceptions.OssError as exc:
                last_error = _oss_error_for_exception(exc, "删除")

            if not last_error.retryable or attempt == self._retries:
                raise last_error
            await _retry_delay(attempt)
        raise last_error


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
            raise ModelCallError("蓝色大鲸鱼思考已力竭……")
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
    api_key = config.api_key
    if api_key is None:
        raise ModelCallError("未配置DeepSeek API Key")

    payload = _build_model_payload(config, room, images)
    endpoint = f"{str(config.deepseek_base_url).rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key.get_secret_value()}",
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


def _body_count_error_for_status(status_code: int) -> BodyCountCallError:
    if status_code in {401, 403}:
        return BodyCountCallError("阿里云认证或授权失败")
    if status_code == 429:
        return BodyCountCallError("阿里云服务限流", retryable=True)
    if status_code in {408, 425} or status_code >= 500:
        return BodyCountCallError("阿里云服务暂时不可用", retryable=True)
    if status_code in {400, 422}:
        return BodyCountCallError("阿里云请求参数无效")
    return BodyCountCallError("阿里云服务返回异常状态")


def _parse_body_count_response(response: httpx.Response) -> int:
    try:
        person_number = response.json()["Data"]["PersonNumber"]
    except (ValueError, KeyError, TypeError):
        raise BodyCountCallError("阿里云响应格式无效") from None

    if (
        isinstance(person_number, bool)
        or not isinstance(person_number, int)
        or person_number < 0
    ):
        raise BodyCountCallError("阿里云响应格式无效")
    return person_number


def _build_aliyun_request(
    config: RuntimeConfig, image_url: AnyHttpUrl
) -> tuple[str, bytes, dict[str, str]]:
    access_key_id = config.aliyun_access_key_id
    access_key_secret = config.aliyun_access_key_secret
    if access_key_id is None or access_key_secret is None:
        raise BodyCountCallError("未配置阿里云 AccessKey")

    endpoint = f"{str(config.aliyun_facebody_endpoint).rstrip('/')}/"
    endpoint_parts = urlsplit(endpoint)
    host = endpoint_parts.netloc
    canonical_uri = endpoint_parts.path or "/"
    body = urlencode(
        {"ImageURL": str(image_url)}, quote_via=quote, safe="-_.~"
    ).encode("utf-8")
    payload_hash = hashlib.sha256(body).hexdigest()
    headers = {
        "content-type": "application/x-www-form-urlencoded",
        "host": host,
        "x-acs-action": "DetectBodyCount",
        "x-acs-content-sha256": payload_hash,
        "x-acs-date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "x-acs-signature-nonce": str(uuid4()),
        "x-acs-version": "2019-12-30",
    }
    signed_header_names = sorted(headers)
    canonical_headers = "".join(
        f"{name}:{headers[name].strip()}\n" for name in signed_header_names
    )
    signed_headers = ";".join(signed_header_names)
    canonical_request = "\n".join(
        [
            "POST",
            canonical_uri,
            "",
            canonical_headers,
            signed_headers,
            payload_hash,
        ]
    )
    string_to_sign = (
        "ACS3-HMAC-SHA256\n"
        f"{hashlib.sha256(canonical_request.encode('utf-8')).hexdigest()}"
    )
    signature = hmac.new(
        access_key_secret.get_secret_value().encode("utf-8"),
        string_to_sign.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    headers["authorization"] = (
        "ACS3-HMAC-SHA256 "
        f"Credential={access_key_id.get_secret_value()},"
        f"SignedHeaders={signed_headers},Signature={signature}"
    )
    return endpoint, body, headers


async def call_aliyun_body_count(
    client: httpx.AsyncClient,
    config: RuntimeConfig,
    image_url: AnyHttpUrl,
) -> int:
    last_error = BodyCountCallError("阿里云人体计数调用失败")
    for attempt in range(config.retries + 1):
        endpoint, body, headers = _build_aliyun_request(config, image_url)
        try:
            response = await client.post(
                endpoint,
                content=body,
                headers=headers,
                timeout=config.body_count_timeout_seconds,
            )
            if response.status_code >= 400:
                raise _body_count_error_for_status(response.status_code)
            return _parse_body_count_response(response)
        except httpx.TimeoutException:
            last_error = BodyCountCallError("阿里云人体计数超时", retryable=True)
        except httpx.TransportError:
            last_error = BodyCountCallError("阿里云网络连接失败", retryable=True)
        except BodyCountCallError as exc:
            last_error = exc

        if not last_error.retryable or attempt == config.retries:
            raise last_error
        await _retry_delay(attempt)

    raise last_error


def _validate_body_count_image(image: CapturedImage) -> None:
    if len(image.data) > MAX_BODY_COUNT_IMAGE_BYTES:
        raise BodyCountCallError("图片超过阿里云3MiB限制")
    if image.media_type not in BODY_COUNT_MEDIA_TYPES:
        raise BodyCountCallError("图片格式不受阿里云人体计数支持")


def _temporary_object_key(image: CapturedImage) -> str:
    extensions = {
        "image/jpeg": "jpg",
        "image/png": "png",
        "image/bmp": "bmp",
    }
    extension = extensions[image.media_type]
    return (
        f"rhythmnest-count/{datetime.now(UTC):%Y/%m/%d}/"
        f"{uuid4().hex}.{extension}"
    )


class RoomAnalyzer:
    def __init__(
        self,
        config: RuntimeConfig,
        image_client: httpx.AsyncClient,
        model_client: httpx.AsyncClient,
        aliyun_client: httpx.AsyncClient | None = None,
        object_store: TemporaryObjectStore | None = None,
    ) -> None:
        self._config = config
        self._image_client = image_client
        self._model_client = model_client
        self._aliyun_client = aliyun_client or model_client
        if object_store is None and config.body_count_enabled:
            object_store = AliyunOssTemporaryObjectStore(config)
        self._object_store = object_store

    def _capture_tasks_for_analysis(self) -> dict[str, asyncio.Task[CapturedImage]]:
        tasks: dict[str, asyncio.Task[CapturedImage]] = {}
        urls: list[AnyHttpUrl] = []
        if self._config.deepseek_enabled:
            for room in self._config.rooms:
                urls.extend(room.cameras)
        if self._config.body_count_enabled:
            urls.extend(target.url for target in self._config.body_count_targets)

        for camera_url in urls:
            key = str(camera_url)
            if key not in tasks:
                tasks[key] = asyncio.create_task(
                    fetch_camera_image(
                        self._image_client,
                        camera_url,
                        0,
                        timeout_seconds=self._config.fetch_timeout_seconds,
                        retries=self._config.retries,
                    )
                )
        return tasks

    async def analyze_room(
        self,
        room: RoomConfig,
        *,
        model_semaphore: asyncio.Semaphore | None = None,
        capture_tasks: dict[str, asyncio.Task[CapturedImage]] | None = None,
    ) -> RoomResult:
        if capture_tasks is None:
            capture_tasks = {}
            for camera_url in room.cameras:
                key = str(camera_url)
                if key not in capture_tasks:
                    capture_tasks[key] = asyncio.create_task(
                        fetch_camera_image(
                            self._image_client,
                            camera_url,
                            0,
                            timeout_seconds=self._config.fetch_timeout_seconds,
                            retries=self._config.retries,
                        )
                    )

        task_started = time.perf_counter()
        status = "exception"
        try:
            result = await self._analyze_room(
                room,
                task_started=task_started,
                model_semaphore=model_semaphore,
                capture_tasks=capture_tasks,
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
        capture_tasks: dict[str, asyncio.Task[CapturedImage]],
    ) -> RoomResult:
        unique_cameras: list[tuple[int, AnyHttpUrl]] = []
        seen_urls: set[str] = set()
        for camera_index, camera_url in enumerate(room.cameras, start=1):
            key = str(camera_url)
            if key not in seen_urls:
                seen_urls.add(key)
                unique_cameras.append((camera_index, camera_url))

        capture_started = time.perf_counter()
        capture_results = await asyncio.gather(
            *(capture_tasks[str(camera_url)] for _, camera_url in unique_cameras),
            return_exceptions=True,
        )
        _log_room_stage_timing(
            room.name, "image_fetch", capture_started, task_started
        )

        images: list[CapturedImage] = []
        warnings: list[str] = []
        for (camera_index, _), result in zip(unique_cameras, capture_results, strict=True):
            if isinstance(result, CapturedImage):
                images.append(replace(result, camera_index=camera_index))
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

    async def _analyze_model_outputs(
        self, capture_tasks: dict[str, asyncio.Task[CapturedImage]]
    ) -> tuple[RoomResult, ...]:
        semaphore = asyncio.Semaphore(self._config.max_parallel_rooms)

        async def guarded(room: RoomConfig) -> RoomResult:
            try:
                return await self.analyze_room(
                    room,
                    model_semaphore=semaphore,
                    capture_tasks=capture_tasks,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                LOGGER.error("unexpected room analysis failure room=%s", room.name)
                return RoomResult(room_name=room.name, error="内部处理错误")

        results = await asyncio.gather(
            *(guarded(room) for room in self._config.rooms)
        )
        return tuple(results)

    async def _delete_temporary_object(
        self, object_key: str, version_id: str | None
    ) -> None:
        object_store = self._object_store
        if object_store is None:
            raise OssObjectError("未配置OSS临时图片存储")

        deletion = asyncio.create_task(object_store.delete(object_key, version_id))
        try:
            await asyncio.shield(deletion)
        except asyncio.CancelledError:
            try:
                await deletion
            except Exception:
                LOGGER.exception(
                    "OSS temporary object cleanup failed after cancellation key=%s",
                    object_key,
                )
            raise

    async def _count_body_url(
        self,
        image_url: AnyHttpUrl,
        capture_tasks: dict[str, asyncio.Task[CapturedImage]],
    ) -> int:
        object_store = self._object_store
        if object_store is None:
            raise OssObjectError("未配置OSS临时图片存储")

        image = await capture_tasks[str(image_url)]
        _validate_body_count_image(image)
        object_key = _temporary_object_key(image)
        uploaded: UploadedObject | None = None
        try:
            uploaded = await object_store.upload(object_key, image)
            person_number = await call_aliyun_body_count(
                self._aliyun_client,
                self._config,
                uploaded.signed_url,
            )
        except BaseException:
            try:
                await self._delete_temporary_object(
                    object_key,
                    uploaded.version_id if uploaded is not None else None,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                LOGGER.exception(
                    "OSS temporary object cleanup failed key=%s",
                    object_key,
                )
            raise

        await self._delete_temporary_object(object_key, uploaded.version_id)
        return person_number

    async def _analyze_body_counts(
        self, capture_tasks: dict[str, asyncio.Task[CapturedImage]]
    ) -> tuple[BodyCountResult, ...]:
        request_tasks: dict[str, asyncio.Task[int]] = {}
        for target in self._config.body_count_targets:
            key = str(target.url)
            if key not in request_tasks:
                request_tasks[key] = asyncio.create_task(
                    self._count_body_url(target.url, capture_tasks)
                )

        async def guarded(target_name: str, url: AnyHttpUrl) -> BodyCountResult:
            try:
                person_number = await request_tasks[str(url)]
                return BodyCountResult(
                    target_name=target_name,
                    person_number=person_number,
                )
            except asyncio.CancelledError:
                raise
            except BodyCountCallError as exc:
                LOGGER.warning("body count call failed target=%s", target_name)
                return BodyCountResult(
                    target_name=target_name,
                    error=exc.public_message,
                )
            except CameraFetchError as exc:
                LOGGER.warning("body count image capture failed target=%s", target_name)
                return BodyCountResult(
                    target_name=target_name,
                    error=f"图片抓取失败：{exc.public_message}",
                )
            except OssObjectError as exc:
                LOGGER.warning("body count OSS operation failed target=%s", target_name)
                return BodyCountResult(
                    target_name=target_name,
                    error=exc.public_message,
                )
            except Exception:
                LOGGER.error("unexpected body count failure target=%s", target_name)
                return BodyCountResult(target_name=target_name, error="内部处理错误")

        results = await asyncio.gather(
            *(
                guarded(target.name, target.url)
                for target in self._config.body_count_targets
            )
        )
        return tuple(results)

    async def analyze_all(self) -> AnalysisResults:
        capture_tasks = self._capture_tasks_for_analysis()

        async def body_counts() -> tuple[BodyCountResult, ...]:
            if not self._config.body_count_enabled:
                return ()
            return await self._analyze_body_counts(capture_tasks)

        async def model_outputs() -> tuple[RoomResult, ...]:
            if not self._config.deepseek_enabled:
                return ()
            return await self._analyze_model_outputs(capture_tasks)

        counted, modeled = await asyncio.gather(body_counts(), model_outputs())
        return AnalysisResults(body_counts=counted, model_outputs=modeled)


def _format_model_result(result: RoomResult) -> str:
    if result.succeeded:
        line = f"{result.room_name}：{result.conclusion}"
    else:
        line = f"{result.room_name}：错误：{result.error or '未知错误'}"
    if result.warnings:
        line += f"（{'；'.join(result.warnings)}）"
    return line


def format_results(results: AnalysisResults) -> str:
    sections: list[str] = []
    if results.body_counts:
        body_count_parts: list[str] = []
        for result in results.body_counts:
            if result.succeeded:
                body_count_parts.append(
                    f"{result.target_name}：{result.person_number}"
                )
            else:
                body_count_parts.append(
                    f"{result.target_name}：错误：{result.error or '未知错误'}"
                )
        sections.append(f"人体计数：\n{'，'.join(body_count_parts)}")

    if results.model_outputs:
        lines = [_format_model_result(result) for result in results.model_outputs]
        model_text = "\n".join(lines)
        sections.append(f"大模型输出：\n{model_text}")

    return "\n\n".join(sections)

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
from urllib.parse import parse_qs

import httpx
import pytest
from PIL import Image
from pydantic import AnyHttpUrl

from rhythmnest_count.config import RoomConfig, RuntimeConfig
from rhythmnest_count.service import (
    AliyunOssTemporaryObjectStore,
    AnalysisResults,
    BodyCountResult,
    CapturedImage,
    OssObjectError,
    RoomAnalyzer,
    RoomResult,
    UploadedObject,
    call_aliyun_body_count,
    call_deepseek,
    format_results,
)


def png_bytes(color: str = "white") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), color=color).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeObjectStore:
    def __init__(self, *, upload_error: OssObjectError | None = None) -> None:
        self.upload_error = upload_error
        self.uploaded: list[tuple[str, CapturedImage]] = []
        self.deleted: list[tuple[str, str | None]] = []

    async def upload(
        self, object_key: str, image: CapturedImage
    ) -> UploadedObject:
        self.uploaded.append((object_key, image))
        if self.upload_error is not None:
            raise self.upload_error
        digest = hashlib.sha256(image.data).hexdigest()
        return UploadedObject(
            signed_url=AnyHttpUrl(
                f"https://test-body-count.oss-cn-shanghai.aliyuncs.com/"
                f"{digest}.png?signature=test"
            ),
            version_id=f"version-{digest}",
        )

    async def delete(self, object_key: str, version_id: str | None) -> None:
        self.deleted.append((object_key, version_id))


def make_config(
    *,
    two_rooms: bool = False,
    retries: int = 0,
    deepseek: bool = True,
    body_count_targets: list[dict[str, str]] | None = None,
) -> RuntimeConfig:
    rooms: list[dict[str, object]] = [
        {
            "name": "一号房",
            "prompt": "统计一号房人数",
            "cameras": [
                "http://camera.local/entrance.png",
                "http://camera.local/hall.png",
            ],
        }
    ]
    if two_rooms:
        rooms.append(
            {
                "name": "二号房",
                "prompt": "统计二号房人数",
                "cameras": ["http://camera.local/room-two.png"],
            }
        )
    values: dict[str, object] = {
        "RHYTHMNEST_ROOMS_JSON": rooms,
        "DEEPSEEK_API_KEY": "test-key",
        "RHYTHMNEST_HOST": "127.0.0.1",
        "RHYTHMNEST_PORT": 8000,
        "RHYTHMNEST_LOG_LEVEL": "INFO",
        "RHYTHMNEST_FETCH_TIMEOUT_SECONDS": 1,
        "RHYTHMNEST_MODEL_TIMEOUT_SECONDS": 1,
        "RHYTHMNEST_HEARTBEAT_INTERVAL_SECONDS": 1,
        "RHYTHMNEST_RETRIES": retries,
        "RHYTHMNEST_MAX_PARALLEL_ROOMS": 2,
        "DEEPSEEK_BASE_URL": "https://api.deepseek.test",
        "DEEPSEEK_MODEL": "deepseek-v4-flash-vision-exp",
        "DEEPSEEK_THINKING": "enabled",
        "DEEPSEEK_REASONING_EFFORT": "low",
        "DEEPSEEK_MAX_TOKENS": 512,
    }
    if not deepseek:
        values.pop("DEEPSEEK_API_KEY")
        values["RHYTHMNEST_ROOMS_JSON"] = []
    if body_count_targets is not None:
        values.update(
            {
                "ALIBABA_CLOUD_ACCESS_KEY_ID": "test-access-key-id",
                "ALIBABA_CLOUD_ACCESS_KEY_SECRET": "test-access-key-secret",
                "ALIBABA_CLOUD_OSS_BUCKET": "test-body-count",
                "RHYTHMNEST_BODY_COUNT_TARGETS_JSON": body_count_targets,
                "ALIBABA_CLOUD_FACEBODY_ENDPOINT": "https://facebody.aliyun.test",
            }
        )
    return RuntimeConfig.model_validate(values)


@pytest.mark.asyncio
async def test_rooms_are_sent_as_independent_model_requests() -> None:
    config = make_config(two_rooms=True)
    requests: list[dict[str, object]] = []

    def image_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=png_bytes(), request=request)

    def model_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        prompt = body["messages"][0]["content"][0]["text"]
        count = "5人" if "一号房" in prompt else "2人"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": count}}
                ]
            },
            request=request,
        )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(image_handler)) as image_client,
        httpx.AsyncClient(transport=httpx.MockTransport(model_handler)) as model_client,
    ):
        analysis = await RoomAnalyzer(config, image_client, model_client).analyze_all()

    results = analysis.model_outputs
    assert [result.room_name for result in results] == ["一号房", "二号房"]
    assert [result.conclusion for result in results] == ["5人", "2人"]
    assert len(requests) == 2
    assert [message["role"] for message in requests[0]["messages"]] == ["user"]
    assert [message["role"] for message in requests[1]["messages"]] == ["user"]
    first_content = requests[0]["messages"][0]["content"]
    second_content = requests[1]["messages"][0]["content"]
    assert sum(part["type"] == "image_url" for part in first_content) == 2
    assert sum(part["type"] == "image_url" for part in second_content) == 1
    assert "机位序号: 1" in str(first_content)
    assert "机位名称" not in str(first_content)
    assert "统计一号房人数" in str(first_content)
    assert "统计二号房人数" not in str(first_content)


@pytest.mark.asyncio
async def test_each_room_starts_model_after_its_own_images_finish() -> None:
    config = make_config(two_rooms=True)
    slow_image_release = asyncio.Event()
    slow_image_started = asyncio.Event()
    first_model_started = asyncio.Event()
    both_models_started = asyncio.Event()
    model_release = asyncio.Event()
    first_room_images_finished = 0
    slow_image_finished = False
    model_started = 0

    async def image_handler(request: httpx.Request) -> httpx.Response:
        nonlocal first_room_images_finished, slow_image_finished
        if request.url.path.endswith("room-two.png"):
            slow_image_started.set()
            await slow_image_release.wait()
            slow_image_finished = True
        else:
            first_room_images_finished += 1
        return httpx.Response(200, content=png_bytes(), request=request)

    async def model_handler(request: httpx.Request) -> httpx.Response:
        nonlocal model_started
        body = json.loads(request.content)
        prompt = body["messages"][0]["content"][0]["text"]
        if "一号房" in prompt:
            assert first_room_images_finished == 2
            first_model_started.set()
        else:
            assert slow_image_finished
        model_started += 1
        if model_started == 2:
            both_models_started.set()
        await model_release.wait()
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "1人"}}
                ]
            },
            request=request,
        )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(image_handler)) as image_client,
        httpx.AsyncClient(transport=httpx.MockTransport(model_handler)) as model_client,
    ):
        analysis = asyncio.create_task(
            RoomAnalyzer(config, image_client, model_client).analyze_all()
        )
        try:
            await asyncio.wait_for(slow_image_started.wait(), timeout=1)
            await asyncio.wait_for(first_model_started.wait(), timeout=1)
            assert not slow_image_finished

            slow_image_release.set()
            await asyncio.wait_for(both_models_started.wait(), timeout=1)
            assert model_started == 2

            model_release.set()
            combined_results = await asyncio.wait_for(analysis, timeout=1)
        finally:
            slow_image_release.set()
            model_release.set()
            if not analysis.done():
                analysis.cancel()

    assert [result.room_name for result in combined_results.model_outputs] == [
        "一号房",
        "二号房",
    ]


@pytest.mark.asyncio
async def test_room_timing_logs_each_stage_and_total_latency(
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = make_config()

    def image_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=png_bytes(), request=request)

    def model_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "1人"}}
                ]
            },
            request=request,
        )

    with caplog.at_level(logging.INFO, logger="rhythmnest_count.service"):
        async with (
            httpx.AsyncClient(
                transport=httpx.MockTransport(image_handler)
            ) as image_client,
            httpx.AsyncClient(
                transport=httpx.MockTransport(model_handler)
            ) as model_client,
        ):
            await RoomAnalyzer(config, image_client, model_client).analyze_all()

    messages = [record.getMessage() for record in caplog.records]
    stage_messages = [message for message in messages if "room stage finished" in message]
    assert [
        next(stage for stage in ("image_fetch", "model_queue", "model_call") if stage in message)
        for message in stage_messages
    ] == ["image_fetch", "model_queue", "model_call"]
    assert all("latency_ms=" in message for message in stage_messages)
    assert all("total_latency_ms=" in message for message in stage_messages)
    assert any(
        "room task finished room=一号房 status=success total_latency_ms=" in message
        for message in messages
    )


@pytest.mark.asyncio
async def test_partial_camera_failure_keeps_room_successful() -> None:
    config = make_config()

    def image_handler(request: httpx.Request) -> httpx.Response:
        status = 404 if request.url.path.endswith("entrance.png") else 200
        content = png_bytes() if status == 200 else b""
        return httpx.Response(status, content=content, request=request)

    def model_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        image_count = sum(
            part["type"] == "image_url" for part in body["messages"][0]["content"]
        )
        assert image_count == 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "3人"}}
                ]
            },
            request=request,
        )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(image_handler)) as image_client,
        httpx.AsyncClient(transport=httpx.MockTransport(model_handler)) as model_client,
    ):
        result = (
            await RoomAnalyzer(config, image_client, model_client).analyze_all()
        ).model_outputs[0]

    assert result.succeeded
    assert result.conclusion == "3人"
    assert result.warnings == ("机位1抓取失败：图片服务器返回异常状态",)


@pytest.mark.asyncio
async def test_all_cameras_failing_skips_model_call() -> None:
    config = make_config()
    model_called = False

    def image_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, request=request)

    def model_handler(request: httpx.Request) -> httpx.Response:
        nonlocal model_called
        model_called = True
        return httpx.Response(500, request=request)

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(image_handler)) as image_client,
        httpx.AsyncClient(transport=httpx.MockTransport(model_handler)) as model_client,
    ):
        result = (
            await RoomAnalyzer(config, image_client, model_client).analyze_all()
        ).model_outputs[0]

    assert not result.succeeded
    assert result.error == "所有机位均不可用"
    assert result.warnings == ()
    assert not model_called


@pytest.mark.asyncio
async def test_model_response_line_breaks_are_removed() -> None:
    config = make_config()

    def model_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "当前\n约有\r\n8人\u2028"},
                    }
                ]
            },
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(model_handler)) as client:
        conclusion = await call_deepseek(client, config, config.rooms[0], [])

    assert conclusion == "当前约有8人"


def test_plain_text_formatter_uses_no_markdown_wrapper() -> None:
    result = format_results(
        AnalysisResults(
            model_outputs=(
                RoomResult(
                    room_name="一号房",
                    conclusion="当前约有8人",
                    warnings=("机位1抓取失败：图片获取超时",),
                ),
                RoomResult(room_name="二号房", error="所有机位均不可用"),
                RoomResult(room_name="三号房", conclusion="当前约有10人"),
            )
        )
    )

    assert result == (
        "大模型输出：\n"
        "一号房：当前约有8人（机位1抓取失败：图片获取超时）\n"
        "二号房：错误：所有机位均不可用\n"
        "三号房：当前约有10人"
    )
    assert "#" not in result
    assert "**" not in result


@pytest.mark.asyncio
async def test_aliyun_request_is_signed_and_person_number_is_parsed() -> None:
    image_url = "http://camera.local/inside.jpg?size=large"
    config = make_config(
        deepseek=False,
        body_count_targets=[{"name": "里屋", "url": image_url}],
    )

    def aliyun_handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/"
        assert request.headers["x-acs-action"] == "DetectBodyCount"
        assert request.headers["x-acs-version"] == "2019-12-30"
        assert request.headers["content-type"] == "application/x-www-form-urlencoded"
        assert request.headers["x-acs-content-sha256"] == hashlib.sha256(
            request.content
        ).hexdigest()
        assert request.headers["authorization"].startswith(
            "ACS3-HMAC-SHA256 Credential=test-access-key-id,"
        )
        assert parse_qs(request.content.decode("utf-8")) == {"ImageURL": [image_url]}
        return httpx.Response(
            200,
            json={"RequestId": "request-id", "Data": {"PersonNumber": 2}},
            request=request,
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(aliyun_handler)
    ) as client:
        person_number = await call_aliyun_body_count(
            client, config, config.body_count_targets[0].url
        )

    assert person_number == 2


@pytest.mark.asyncio
async def test_oss_store_deletes_the_exact_uploaded_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = make_config(
        deepseek=False,
        body_count_targets=[
            {"name": "里屋", "url": "http://camera.local/inside.jpg"}
        ],
    )
    put_calls: list[tuple[str, bytes, dict[str, str]]] = []
    delete_calls: list[tuple[str, dict[str, str] | None]] = []

    class Result:
        status = 204
        versionid = "uploaded-version-id"

    class Bucket:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def sign_url(
            self, _method: str, key: str, _expires: int, *, slash_safe: bool
        ) -> str:
            assert slash_safe
            return f"https://test-body-count.oss-cn-shanghai.aliyuncs.com/{key}?sig=test"

        def put_object(
            self, key: str, data: bytes, *, headers: dict[str, str]
        ) -> Result:
            put_calls.append((key, data, headers))
            return Result()

        def delete_object(
            self, key: str, *, params: dict[str, str] | None
        ) -> Result:
            delete_calls.append((key, params))
            return Result()

    monkeypatch.setattr("rhythmnest_count.service.oss2.AuthV4", lambda *_args: object())
    monkeypatch.setattr("rhythmnest_count.service.oss2.Bucket", Bucket)
    image = CapturedImage(
        camera_index=0,
        media_type="image/png",
        data=png_bytes(),
        width=4,
        height=4,
    )
    store = AliyunOssTemporaryObjectStore(config)

    uploaded = await store.upload("rhythmnest-count/test.png", image)
    await store.delete("rhythmnest-count/test.png", uploaded.version_id)

    assert uploaded.version_id == "uploaded-version-id"
    assert put_calls == [
        (
            "rhythmnest-count/test.png",
            image.data,
            {
                "Content-Type": "image/png",
                "x-oss-object-acl": "private",
                "x-oss-forbid-overwrite": "true",
            },
        )
    ]
    assert delete_calls == [
        ("rhythmnest-count/test.png", {"versionId": "uploaded-version-id"})
    ]


@pytest.mark.asyncio
async def test_body_count_urls_are_deduplicated_and_aliases_keep_order() -> None:
    targets = [
        {"name": "里屋", "url": "http://camera.local/inside.jpg"},
        {"name": "里屋别名", "url": "http://camera.local/inside.jpg"},
        {"name": "外屋", "url": "http://camera.local/outside.jpg"},
    ]
    config = make_config(deepseek=False, body_count_targets=targets)
    requested_urls: list[str] = []
    object_store = FakeObjectStore()
    inside_image = png_bytes("white")
    outside_image = png_bytes("black")
    counts_by_digest = {
        hashlib.sha256(inside_image).hexdigest(): 2,
        hashlib.sha256(outside_image).hexdigest(): 4,
    }

    def image_handler(request: httpx.Request) -> httpx.Response:
        image = inside_image if request.url.path.endswith("inside.jpg") else outside_image
        return httpx.Response(200, content=image, request=request)

    def unused_handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected model request: {request.url}")

    def aliyun_handler(request: httpx.Request) -> httpx.Response:
        image_url = parse_qs(request.content.decode("utf-8"))["ImageURL"][0]
        requested_urls.append(image_url)
        digest = httpx.URL(image_url).path.rsplit("/", 1)[-1].removesuffix(".png")
        count = counts_by_digest[digest]
        return httpx.Response(
            200,
            json={"Data": {"PersonNumber": count}},
            request=request,
        )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(image_handler)) as image_client,
        httpx.AsyncClient(transport=httpx.MockTransport(unused_handler)) as model_client,
        httpx.AsyncClient(transport=httpx.MockTransport(aliyun_handler)) as aliyun_client,
    ):
        results = await RoomAnalyzer(
            config, image_client, model_client, aliyun_client, object_store
        ).analyze_all()

    assert len(requested_urls) == 2
    assert all(url.startswith("https://test-body-count.oss-") for url in requested_urls)
    assert len(object_store.uploaded) == 2
    assert {key for key, _ in object_store.deleted} == {
        key for key, _ in object_store.uploaded
    }
    assert all(version_id is not None for _, version_id in object_store.deleted)
    assert [result.target_name for result in results.body_counts] == [
        "里屋",
        "里屋别名",
        "外屋",
    ]
    assert [result.person_number for result in results.body_counts] == [2, 2, 4]
    assert results.model_outputs == ()


@pytest.mark.asyncio
async def test_camera_urls_are_deduplicated_across_rooms_and_within_a_room() -> None:
    shared_url = "http://camera.local/shared.png"
    config = make_config(two_rooms=True).model_copy(
        update={
            "rooms": (
                RoomConfig.model_validate(
                    {
                        "name": "一号房",
                        "prompt": "统计一号房人数",
                        "cameras": [shared_url, shared_url],
                    }
                ),
                RoomConfig.model_validate(
                    {
                        "name": "二号房",
                        "prompt": "统计二号房人数",
                        "cameras": [shared_url],
                    }
                ),
            )
        }
    )
    image_requests = 0
    model_image_counts: list[int] = []

    def image_handler(request: httpx.Request) -> httpx.Response:
        nonlocal image_requests
        image_requests += 1
        return httpx.Response(200, content=png_bytes(), request=request)

    def model_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        model_image_counts.append(
            sum(
                part["type"] == "image_url"
                for part in body["messages"][0]["content"]
            )
        )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "1人"}}
                ]
            },
            request=request,
        )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(image_handler)) as image_client,
        httpx.AsyncClient(transport=httpx.MockTransport(model_handler)) as model_client,
    ):
        await RoomAnalyzer(config, image_client, model_client).analyze_all()

    assert image_requests == 1
    assert model_image_counts == [1, 1]


@pytest.mark.asyncio
async def test_camera_fetch_is_shared_by_deepseek_and_body_count() -> None:
    shared_url = "http://camera.local/entrance.png"
    config = make_config(
        body_count_targets=[{"name": "门口", "url": shared_url}]
    )
    image_requests: dict[str, int] = {}
    object_store = FakeObjectStore()

    def image_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        image_requests[path] = image_requests.get(path, 0) + 1
        return httpx.Response(200, content=png_bytes(), request=request)

    def model_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "2人"}}
                ]
            },
            request=request,
        )

    def aliyun_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"Data": {"PersonNumber": 2}},
            request=request,
        )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(image_handler)) as image_client,
        httpx.AsyncClient(transport=httpx.MockTransport(model_handler)) as model_client,
        httpx.AsyncClient(transport=httpx.MockTransport(aliyun_handler)) as aliyun_client,
    ):
        results = await RoomAnalyzer(
            config, image_client, model_client, aliyun_client, object_store
        ).analyze_all()

    assert image_requests["/entrance.png"] == 1
    assert sum(image_requests.values()) == 2
    assert results.body_counts[0].person_number == 2
    assert results.model_outputs[0].conclusion == "2人"


@pytest.mark.asyncio
async def test_aliyun_and_deepseek_requests_run_concurrently() -> None:
    config = make_config(
        body_count_targets=[
            {"name": "里屋", "url": "http://camera.local/inside.jpg"}
        ]
    )
    aliyun_started = asyncio.Event()
    model_started = asyncio.Event()
    release = asyncio.Event()

    def image_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=png_bytes(), request=request)

    async def model_handler(request: httpx.Request) -> httpx.Response:
        model_started.set()
        await release.wait()
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "2人"}}
                ]
            },
            request=request,
        )

    async def aliyun_handler(request: httpx.Request) -> httpx.Response:
        aliyun_started.set()
        await release.wait()
        return httpx.Response(
            200,
            json={"Data": {"PersonNumber": 2}},
            request=request,
        )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(image_handler)) as image_client,
        httpx.AsyncClient(transport=httpx.MockTransport(model_handler)) as model_client,
        httpx.AsyncClient(transport=httpx.MockTransport(aliyun_handler)) as aliyun_client,
    ):
        object_store = FakeObjectStore()
        analysis = asyncio.create_task(
            RoomAnalyzer(
                config, image_client, model_client, aliyun_client, object_store
            ).analyze_all()
        )
        try:
            await asyncio.wait_for(aliyun_started.wait(), timeout=1)
            await asyncio.wait_for(model_started.wait(), timeout=1)
            assert not analysis.done()
            release.set()
            results = await asyncio.wait_for(analysis, timeout=1)
        finally:
            release.set()
            if not analysis.done():
                analysis.cancel()

    assert results.body_counts[0].person_number == 2
    assert results.model_outputs[0].conclusion == "2人"
    assert len(object_store.deleted) == 1


@pytest.mark.asyncio
async def test_oss_object_is_deleted_when_body_count_call_fails() -> None:
    config = make_config(
        deepseek=False,
        body_count_targets=[
            {"name": "里屋", "url": "http://camera.local/inside.jpg"}
        ],
    )
    object_store = FakeObjectStore()

    def image_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=png_bytes(), request=request)

    def unused_handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected request: {request.url}")

    def aliyun_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, request=request)

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(image_handler)) as image_client,
        httpx.AsyncClient(transport=httpx.MockTransport(unused_handler)) as model_client,
        httpx.AsyncClient(transport=httpx.MockTransport(aliyun_handler)) as aliyun_client,
    ):
        results = await RoomAnalyzer(
            config, image_client, model_client, aliyun_client, object_store
        ).analyze_all()

    assert results.body_counts[0].error == "阿里云请求参数无效"
    assert len(object_store.uploaded) == 1
    assert object_store.deleted == [
        (
            object_store.uploaded[0][0],
            f"version-{hashlib.sha256(object_store.uploaded[0][1].data).hexdigest()}",
        )
    ]


@pytest.mark.asyncio
async def test_oss_delete_is_attempted_when_upload_fails() -> None:
    config = make_config(
        deepseek=False,
        body_count_targets=[
            {"name": "里屋", "url": "http://camera.local/inside.jpg"}
        ],
    )
    object_store = FakeObjectStore(
        upload_error=OssObjectError("OSS临时图片上传失败")
    )

    def image_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=png_bytes(), request=request)

    def unused_handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected request: {request.url}")

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(image_handler)) as image_client,
        httpx.AsyncClient(transport=httpx.MockTransport(unused_handler)) as unused_client,
    ):
        results = await RoomAnalyzer(
            config,
            image_client,
            unused_client,
            unused_client,
            object_store,
        ).analyze_all()

    assert results.body_counts[0].error == "OSS临时图片上传失败"
    assert len(object_store.uploaded) == 1
    assert object_store.deleted == [(object_store.uploaded[0][0], None)]


def test_combined_formatter_uses_requested_sections() -> None:
    text = format_results(
        AnalysisResults(
            body_counts=(
                BodyCountResult(target_name="里屋", person_number=2),
                BodyCountResult(target_name="外屋", person_number=4),
            ),
            model_outputs=(
                RoomResult(room_name="里屋", conclusion="约有2人"),
                RoomResult(room_name="外屋", conclusion="约有4人"),
            ),
        )
    )

    assert text == (
        "人体计数：\n"
        "里屋：2，外屋：4\n\n"
        "大模型输出：\n"
        "里屋：约有2人\n"
        "外屋：约有4人"
    )

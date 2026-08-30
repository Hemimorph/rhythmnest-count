from __future__ import annotations

import asyncio
import io
import json
import logging

import httpx
import pytest
from PIL import Image

from rhythmnest_count.config import RuntimeConfig
from rhythmnest_count.service import RoomAnalyzer, call_deepseek, format_results


def png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), color="white").save(buffer, format="PNG")
    return buffer.getvalue()


def make_config(*, two_rooms: bool = False, retries: int = 0) -> RuntimeConfig:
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
    return RuntimeConfig.model_validate(
        {
            "DEEPSEEK_API_KEY": "test-key",
            "RHYTHMNEST_ROOMS_JSON": rooms,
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
    )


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
        results = await RoomAnalyzer(config, image_client, model_client).analyze_all()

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
            results = await asyncio.wait_for(analysis, timeout=1)
        finally:
            slow_image_release.set()
            model_release.set()
            if not analysis.done():
                analysis.cancel()

    assert [result.room_name for result in results] == ["一号房", "二号房"]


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
        result = (await RoomAnalyzer(config, image_client, model_client).analyze_all())[0]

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
        result = (await RoomAnalyzer(config, image_client, model_client).analyze_all())[0]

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
    from rhythmnest_count.service import RoomResult

    result = format_results(
        [
            RoomResult(
                room_name="一号房",
                conclusion="当前约有8人",
                warnings=("机位1抓取失败：图片获取超时",),
            ),
            RoomResult(room_name="二号房", error="所有机位均不可用"),
            RoomResult(room_name="三号房", conclusion="当前约有10人"),
        ]
    )

    assert result == (
        "一号房：当前约有8人（机位1抓取失败：图片获取超时）\n\n"
        "二号房：错误：所有机位均不可用\n\n"
        "三号房：当前约有10人"
    )
    assert "#" not in result
    assert "**" not in result

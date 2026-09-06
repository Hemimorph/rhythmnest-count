from __future__ import annotations

import asyncio

import httpx
import pytest

from rhythmnest_count.app import create_app
from rhythmnest_count.service import AnalysisResults, RoomResult
from tests.test_service import make_config


class FakeAnalyzer:
    def __init__(self, results: AnalysisResults) -> None:
        self.results = results
        self.calls = 0

    async def analyze_all(self) -> AnalysisResults:
        self.calls += 1
        return self.results


class DelayedAnalyzer(FakeAnalyzer):
    async def analyze_all(self) -> AnalysisResults:
        await asyncio.sleep(0.02)
        return await super().analyze_all()


@pytest.mark.asyncio
async def test_count_returns_plain_text_and_reanalyzes_each_time() -> None:
    analyzer = FakeAnalyzer(
        AnalysisResults(
            model_outputs=(RoomResult(room_name="一号房", conclusion="8人"),)
        )
    )
    app = create_app(make_config(), analyzer=analyzer)  # type: ignore[arg-type]

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            first = await client.get("/count")
            second = await client.get("/count")

    assert first.status_code == 200
    assert first.headers["content-type"] == "text/plain; charset=utf-8"
    assert first.text == "大模型输出：\n一号房：8人"
    assert second.status_code == 200
    assert analyzer.calls == 2


@pytest.mark.asyncio
async def test_count_returns_200_for_partial_room_success() -> None:
    analyzer = FakeAnalyzer(
        AnalysisResults(
            model_outputs=(
                RoomResult(room_name="一号房", conclusion="5人"),
                RoomResult(room_name="二号房", error="所有机位均不可用"),
            )
        )
    )
    app = create_app(make_config(), analyzer=analyzer)  # type: ignore[arg-type]

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/count")

    assert response.status_code == 200
    assert "一号房：5人" in response.text
    assert "二号房：错误：所有机位均不可用" in response.text


@pytest.mark.asyncio
async def test_count_returns_502_when_every_room_fails() -> None:
    analyzer = FakeAnalyzer(
        AnalysisResults(
            model_outputs=(RoomResult(room_name="一号房", error="模型认证失败"),)
        )
    )
    app = create_app(make_config(), analyzer=analyzer)  # type: ignore[arg-type]

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/count")

    assert response.status_code == 502
    assert response.text == "大模型输出：\n一号房：错误：模型认证失败"


@pytest.mark.asyncio
async def test_streaming_count_sends_heartbeats_before_plain_text_result() -> None:
    analyzer = DelayedAnalyzer(
        AnalysisResults(
            model_outputs=(RoomResult(room_name="一号房", conclusion="8人"),)
        )
    )
    config = make_config().model_copy(update={"heartbeat_interval_seconds": 0.005})
    app = create_app(config, analyzer=analyzer)  # type: ignore[arg-type]

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/count/stream")

    assert response.status_code == 200
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-accel-buffering"] == "no"
    assert response.text.startswith("\n")
    assert "处理中" not in response.text
    assert response.text.endswith("大模型输出：\n一号房：8人")
    assert analyzer.calls == 1


@pytest.mark.asyncio
async def test_streaming_count_reports_failure_in_body_with_200_status() -> None:
    analyzer = FakeAnalyzer(
        AnalysisResults(
            model_outputs=(RoomResult(room_name="一号房", error="模型认证失败"),)
        )
    )
    app = create_app(make_config(), analyzer=analyzer)  # type: ignore[arg-type]

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/count/stream")

    assert response.status_code == 200
    assert response.text == "大模型输出：\n一号房：错误：模型认证失败"

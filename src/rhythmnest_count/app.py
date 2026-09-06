from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse, StreamingResponse

from .config import RuntimeConfig
from .service import RoomAnalyzer, format_results


def create_app(config: RuntimeConfig, *, analyzer: RoomAnalyzer | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if analyzer is not None:
            app.state.analyzer = analyzer
            yield
            return

        async with (
            httpx.AsyncClient(follow_redirects=True) as image_client,
            httpx.AsyncClient() as model_client,
            httpx.AsyncClient() as aliyun_client,
        ):
            app.state.analyzer = RoomAnalyzer(
                config, image_client, model_client, aliyun_client
            )
            yield

    app = FastAPI(
        title="RhythmNest Count",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    @app.get("/count", response_class=PlainTextResponse)
    async def count(request: Request) -> PlainTextResponse:
        room_analyzer: RoomAnalyzer = request.app.state.analyzer
        results = await room_analyzer.analyze_all()
        status_code = 200 if results.succeeded else 502
        return PlainTextResponse(format_results(results), status_code=status_code)

    @app.get("/count/stream", response_class=StreamingResponse)
    async def count_stream(request: Request) -> StreamingResponse:
        room_analyzer: RoomAnalyzer = request.app.state.analyzer

        async def generate() -> AsyncIterator[str]:
            analysis = asyncio.create_task(room_analyzer.analyze_all())
            try:
                while not analysis.done():
                    done, _ = await asyncio.wait(
                        {analysis}, timeout=config.heartbeat_interval_seconds
                    )
                    if analysis not in done:
                        yield "\n"
                yield format_results(await analysis)
            finally:
                if not analysis.done():
                    analysis.cancel()
                    with suppress(asyncio.CancelledError):
                        await analysis

        return StreamingResponse(
            generate(),
            media_type="text/plain",
            headers={
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
            },
        )

    return app

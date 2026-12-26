"""FraudLens FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import (
    dataset,
    evaluate,
    explain,
    health,
    models,
    monitoring,
    predict,
    settings,
)
from app.core.config import get_settings
from app.core.state import get_state


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state = get_state()
    state.startup_load()
    yield
    state.executor.shutdown(wait=False)


def create_app() -> FastAPI:
    cfg = get_settings()
    app = FastAPI(
        title="FraudLens API",
        description="Explainable Credit Card Fraud Detection & Risk Intelligence API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    prefix = "/api"
    app.include_router(health.router, prefix=prefix)
    app.include_router(dataset.router, prefix=prefix)
    app.include_router(models.router, prefix=prefix)
    app.include_router(predict.router, prefix=prefix)
    app.include_router(explain.router, prefix=prefix)
    app.include_router(evaluate.router, prefix=prefix)
    app.include_router(monitoring.router, prefix=prefix)
    app.include_router(settings.router, prefix=prefix)
    return app


app = create_app()

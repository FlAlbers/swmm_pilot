"""FastAPI application factory for the optional SWMM-Pilot web UI backend."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from .models import HealthResponse
from .routes.comparisons import router as comparisons_router
from .routes.experiments import router as experiments_router
from .routes.mlflow_links import router as mlflow_router
from .routes.reports import router as reports_router
from .routes.runs import router as runs_router
from .routes.viewer import custom_router as custom_viewer_router
from .routes.viewer import router as viewer_router


def _webui_static_root() -> Path:
    return Path(__file__).resolve().parents[1] / "webui_static"


def _webui_index_path() -> Path:
    return _webui_static_root() / "index.html"


def build_app(*, serve_frontend: bool = False) -> FastAPI:
    """Build the read-only SWMM-Pilot API application."""
    static_root = _webui_static_root()
    index_path = _webui_index_path()
    has_frontend = serve_frontend and index_path.exists()

    app = FastAPI(
        title="swmm_pilot web API",
        version="0.1.0",
        summary="Unified experiment, report, comparison, and viewer backend for SWMM-Pilot.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health", response_model=HealthResponse, tags=["health"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/", tags=["root"])
    def root() -> Response:
        """Return packaged frontend or small landing payload for manual browser opens."""
        if has_frontend:
            return FileResponse(index_path)
        return JSONResponse(
            {
                "service": "swmm_pilot web API",
                "status": "ok",
                "docs": "/docs",
                "openapi": "/openapi.json",
                "frontend_dev_hint": "Run separate frontend from frontend/ with `npm run dev` or build packaged webui first.",
                "api_examples": [
                    "/api/experiments",
                    "/api/runs",
                    "/api/health",
                ],
            }
        )

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        if has_frontend:
            favicon_path = static_root / "favicon.ico"
            if favicon_path.exists():
                return FileResponse(favicon_path)
        """Return an empty favicon response to avoid noisy browser 404s."""
        return Response(status_code=204)

    app.include_router(experiments_router)
    app.include_router(runs_router)
    app.include_router(reports_router)
    app.include_router(comparisons_router)
    app.include_router(viewer_router)
    app.include_router(custom_viewer_router)
    app.include_router(mlflow_router)

    if has_frontend:

        @app.get("/{full_path:path}", include_in_schema=False)
        def frontend_routes(full_path: str) -> Response:
            target = static_root / full_path
            if full_path and target.is_file():
                return FileResponse(target)
            return FileResponse(index_path)

    return app


def build_packaged_app() -> FastAPI:
    """Build app with packaged static web UI when available."""
    return build_app(serve_frontend=True)

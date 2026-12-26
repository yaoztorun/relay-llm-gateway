"""Application factory."""

from fastapi import FastAPI

from relay import __version__
from relay.api.errors import register_exception_handlers
from relay.api.routes import health
from relay.config import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build an application instance.

    Settings are loaded from the environment when not supplied, so invalid
    configuration raises here, before the server accepts any traffic.
    """
    settings = settings or Settings()
    expose_docs = settings.environment != "production"

    app = FastAPI(
        title="Relay",
        summary="Fault-tolerant LLM API gateway.",
        version=__version__,
        docs_url="/docs" if expose_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if expose_docs else None,
    )
    app.state.settings = settings
    register_exception_handlers(app)
    app.include_router(health.router)
    return app

"""Application factory."""

from fastapi import FastAPI

from relay import __version__
from relay.api.errors import register_exception_handlers
from relay.api.routes import chat, health
from relay.config import Settings
from relay.core.chat_service import ChatService
from relay.providers.mock import MockProvider

# Placeholders until routing configuration decides which providers and models exist.
DEFAULT_PROVIDER_NAME = "mock"
DEFAULT_UPSTREAM_MODEL = "mock-small"


def create_app(
    settings: Settings | None = None, *, chat_service: ChatService | None = None
) -> FastAPI:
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
    app.state.chat_service = chat_service or _default_chat_service()
    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(chat.router)
    return app


def _default_chat_service() -> ChatService:
    # A long-running process must not accumulate prompts in memory, so recording is off.
    provider = MockProvider(DEFAULT_PROVIDER_NAME, record_calls=False)
    return ChatService(provider, upstream_model=DEFAULT_UPSTREAM_MODEL)

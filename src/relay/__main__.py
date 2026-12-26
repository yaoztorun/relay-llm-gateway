"""Run the gateway with ``python -m relay``."""

import uvicorn

from relay.config import Settings
from relay.main import create_app


def main() -> None:
    settings = Settings()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()

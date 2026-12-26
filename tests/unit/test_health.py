from importlib.metadata import version

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import relay
from relay.config import Settings
from relay.main import create_app


def test_healthz_reports_ok_and_version(client: TestClient) -> None:
    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": relay.__version__}


def test_reported_version_is_the_installed_package_version(client: TestClient) -> None:
    installed = version("relay-llm-gateway")

    assert client.get("/healthz").json()["version"] == installed
    assert client.get("/openapi.json").json()["info"]["version"] == installed


def test_app_keeps_the_settings_it_was_built_with(settings: Settings) -> None:
    app = create_app(settings)

    assert app.state.settings is settings


def test_each_call_builds_an_independent_app(settings: Settings) -> None:
    assert create_app(settings) is not create_app(settings)


def test_apps_with_different_settings_do_not_affect_each_other() -> None:
    development = create_app(Settings(environment="development"))
    production = create_app(Settings(environment="production"))

    with TestClient(development) as dev_client, TestClient(production) as prod_client:
        assert prod_client.get("/docs").status_code == 404
        assert dev_client.get("/docs").status_code == 200
        assert prod_client.get("/docs").status_code == 404

    assert development.state.settings.environment == "development"
    assert production.state.settings.environment == "production"


def test_interactive_docs_are_available_in_development(client: TestClient) -> None:
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_interactive_docs_are_disabled_in_production() -> None:
    app = create_app(Settings(environment="production"))

    with TestClient(app) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404
        assert client.get("/openapi.json").status_code == 404
        assert client.get("/healthz").status_code == 200


def test_invalid_configuration_prevents_app_creation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RELAY_PORT", "not-a-number")

    with pytest.raises(ValidationError):
        create_app()

import pytest
from pydantic import ValidationError

from relay.config import Settings


def test_defaults_are_safe_for_local_development() -> None:
    settings = Settings()

    assert settings.environment == "development"
    assert settings.host == "127.0.0.1"
    assert settings.port == 8000


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RELAY_ENVIRONMENT", "production")
    monkeypatch.setenv("RELAY_HOST", "0.0.0.0")
    monkeypatch.setenv("RELAY_PORT", "9000")

    settings = Settings()

    assert settings.environment == "production"
    assert settings.host == "0.0.0.0"
    assert settings.port == 9000


def test_variables_without_the_prefix_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PORT", "9000")

    assert Settings().port == 8000


def test_dotenv_file_in_working_directory_is_read() -> None:
    with open(".env", "w", encoding="utf-8") as dotenv:
        dotenv.write("RELAY_PORT=9100\n")

    assert Settings().port == 9100


def test_environment_variable_takes_precedence_over_dotenv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with open(".env", "w", encoding="utf-8") as dotenv:
        dotenv.write("RELAY_PORT=9100\n")
    monkeypatch.setenv("RELAY_PORT", "9200")

    assert Settings().port == 9200


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("RELAY_PORT", "0"),
        ("RELAY_PORT", "70000"),
        ("RELAY_PORT", "not-a-number"),
        ("RELAY_ENVIRONMENT", "staging"),
    ],
)
def test_invalid_values_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError):
        Settings()

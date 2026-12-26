from importlib.metadata import version

import relay


def test_package_is_installed_and_reports_its_version() -> None:
    assert relay.__version__ == version("relay-llm-gateway")

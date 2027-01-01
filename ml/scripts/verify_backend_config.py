import os
from unittest.mock import patch

from pydantic import ValidationError

from backend.app.core.config import (
    Settings,
    get_settings,
    PROJECT_ROOT
)


print("=" * 60)
print("BACKEND CONFIGURATION VERIFICATION")
print("=" * 60)


# Isolate verification from local SHP_ overrides.

clean_environment = {
    key: value
    for key, value in os.environ.items()
    if not key.upper().startswith("SHP_")
}


with patch.dict(
    os.environ,
    clean_environment,
    clear=True
):

    settings = Settings(_env_file=None)


    # Test 1: Application name

    assert settings.app_name == "Smart Health Portal 2.0"

    print("Application name: PASSED")


    # Test 2: Application version

    assert settings.app_version == "0.1.0"

    print("Application version: PASSED")


    # Test 3: Default environment

    assert settings.environment == "development"

    print("Default environment: PASSED")


    # Test 4: Debug configuration

    assert settings.debug is False

    print("Debug configuration: PASSED")


    # Test 5: API version prefix

    assert settings.api_v1_prefix == "/api/v1"

    print("API version prefix: PASSED")


    # Test 6: Documentation paths

    assert settings.docs_url == "/docs"

    assert settings.redoc_url == "/redoc"

    assert settings.openapi_url == "/openapi.json"

    print("Documentation paths: PASSED")


    # Test 7: Server configuration

    assert settings.host == "127.0.0.1"

    assert settings.port == 8000

    print("Server configuration: PASSED")


    # Test 8: Prediction limits

    assert settings.default_top_k == 5

    assert settings.maximum_top_k == 49

    print("Prediction limits: PASSED")


    # Test 9: Research-only designation

    assert settings.research_only is True

    print("Research-only designation: PASSED")


    # Test 10: Medical disclaimer

    disclaimer = settings.medical_disclaimer.lower()

    assert "synthetic" in disclaimer

    assert "not clinically validated" in disclaimer

    assert "not medical diagnoses" in disclaimer

    print("Medical disclaimer: PASSED")


    # Test 11: Project root resolution

    assert (PROJECT_ROOT / "backend").is_dir()

    assert (PROJECT_ROOT / "ml").is_dir()

    assert (PROJECT_ROOT / "requirements.txt").is_file()

    print("Project root resolution: PASSED")


    # Test 12: Environment variable override

    with patch.dict(
        os.environ,
        {
            "SHP_PORT": "9000",
            "SHP_ENVIRONMENT": "testing",
            "SHP_DEFAULT_TOP_K": "3"
        }
    ):

        custom_settings = Settings(_env_file=None)

        assert custom_settings.port == 9000

        assert custom_settings.environment == "testing"

        assert custom_settings.default_top_k == 3

    print("Environment variable overrides: PASSED")


    # Test 13: Invalid port rejection

    try:

        Settings(
            _env_file=None,
            port=70000
        )

    except ValidationError:

        print("Invalid port rejection: PASSED")

    else:

        raise AssertionError("Invalid port accepted.")


    # Test 14: Invalid Top-K rejection

    try:

        Settings(
            _env_file=None,
            default_top_k=50
        )

    except ValidationError:

        print("Invalid Top-K rejection: PASSED")

    else:

        raise AssertionError("Invalid Top-K accepted.")


    # Test 15: Cross-field validation

    try:

        Settings(
            _env_file=None,
            default_top_k=10,
            maximum_top_k=5
        )

    except ValidationError:

        print("Cross-field validation: PASSED")

    else:

        raise AssertionError(
            "Invalid prediction limits accepted."
        )


    # Test 16: Invalid environment rejection

    try:

        Settings(
            _env_file=None,
            environment="invalid"
        )

    except ValidationError:

        print("Invalid environment rejection: PASSED")

    else:

        raise AssertionError(
            "Invalid environment accepted."
        )


    # Test 17: Research-only configuration protection

    try:

        Settings(
            _env_file=None,
            research_only=False
        )

    except ValidationError:

        print("Research-only protection: PASSED")

    else:

        raise AssertionError(
            "Research-only designation disabled."
        )


    # Test 18: Settings immutability

    try:

        settings.port = 9000

    except ValidationError:

        print("Settings immutability: PASSED")

    else:

        raise AssertionError(
            "Immutable settings were modified."
        )


# Test 19: Settings caching

get_settings.cache_clear()

first = get_settings()

second = get_settings()

assert first is second

get_settings.cache_clear()

print("Settings caching: PASSED")


# Display default application configuration

print("\nAPPLICATION CONFIGURATION")
print("-" * 60)

print("Application:", settings.app_name)
print("Version:", settings.app_version)
print("Environment:", settings.environment)
print("API prefix:", settings.api_v1_prefix)
print("Host:", settings.host)
print("Port:", settings.port)
print("Default Top-K:", settings.default_top_k)
print("Maximum Top-K:", settings.maximum_top_k)
print("Research only:", settings.research_only)
print("Project root:", PROJECT_ROOT)


print("\n" + "=" * 60)
print("ALL 19 BACKEND CONFIGURATION TESTS PASSED")
print("=" * 60)
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.main import create_app


print("=" * 60)
print("FASTAPI APPLICATION VERIFICATION")
print("=" * 60)


application = create_app()


# Test 1: Application instance

assert isinstance(application, FastAPI)

print("FastAPI application instance: PASSED")


# Test 2: Application metadata

assert application.title == "Smart Health Portal 2.0"

assert application.version == "0.1.0"

print("Application metadata: PASSED")


# Test 3: Initial readiness

assert application.state.ready is False

print("Initial readiness state: PASSED")


# Test 4: Application factory independence

second_application = create_app()

assert second_application is not application

print("Application factory independence: PASSED")


# Execute application startup lifecycle.

with TestClient(application) as client:


    # Test 5: Startup readiness

    assert application.state.ready is True

    print("Startup readiness: PASSED")


    # Test 6: ML engine initialization

    assert application.state.prediction_engine is not None

    print("ML inference initialization: PASSED")


    # Test 7: Frozen model identity

    engine = application.state.prediction_engine

    assert engine.loader.model_name == (
        "Logistic Regression (Ablated)"
    )

    assert engine.loader.model_version == "1.0.0"

    assert engine.class_count == 49

    print("Frozen model identity: PASSED")


    # Test 8: Root endpoint HTTP status

    response = client.get("/")

    assert response.status_code == 200

    print("Root endpoint HTTP status: PASSED")


    # Test 9: Root endpoint response

    payload = response.json()

    assert payload["application"] == application.title

    assert payload["version"] == application.version

    assert payload["status"] == "running"

    assert payload["api_prefix"] == "/api/v1"

    print("Root endpoint response: PASSED")


    # Test 10: Research-only designation

    assert payload["research_only"] is True

    print("Research-only designation: PASSED")


    # Test 11: Medical disclaimer

    assert "synthetic" in payload["disclaimer"].lower()

    assert "not medical diagnoses" in (
        payload["disclaimer"].lower()
    )

    print("Medical disclaimer: PASSED")


    # Test 12: Swagger documentation

    response = client.get("/docs")

    assert response.status_code == 200

    assert "swagger" in response.text.lower()

    print("Swagger documentation: PASSED")


    # Test 13: ReDoc documentation

    response = client.get("/redoc")

    assert response.status_code == 200

    assert "redoc" in response.text.lower()

    print("ReDoc documentation: PASSED")


    # Test 14: OpenAPI specification

    response = client.get("/openapi.json")

    assert response.status_code == 200

    specification = response.json()

    assert specification["info"]["title"] == (
        application.title
    )

    assert "/" in specification["paths"]

    print("OpenAPI specification: PASSED")


    # Test 15: Unknown endpoint handling

    response = client.get("/nonexistent-endpoint")

    assert response.status_code == 404

    print("Unknown endpoint handling: PASSED")


# Test 16: Shutdown readiness

assert application.state.ready is False

print("Shutdown readiness: PASSED")


# Test 17: Application state cleanup

assert application.state.prediction_engine is None

assert application.state.model_info is None

print("Application state cleanup: PASSED")


print("\n" + "=" * 60)
print("ALL 17 APPLICATION VERIFICATION TESTS PASSED")
print("=" * 60)
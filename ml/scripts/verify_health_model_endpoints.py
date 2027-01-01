from fastapi.testclient import TestClient

from backend.app.main import create_app

from backend.app.schemas.health import (
    HealthResponse
)

from backend.app.schemas.model import (
    ModelInfoResponse
)


print("=" * 60)
print("HEALTH AND MODEL ENDPOINT VERIFICATION")
print("=" * 60)


passed = 0


def check(name, condition):

    global passed

    assert condition, name

    passed += 1

    print(f"{name}: PASSED")


application = create_app()


with TestClient(application) as client:

    # -----------------------------------------
    # Health endpoint verification
    # -----------------------------------------

    health_response = client.get(
        "/api/v1/health"
    )

    # Test 1

    check(

        "Health endpoint HTTP status",

        health_response.status_code == 200

    )

    health = HealthResponse.model_validate(
        health_response.json()
    )

    # Test 2

    check(

        "Health response schema compatibility",

        isinstance(health, HealthResponse)

    )

    # Test 3

    check(

        "Backend readiness status",

        health.status == "healthy"

    )

    # Test 4

    check(

        "Application metadata",

        health.application
        == "Smart Health Portal 2.0"

        and health.version == "0.1.0"

    )

    # Test 5

    check(

        "Model availability",

        health.model_loaded is True

    )

    # Test 6

    check(

        "Model version",

        health.model_version == "1.0.0"

    )

    # Test 7

    check(

        "Research-only designation",

        health.research_only is True

    )

    # -----------------------------------------
    # Model information verification
    # -----------------------------------------

    model_response = client.get(
        "/api/v1/model/info"
    )

    # Test 8

    check(

        "Model endpoint HTTP status",

        model_response.status_code == 200

    )

    model = ModelInfoResponse.model_validate(
        model_response.json()
    )

    # Test 9

    check(

        "Model response schema compatibility",

        isinstance(model, ModelInfoResponse)

    )

    # Test 10

    check(

        "Frozen model identity",

        model.model_name
        == "Logistic Regression (Ablated)"

    )

    # Test 11

    check(

        "Frozen model version",

        model.model_version == "1.0.0"

    )

    # Test 12

    check(

        "Original feature count",

        model.original_features == 989

    )

    # Test 13

    check(

        "Retained feature count",

        model.retained_features == 974

    )

    # Test 14

    check(

        "Removed feature count",

        model.removed_features == 15

    )

    # Test 15

    check(

        "Disease class count",

        model.disease_classes == 49

    )

    # Test 16

    check(

        "Frozen temperature",

        model.temperature == 1.0

    )

    # Test 17

    check(

        "Artifact integrity status",

        model.integrity_verified is True

    )

    # Test 18

    check(

        "Model readiness status",

        model.status == "READY"

    )

    # Test 19

    actual_model_info = (

        application.state
        .prediction_engine
        .loader
        .get_model_info()

    )

    check(

        "Exact model metadata parity",

        model_response.json()
        == actual_model_info

    )

    # -----------------------------------------
    # Model reuse verification
    # -----------------------------------------

    engine_before = (
        application.state.prediction_engine
    )

    for _ in range(5):

        assert client.get(
            "/api/v1/health"
        ).status_code == 200

        assert client.get(
            "/api/v1/model/info"
        ).status_code == 200

    # Test 20

    check(

        "Inference engine reuse",

        application.state.prediction_engine
        is engine_before

    )

    # Test 21

    repeated_response = client.get(
        "/api/v1/model/info"
    )

    check(

        "Model metadata consistency",

        repeated_response.json()
        == model_response.json()

    )

    # -----------------------------------------
    # OpenAPI verification
    # -----------------------------------------

    specification = client.get(
        "/openapi.json"
    ).json()

    # Test 22

    check(

        "Health endpoint documentation",

        "/api/v1/health"
        in specification["paths"]

    )

    # Test 23

    check(

        "Model endpoint documentation",

        "/api/v1/model/info"
        in specification["paths"]

    )

    # Test 24

    schemas = specification[
        "components"
    ]["schemas"]

    check(

        "Response schema documentation",

        "HealthResponse" in schemas

        and "ModelInfoResponse" in schemas

    )

    # -----------------------------------------
    # Unavailable-state simulation
    # -----------------------------------------

    original_ready = application.state.ready

    try:

        application.state.ready = False

        unavailable_health = client.get(
            "/api/v1/health"
        )

        # Test 25

        check(

            "Unavailable health HTTP status",

            unavailable_health.status_code
            == 503

        )

        unavailable_payload = (
            HealthResponse.model_validate(
                unavailable_health.json()
            )
        )

        # Test 26

        check(

            "Unavailable health response",

            unavailable_payload.status
            == "unavailable"

            and unavailable_payload.model_loaded
            is False

            and unavailable_payload.model_version
            is None

        )

        unavailable_model = client.get(
            "/api/v1/model/info"
        )

        # Test 27

        check(

            "Unavailable model HTTP status",

            unavailable_model.status_code
            == 503

        )

        # Test 28

        check(

            "Unavailable model error response",

            unavailable_model.json()["detail"]
            == "ML inference engine is unavailable."

        )

    finally:

        application.state.ready = original_ready

    # Test 29

    check(

        "Readiness restoration",

        client.get(
            "/api/v1/health"
        ).status_code == 200

    )

    # -----------------------------------------
    # HTTP method verification
    # -----------------------------------------

    # Test 30

    check(

        "Unsupported HTTP method rejection",

        client.post(
            "/api/v1/health"
        ).status_code == 405

    )

    # Test 31

    check(

        "Unknown endpoint rejection",

        client.get(
            "/api/v1/unknown"
        ).status_code == 404

    )


# Test 32

check(

    "Application shutdown state",

    application.state.ready is False

    and application.state.prediction_engine
    is None

)


assert passed == 32


print("\n" + "=" * 60)

print(
    f"ALL {passed} HEALTH AND MODEL "
    "ENDPOINT TESTS PASSED"
)

print("=" * 60)
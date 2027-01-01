from copy import deepcopy
import hashlib

import numpy as np

from fastapi.testclient import TestClient

from backend.app.main import create_app

from backend.app.schemas.prediction import (
    PredictionResponse
)

from ml.inference.predictor import (
    get_prediction_engine,
    predict_patient
)

from ml.inference.model_loader import MODEL_PATH


print("=" * 65)
print("PREDICTION API ENDPOINT VERIFICATION")
print("=" * 65)


passed = 0


def check(name, condition):

    global passed

    assert condition, name

    passed += 1

    print(f"{name}: PASSED")


# ---------------------------------------------
# Synthetic test fixture
# ---------------------------------------------

patient = {

    "age": 25,

    "sex": "M",

    "evidences": {

        "E_91": True,

        "E_59": 5,

        "E_55": ["V_14", "V_15"]

    }

}


original_patient = deepcopy(patient)


# ---------------------------------------------
# Frozen artifact integrity
# ---------------------------------------------

hash_before = hashlib.sha256(

    MODEL_PATH.read_bytes()

).hexdigest()


application = create_app()


with TestClient(application) as client:

    # -----------------------------------------
    # Successful prediction response
    # -----------------------------------------

    response = client.post(

        "/api/v1/predict",

        json={**patient, "top_k": 5}

    )

    # Test 1

    check(
        "Prediction HTTP status",
        response.status_code == 200
    )

    result = PredictionResponse.model_validate(
        response.json()
    )

    # Test 2

    check(
        "Prediction response schema",
        isinstance(result, PredictionResponse)
    )

    # Test 3

    check(
        "Successful prediction status",
        result.status == "success"
    )

    # Test 4

    check(
        "Requested prediction count",
        len(result.predictions) == 5
    )

    # Test 5

    check(
        "Frozen model identity",
        result.model.name
        == "Logistic Regression (Ablated)"
    )

    # Test 6

    check(
        "Frozen model version",
        result.model.version == "1.0.0"
    )

    # Test 7

    check(
        "Model input dimensions",
        result.model.input_features == 974
    )

    # Test 8

    check(
        "Total model classes",
        result.model.total_classes == 49
    )

    # Test 9

    check(
        "Frozen model temperature",
        result.model.temperature == 1.0
    )

    # Test 10

    check(
        "Input evidence count",
        result.input_summary.evidence_count == 3
    )

    # -----------------------------------------
    # Probability verification
    # -----------------------------------------

    probabilities = np.array([

        item.model_probability

        for item in result.predictions

    ])

    # Test 11

    check(
        "Descending probability ordering",
        np.all(np.diff(probabilities) <= 0)
    )

    # Test 12

    check(
        "Valid probability bounds",
        np.all(probabilities >= 0)
        and np.all(probabilities <= 1)
    )

    # Test 13

    check(
        "Finite probabilities",
        np.all(np.isfinite(probabilities))
    )

    # Test 14

    check(
        "Sequential prediction ranks",
        [item.rank for item in result.predictions]
        == list(range(1, 6))
    )

    # Test 15

    check(
        "Unique predicted classes",
        len({
            item.class_id
            for item in result.predictions
        }) == 5
    )

    # Test 16

    check(
        "Returned probability mass",
        np.isclose(
            probabilities.sum(),
            result.prediction_summary
            .returned_probability_mass,
            rtol=0,
            atol=1e-12
        )
    )

    # Test 17

    check(
        "Complete probability mass accounting",
        np.isclose(

            result.prediction_summary
            .returned_probability_mass

            + result.prediction_summary
            .remaining_probability_mass,

            1.0,

            rtol=0,

            atol=1e-8

        )
    )

    # -----------------------------------------
    # Uncertainty and performance verification
    # -----------------------------------------

    # Test 18

    check(
        "Top-1 uncertainty consistency",
        np.isclose(
            result.uncertainty.top1_probability,
            probabilities[0],
            rtol=0,
            atol=1e-12
        )
    )

    # Test 19

    check(
        "Uncertainty evidence count",
        result.uncertainty.active_evidence_count == 3
    )

    # Test 20

    check(
        "Normalized entropy bounds",
        0 <= result.uncertainty.normalized_entropy <= 1
    )

    # Test 21

    check(
        "Confidence category validity",
        result.uncertainty.confidence_level
        in ["HIGH", "MODERATE", "LOW"]
    )

    # Test 22

    check(
        "Review flag consistency",
        result.uncertainty.requires_review
        == bool(result.uncertainty.review_reasons)
    )

    # Test 23

    check(
        "Inference performance metadata",
        result.performance.inference_time_ms >= 0
    )

    # Test 24

    check(
        "Research disclaimer preservation",
        "synthetic" in result.disclaimer.lower()
        and "not medical diagnoses"
        in result.disclaimer.lower()
    )

    # -----------------------------------------
    # Exact inference engine parity
    # -----------------------------------------

    direct_result = predict_patient(
        patient,
        top_k=5
    )

    api_payload = response.json()

    api_comparison = deepcopy(api_payload)

    direct_comparison = deepcopy(direct_result)

    # Execution time naturally differs.

    api_comparison.pop("performance")

    direct_comparison.pop("performance")

    # Test 25

    check(
        "Exact API and direct inference parity",
        api_comparison == direct_comparison
    )

    # Test 26

    check(
        "Cached inference engine reuse",
        application.state.prediction_engine
        is get_prediction_engine()
    )

    # -----------------------------------------
    # Top-K verification
    # -----------------------------------------

    default_response = client.post(
        "/api/v1/predict",
        json=patient
    )

    # Test 27

    check(
        "Default Top-K request",
        default_response.status_code == 200
        and len(
            default_response.json()["predictions"]
        ) == 5
    )

    custom_response = client.post(

        "/api/v1/predict",

        json={**patient, "top_k": 3}

    )

    # Test 28

    check(
        "Custom Top-K request",
        custom_response.status_code == 200
        and len(
            custom_response.json()["predictions"]
        ) == 3
    )

    # Test 29

    check(
        "Top-K ranking consistency",
        custom_response.json()["predictions"]
        == api_payload["predictions"][:3]
    )

    single_response = client.post(

        "/api/v1/predict",

        json={**patient, "top_k": 1}

    )

    # Test 30

    check(
        "Single prediction request",
        single_response.status_code == 200
        and len(
            single_response.json()["predictions"]
        ) == 1
    )

    full_response = client.post(

        "/api/v1/predict",

        json={**patient, "top_k": 49}

    )

    # Test 31

    check(
        "Full 49-class prediction request",
        full_response.status_code == 200
        and len(
            full_response.json()["predictions"]
        ) == 49
    )

    full_probabilities = [

        item["model_probability"]

        for item in full_response.json()["predictions"]

    ]

    # Test 32

    check(
        "Full probability distribution normalization",
        np.isclose(
            sum(full_probabilities),
            1.0,
            rtol=0,
            atol=1e-8
        )
    )

    # -----------------------------------------
    # Request normalization and repeatability
    # -----------------------------------------

    normalized_response = client.post(

        "/api/v1/predict",

        json={**patient, "sex": " m "}

    )

    # Test 33

    check(
        "Sex normalization compatibility",
        normalized_response.status_code == 200
        and normalized_response.json()["predictions"]
        == api_payload["predictions"]
    )

    repeated_response = client.post(

        "/api/v1/predict",

        json={**patient, "top_k": 5}

    )

    repeated_payload = repeated_response.json()

    repeated_payload.pop("performance")

    # Test 34

    check(
        "Repeated prediction determinism",
        repeated_payload == api_comparison
    )

    # Test 35

    check(
        "Original fixture unchanged",
        patient == original_patient
    )

    # -----------------------------------------
    # Invalid request verification
    # -----------------------------------------

    invalid_requests = [

        (
            "Negative age rejection",
            {**patient, "age": -1}
        ),

        (
            "Age above range rejection",
            {**patient, "age": 121}
        ),

        (
            "String age rejection",
            {**patient, "age": "25"}
        ),

        (
            "Boolean age rejection",
            {**patient, "age": True}
        ),

        (
            "Invalid sex rejection",
            {**patient, "sex": "X"}
        ),

        (
            "Empty evidence rejection",
            {**patient, "evidences": {}}
        ),

        (
            "Unknown evidence rejection",
            {
                **patient,
                "evidences": {"UNKNOWN": True}
            }
        ),

        (
            "Invalid binary evidence rejection",
            {
                **patient,
                "evidences": {"E_91": 5}
            }
        ),

        (
            "Invalid categorical evidence rejection",
            {
                **patient,
                "evidences": {"E_59": 99}
            }
        ),

        (
            "Invalid multiple-choice value rejection",
            {
                **patient,
                "evidences": {"E_55": ["UNKNOWN"]}
            }
        ),

        (
            "Invalid multiple-choice structure rejection",
            {
                **patient,
                "evidences": {"E_55": "V_14"}
            }
        ),

        (
            "All-negative binary evidence rejection",
            {
                **patient,
                "evidences": {"E_91": False}
            }
        ),

        (
            "Zero Top-K rejection",
            {**patient, "top_k": 0}
        ),

        (
            "Excessive Top-K rejection",
            {**patient, "top_k": 50}
        ),

        (
            "Decimal Top-K rejection",
            {**patient, "top_k": 2.5}
        ),

        (
            "Boolean Top-K rejection",
            {**patient, "top_k": True}
        ),

        (
            "Unexpected request field rejection",
            {**patient, "unknown_field": True}
        )

    ]

    # Tests 36-52

    for name, invalid_payload in invalid_requests:

        invalid_response = client.post(

            "/api/v1/predict",

            json=invalid_payload

        )

        check(

            name,

            invalid_response.status_code == 422

        )

    # Test 53

    missing_age = deepcopy(patient)

    del missing_age["age"]

    check(

        "Missing required field rejection",

        client.post(

            "/api/v1/predict",

            json=missing_age

        ).status_code == 422

    )

    # Test 54

    check(

        "Malformed JSON rejection",

        client.post(

            "/api/v1/predict",

            content="{invalid_json",

            headers={
                "Content-Type": "application/json"
            }

        ).status_code == 422

    )

    # -----------------------------------------
    # Configured Top-K limits
    # -----------------------------------------

    original_settings = application.state.settings

    try:

        application.state.settings = (
            original_settings.model_copy(
                update={
                    "default_top_k": 2,
                    "maximum_top_k": 3
                }
            )
        )

        configured_default = client.post(

            "/api/v1/predict",

            json=patient

        )

        # Test 55

        check(

            "Configured default Top-K enforcement",

            configured_default.status_code == 200

            and len(
                configured_default.json()["predictions"]
            ) == 2

        )

        # Test 56

        check(

            "Configured maximum Top-K enforcement",

            client.post(

                "/api/v1/predict",

                json={**patient, "top_k": 4}

            ).status_code == 422

        )

    finally:

        application.state.settings = original_settings

    # -----------------------------------------
    # Model unavailable simulation
    # -----------------------------------------

    original_ready = application.state.ready

    try:

        application.state.ready = False

        unavailable_response = client.post(

            "/api/v1/predict",

            json=patient

        )

        # Test 57

        check(

            "Unavailable inference engine handling",

            unavailable_response.status_code == 503

        )

    finally:

        application.state.ready = original_ready

    # Test 58

    check(

        "Prediction availability restoration",

        client.post(

            "/api/v1/predict",

            json=patient

        ).status_code == 200

    )

    # -----------------------------------------
    # Documentation and existing endpoints
    # -----------------------------------------

    specification = client.get(
        "/openapi.json"
    ).json()

    # Test 59

    check(

        "Prediction endpoint documentation",

        "post" in specification["paths"][
            "/api/v1/predict"
        ]

    )

    # Test 60

    schemas = specification["components"]["schemas"]

    check(

        "Prediction schema documentation",

        "PredictionRequest" in schemas

        and "PredictionResponse" in schemas

    )

    # Test 61

    check(

        "Unsupported HTTP method rejection",

        client.get(
            "/api/v1/predict"
        ).status_code == 405

    )

    # Test 62

    check(

        "Health endpoint regression",

        client.get(
            "/api/v1/health"
        ).status_code == 200

    )

    # Test 63

    check(

        "Model endpoint regression",

        client.get(
            "/api/v1/model/info"
        ).status_code == 200

    )

    # Test 64

    check(

        "Evidence endpoint regression",

        client.get(
            "/api/v1/evidences"
        ).status_code == 200

    )


# Test 65

check(

    "Application shutdown state",

    application.state.ready is False

    and application.state.prediction_engine is None

)


# ---------------------------------------------
# Final frozen model integrity
# ---------------------------------------------

hash_after = hashlib.sha256(

    MODEL_PATH.read_bytes()

).hexdigest()


# Test 66

check(

    "Frozen model artifact unchanged",

    hash_before == hash_after

)


assert passed == 66


print("\n" + "=" * 65)

print("PREDICTION API VERIFICATION SUMMARY")

print("=" * 65)

print("API and direct inference parity: PASSED")

print("Model classes verified: 49")

print("Model input features verified: 974")

print("Default and configured Top-K: PASSED")

print("Frozen model artifact integrity: PASSED")

print("Model retraining performed: NO")

print("Model modification performed: NO")

print("Independent test dataset accessed: NO")

print("\nFrozen model SHA-256:")

print(hash_after)

print("\n" + "=" * 65)

print(f"ALL {passed} PREDICTION ENDPOINT TESTS PASSED")

print("=" * 65)
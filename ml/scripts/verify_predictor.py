import json
import numpy as np

from ml.inference.predictor import (
    get_prediction_engine,
    predict_patient
)

from ml.inference.model_loader import (
    get_model_loader
)

from ml.inference.input_validator import (
    get_input_validator,
    InputValidationError
)

from ml.inference.evidence_encoder import (
    get_evidence_encoder
)


engine = get_prediction_engine()
loader = get_model_loader()
validator = get_input_validator()
encoder = get_evidence_encoder()


print("=" * 60)
print("PREDICTION ENGINE VERIFICATION")
print("=" * 60)


# Synthetic patient input

patient_input = {
    "age": 25,
    "sex": "M",
    "evidences": {
        "E_91": True,
        "E_59": 5,
        "E_55": ["V_14", "V_15"]
    }
}


result = predict_patient(
    patient_input,
    top_k=5
)


# Test 1: Successful prediction

assert result["status"] == "success"

print("Successful prediction: PASSED")


# Test 2: Default Top-K

default_result = predict_patient(
    patient_input
)

assert len(
    default_result["predictions"]
) == 5

print("Default Top-K: PASSED")


# Test 3: Custom Top-K

top3_result = predict_patient(
    patient_input,
    top_k=3
)

assert len(
    top3_result["predictions"]
) == 3

print("Custom Top-K: PASSED")


# Test 4: All disease classes

full_result = predict_patient(
    patient_input,
    top_k=49
)

assert len(
    full_result["predictions"]
) == 49

print("Full class prediction: PASSED")


# Test 5: Probability ordering

probabilities = [
    item["model_probability"]
    for item in full_result["predictions"]
]

assert all(
    probabilities[i] >= probabilities[i + 1]
    for i in range(len(probabilities) - 1)
)

print("Descending probability ordering: PASSED")


# Test 6: Probability normalization

assert np.isclose(
    sum(probabilities),
    1.0
)

print("Probability normalization: PASSED")


# Test 7: Probability bounds

assert all(
    0 <= value <= 1
    for value in probabilities
)

print("Probability bounds: PASSED")


# Test 8: Unique disease classes

class_ids = [
    item["class_id"]
    for item in full_result["predictions"]
]

assert len(set(class_ids)) == 49

print("Unique disease classes: PASSED")


# Test 9: Correct class decoding

for prediction in full_result["predictions"]:

    expected_name = loader.label_encoder.inverse_transform(
        [prediction["class_id"]]
    )[0]

    assert (
        prediction["condition"]
        == expected_name
    )

print("Disease class decoding: PASSED")


# Test 10: Correct prediction ranks

assert [
    item["rank"]
    for item in result["predictions"]
] == [1, 2, 3, 4, 5]

print("Prediction ranking: PASSED")


# Test 11: Frozen model probability parity

patient = validator.validate(
    patient_input
)

model_input = encoder.encode_for_model(
    patient
)

direct_probabilities = loader.model.predict_proba(
    model_input
)[0]

for prediction in full_result["predictions"]:

    class_index = np.flatnonzero(
        loader.class_labels
        == prediction["class_id"]
    )[0]

    assert np.isclose(
        prediction["model_probability"],
        direct_probabilities[class_index],
        rtol=0,
        atol=1e-12
    )

print("Frozen model probability parity: PASSED")


# Test 12: Top-K consistency

assert (
    result["predictions"]
    == full_result["predictions"][:5]
)

print("Top-K consistency: PASSED")


# Test 13: Maximum probability consistency

assert np.isclose(
    result["uncertainty"]["top1_probability"],
    result["predictions"][0]["model_probability"]
)

print("Maximum probability consistency: PASSED")
# Test 14: Uncertainty bounds

assert (
    0
    <= result["uncertainty"]["normalized_entropy"]
    <= 1
)

assert (
    0
    <= result["uncertainty"]["probability_margin"]
    <= 1
)

print("Uncertainty bounds: PASSED")


# Test 15: Evidence count

assert (
    result["input_summary"]["evidence_count"]
    == 3
)

assert (
    result["uncertainty"]["active_evidence_count"]
    == 3
)

print("Evidence count consistency: PASSED")

# Test 16: Model metadata

assert result["model"]["input_features"] == 974

assert result["model"]["total_classes"] == 49

assert result["model"]["temperature"] == 1.0

assert (
    result["model"]["version"]
    == loader.model_version
)

print("Model metadata: PASSED")


# Test 17: Probability mass consistency

summary = result["prediction_summary"]

assert np.isclose(
    summary["returned_probability_mass"],
    sum(
        item["model_probability"]
        for item in result["predictions"]
    )
)

assert np.isclose(
    summary["returned_probability_mass"]
    + summary["remaining_probability_mass"],
    1.0
)

print("Probability mass consistency: PASSED")


# Test 18: Inference performance measurement

assert (
    result["performance"]["inference_time_ms"]
    >= 0
)

print("Inference performance measurement: PASSED")


# Test 19: JSON compatibility

json.dumps(
    result,
    allow_nan=False
)

print("JSON serialization: PASSED")


# Test 20: Engine caching

assert (
    get_prediction_engine()
    is get_prediction_engine()
)

print("Prediction engine caching: PASSED")


# Test 21: Deterministic predictions

repeated_result = predict_patient(
    patient_input,
    top_k=5
)

assert (
    repeated_result["predictions"]
    == result["predictions"]
)

assert (
    repeated_result["uncertainty"]
    == result["uncertainty"]
)

print("Deterministic predictions: PASSED")


# Tests 22-26: Invalid Top-K rejection

invalid_top_k = [
    0,
    -1,
    50,
    2.5,
    True
]

for value in invalid_top_k:

    try:

        predict_patient(
            patient_input,
            top_k=value
        )

    except (ValueError, TypeError):

        print(
            f"Invalid Top-K ({value}): PASSED"
        )

    else:

        raise AssertionError(
            f"Invalid Top-K accepted: {value}"
        )


# Test 27: Invalid patient rejection

invalid_patient = {
    "age": -10,
    "sex": "M",
    "evidences": {
        "E_91": True
    }
}

try:

    predict_patient(
        invalid_patient
    )

except InputValidationError:

    print("Invalid patient rejection: PASSED")

else:

    raise AssertionError(
        "Invalid patient input was accepted."
    )


# Test 28: Medical disclaimer

assert "synthetic" in result["disclaimer"].lower()

assert "not medical diagnoses" in result[
    "disclaimer"
].lower()

print("Medical disclaimer: PASSED")


# Display example response

print("\nSYNTHETIC PATIENT PREDICTION")
print("-" * 60)

print(
    json.dumps(
        result,
        indent=4,
        allow_nan=False
    )
)


print("\n" + "=" * 60)
print("ALL 28 PREDICTION ENGINE TESTS PASSED")
print("=" * 60)
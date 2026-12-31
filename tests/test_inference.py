import copy
import json
import hashlib

import numpy as np
import pytest

from ml.inference.model_loader import (
    get_model_loader,
    MODEL_PATH
)

from ml.inference.input_validator import (
    get_input_validator,
    InputValidationError
)

from ml.inference.evidence_encoder import (
    get_evidence_encoder
)

from ml.inference.uncertainty import (
    UncertaintyAnalyzer
)

from ml.inference.predictor import (
    get_prediction_engine,
    predict_patient
)


# =========================================
# TEST FIXTURES
# =========================================

@pytest.fixture
def patient_input():

    return {
        "age": 25,
        "sex": "M",
        "evidences": {
            "E_91": True,
            "E_59": 5,
            "E_55": ["V_14", "V_15"]
        }
    }


@pytest.fixture(scope="session")
def loader():

    return get_model_loader()


@pytest.fixture(scope="session")
def validator():

    return get_input_validator()


@pytest.fixture(scope="session")
def encoder():

    return get_evidence_encoder()


@pytest.fixture(scope="session")
def engine():

    return get_prediction_engine()


# =========================================
# 1. MODEL INTEGRITY TESTS
# =========================================

def test_model_integrity(loader):

    actual_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    assert actual_hash == loader.config["model_sha256"]


def test_model_dimensions(loader):

    assert len(loader.original_feature_names) == 989

    assert len(loader.retained_feature_names) == 974

    assert len(loader.class_labels) == 49


def test_frozen_temperature(loader):

    assert loader.temperature == 1.0


def test_model_loader_caching():

    assert get_model_loader() is get_model_loader()


# =========================================
# 2. INPUT VALIDATION TESTS
# =========================================

def test_valid_patient(validator, patient_input):

    patient = validator.validate(patient_input)

    assert patient.age == 25

    assert patient.sex == "M"

    assert len(patient.evidences) == 3


@pytest.mark.parametrize(
    "invalid_age",
    [-1, 121, 25.5, True, "25"]
)
def test_invalid_age(
    validator,
    patient_input,
    invalid_age
):

    patient_input["age"] = invalid_age

    with pytest.raises(InputValidationError):

        validator.validate(patient_input)


def test_invalid_sex(validator, patient_input):

    patient_input["sex"] = "INVALID"

    with pytest.raises(InputValidationError):

        validator.validate(patient_input)


def test_unknown_evidence(validator, patient_input):

    patient_input["evidences"]["UNKNOWN"] = True

    with pytest.raises(InputValidationError):

        validator.validate(patient_input)


def test_empty_evidence(validator, patient_input):

    patient_input["evidences"] = {}

    with pytest.raises(InputValidationError):

        validator.validate(patient_input)


# =========================================
# 3. EVIDENCE ENCODING TESTS
# =========================================

def test_original_encoding(
    validator,
    encoder,
    patient_input
):

    patient = validator.validate(patient_input)

    vector = encoder.encode_original(patient)

    assert vector.shape == (989,)

    assert vector.dtype == np.uint8

    assert np.count_nonzero(vector) == 8


def test_model_ready_encoding(
    validator,
    encoder,
    patient_input
):

    patient = validator.validate(patient_input)

    vector = encoder.encode_for_model(patient)

    assert vector.shape == (1, 974)

    assert vector.dtype == np.float64

    assert np.isfinite(vector).all()


def test_feature_selection(
    validator,
    encoder,
    loader,
    patient_input
):

    patient = validator.validate(patient_input)

    original = encoder.encode_original(patient)

    retained = encoder.select_retained_features(
        original
    )

    assert np.array_equal(
        retained,
        original[loader.retained_indices]
    )


# =========================================
# 4. UNCERTAINTY TESTS
# =========================================

def test_concentrated_distribution():

    analyzer = UncertaintyAnalyzer()

    probabilities = np.zeros(49)

    probabilities[0] = 1.0

    result = analyzer.analyze(
        probabilities,
        active_evidence_count=10
    )

    assert result.confidence_level == "HIGH"

    assert np.isclose(
        result.normalized_entropy,
        0.0
    )

    assert result.requires_review is False


def test_uniform_distribution():

    analyzer = UncertaintyAnalyzer()

    probabilities = np.full(49, 1 / 49)

    result = analyzer.analyze(
        probabilities,
        active_evidence_count=10
    )

    assert result.confidence_level == "LOW"

    assert np.isclose(
        result.normalized_entropy,
        1.0
    )

    assert result.requires_review is True


def test_limited_evidence_review():

    analyzer = UncertaintyAnalyzer()

    probabilities = np.zeros(49)

    probabilities[0] = 1.0

    result = analyzer.analyze(
        probabilities,
        active_evidence_count=1
    )

    assert result.requires_review is True

    assert (
        "LIMITED_MEDICAL_EVIDENCE"
        in result.review_reasons
    )


# =========================================
# 5. END-TO-END PREDICTION TESTS
# =========================================

def test_successful_prediction(patient_input):

    result = predict_patient(patient_input)

    assert result["status"] == "success"

    assert len(result["predictions"]) == 5


@pytest.mark.parametrize("top_k", [1, 3, 5, 10, 49])
def test_top_k_predictions(patient_input, top_k):

    result = predict_patient(
        patient_input,
        top_k=top_k
    )

    assert len(result["predictions"]) == top_k


@pytest.mark.parametrize(
    "invalid_top_k",
    [0, -1, 50, 2.5, True]
)
def test_invalid_top_k(patient_input, invalid_top_k):

    with pytest.raises((ValueError, TypeError)):

        predict_patient(
            patient_input,
            top_k=invalid_top_k
        )


def test_probability_distribution(patient_input):

    result = predict_patient(
        patient_input,
        top_k=49
    )

    probabilities = [
        item["model_probability"]
        for item in result["predictions"]
    ]

    assert np.isclose(sum(probabilities), 1.0)

    assert all(
        0 <= probability <= 1
        for probability in probabilities
    )

    assert probabilities == sorted(
        probabilities,
        reverse=True
    )


def test_uncertainty_consistency(patient_input):

    result = predict_patient(patient_input)

    assert np.isclose(
        result["uncertainty"]["top1_probability"],
        result["predictions"][0]["model_probability"]
    )

    assert (
        result["uncertainty"]["active_evidence_count"]
        == result["input_summary"]["evidence_count"]
    )


def test_json_serialization(patient_input):

    result = predict_patient(patient_input)

    serialized = json.dumps(
        result,
        allow_nan=False
    )

    assert isinstance(serialized, str)


def test_deterministic_predictions(patient_input):

    first = predict_patient(patient_input)

    second = predict_patient(patient_input)

    assert first["predictions"] == second["predictions"]

    assert first["uncertainty"] == second["uncertainty"]


def test_input_not_modified(patient_input):

    original_input = copy.deepcopy(patient_input)

    predict_patient(patient_input)

    assert patient_input == original_input


def test_engine_caching():

    assert (
        get_prediction_engine()
        is get_prediction_engine()
    )


def test_medical_disclaimer(patient_input):

    result = predict_patient(patient_input)

    disclaimer = result["disclaimer"].lower()

    assert "synthetic" in disclaimer

    assert "not clinically validated" in disclaimer

    assert "not medical diagnoses" in disclaimer


def test_invalid_patient_end_to_end(patient_input):

    patient_input["age"] = -10

    with pytest.raises(InputValidationError):

        predict_patient(patient_input)


def test_model_unchanged_after_inference(
    loader,
    patient_input
):

    hash_before = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    predict_patient(patient_input)

    hash_after = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    assert hash_before == hash_after

    assert hash_after == loader.config["model_sha256"]
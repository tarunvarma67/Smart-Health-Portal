import numpy as np

from ml.inference.input_validator import (
    get_input_validator
)

from ml.inference.evidence_encoder import (
    get_evidence_encoder
)

from ml.inference.model_loader import (
    get_model_loader
)


validator = get_input_validator()
encoder = get_evidence_encoder()
loader = get_model_loader()


print("=" * 60)
print("PATIENT EVIDENCE ENCODER VERIFICATION")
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

patient = validator.validate(patient_input)

original_vector = encoder.encode_original(patient)

retained_vector = encoder.select_retained_features(
    original_vector
)

model_input = encoder.encode_for_model(patient)


# Test 1: Original feature dimensions

assert original_vector.shape == (989,)

print("Original feature dimensions: PASSED")


# Test 2: Original data type

assert original_vector.dtype == np.uint8

print("Original feature data type: PASSED")


# Test 3: Demographic encoding

mapping = encoder.feature_mapping

assert original_vector[mapping["AGE"]] == 25

assert original_vector[mapping["SEX_MALE"]] == 1

print("Demographic encoding: PASSED")


# Test 4: Binary evidence

assert original_vector[mapping["E_91"]] == 1

print("Binary evidence encoding: PASSED")


# Test 5: Categorical evidence

assert original_vector[
    mapping["E_59__RECORDED"]
] == 1

assert original_vector[
    mapping["E_59__5"]
] == 1

assert original_vector[
    mapping["E_59__0"]
] == 0

print("Categorical evidence encoding: PASSED")


# Test 6: Multi-choice evidence

assert original_vector[
    mapping["E_55__RECORDED"]
] == 1

assert original_vector[
    mapping["E_55__V_14"]
] == 1

assert original_vector[
    mapping["E_55__V_15"]
] == 1

assert original_vector[
    mapping["E_55__V_123"]
] == 0

print("Multi-choice evidence encoding: PASSED")


# Test 7: Nonzero feature count

assert np.count_nonzero(original_vector) == 8

print("Nonzero feature count: PASSED")


# Test 8: Retained feature dimensions

assert retained_vector.shape == (974,)

print("Retained feature dimensions: PASSED")


# Test 9: Frozen feature selection

assert np.array_equal(
    retained_vector,
    original_vector[loader.retained_indices]
)

print("Frozen feature selection: PASSED")


# Test 10: Model-ready dimensions

assert model_input.shape == (1, 974)

print("Model-ready dimensions: PASSED")


# Test 11: Dense input data type

assert isinstance(model_input, np.ndarray)

assert model_input.dtype == np.float64

print("Dense input compatibility: PASSED")


# Test 12: Female demographic encoding

female_input = {
    **patient_input,
    "sex": "F"
}

female_patient = validator.validate(female_input)

female_vector = encoder.encode_original(
    female_patient
)

assert female_vector[mapping["SEX_MALE"]] == 0

print("Female demographic encoding: PASSED")


# Test 13: Binary absence and unrecorded evidence

absence_input = {
    "age": 25,
    "sex": "M",
    "evidences": {
        "E_91": False,
        "E_59": 5
    }
}

absence_patient = validator.validate(absence_input)

absence_vector = encoder.encode_original(
    absence_patient
)

assert absence_vector[mapping["E_91"]] == 0

assert absence_vector[
    mapping["E_55__RECORDED"]
] == 0

assert absence_vector[
    mapping["E_55__V_123"]
] == 0

print("Absent and unrecorded evidence: PASSED")


# Test 14: Explicit categorical default

default_input = {
    "age": 25,
    "sex": "M",
    "evidences": {
        "E_59": 0
    }
}

default_patient = validator.validate(default_input)

default_vector = encoder.encode_original(
    default_patient
)

assert default_vector[
    mapping["E_59__RECORDED"]
] == 1

assert default_vector[
    mapping["E_59__0"]
] == 1

print("Explicit default value encoding: PASSED")


# Test 15: Model compatibility

probabilities = loader.model.predict_proba(
    model_input
)

assert probabilities.shape == (1, 49)

assert np.isfinite(probabilities).all()

assert np.all(probabilities >= 0)

assert np.all(probabilities <= 1)

assert np.allclose(
    probabilities.sum(axis=1),
    1.0
)

print("Model prediction compatibility: PASSED")


# Test 16: Encoder caching

assert get_evidence_encoder() is get_evidence_encoder()

print("Encoder caching: PASSED")


# Display encoding summary

print("\nENCODING SUMMARY")
print("-" * 50)

print("Original vector shape:", original_vector.shape)

print("Original vector dtype:", original_vector.dtype)

print("Retained vector shape:", retained_vector.shape)

print("Model input shape:", model_input.shape)

print("Model input dtype:", model_input.dtype)

print("\nNonzero original features:")

for feature, value in encoder.get_active_features(
    patient
).items():

    print(f"{feature}: {value}")


print("\n" + "=" * 60)
print("ALL 16 ENCODER TESTS PASSED")
print("=" * 60)
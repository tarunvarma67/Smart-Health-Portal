from copy import deepcopy

from pydantic import ValidationError

from backend.app.schemas.health import HealthResponse

from backend.app.schemas.model import ModelInfoResponse

from backend.app.schemas.evidence import (
    EvidenceOption,
    EvidenceDefinition,
    EvidenceListResponse
)

from backend.app.schemas.prediction import (
    PredictionRequest,
    PredictionResponse
)

from backend.app.schemas.error import (
    ErrorDetail,
    ErrorResponse
)

from ml.inference.predictor import (
    get_prediction_engine,
    predict_patient
)


print("=" * 60)
print("BACKEND SCHEMA VERIFICATION")
print("=" * 60)


passed = 0


def check(name, condition):

    global passed

    assert condition, name

    passed += 1

    print(f"{name}: PASSED")


def expect_rejection(name, schema, payload):

    try:

        schema.model_validate(payload)

    except ValidationError:

        check(name, True)

    else:

        raise AssertionError(
            f"{name}: Invalid data accepted."
        )


# ---------------------------------------------
# Synthetic patient fixture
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


# ---------------------------------------------
# Prediction request checks
# ---------------------------------------------

request = PredictionRequest.model_validate(
    patient
)


# Test 1

check(
    "Valid prediction request",
    request.age == 25
)


# Test 2

check(
    "Default Top-K handling",
    request.top_k is None
)


# Test 3

custom_request = PredictionRequest.model_validate(
    {**patient, "top_k": 3}
)

check(
    "Custom Top-K handling",
    custom_request.top_k == 3
)


# Test 4

normalized = PredictionRequest.model_validate(
    {**patient, "sex": " m "}
)

check(
    "Sex normalization",
    normalized.sex == "M"
)


# Test 5

check(
    "Binary evidence preservation",
    request.evidences["E_91"] is True
)


# Test 6

check(
    "Categorical evidence preservation",
    type(request.evidences["E_59"]) is int
    and request.evidences["E_59"] == 5
)


# Test 7

check(
    "Multiple-choice evidence preservation",
    request.evidences["E_55"] == [
        "V_14", "V_15"
    ]
)


# Tests 8-12

for invalid_age in [
    -1,
    121,
    "25",
    25.5,
    True
]:

    expect_rejection(

        f"Invalid age rejection ({invalid_age!r})",

        PredictionRequest,

        {**patient, "age": invalid_age}

    )


# Test 13

expect_rejection(

    "Invalid sex rejection",

    PredictionRequest,

    {**patient, "sex": "X"}

)


# Test 14

expect_rejection(

    "Empty evidence rejection",

    PredictionRequest,

    {**patient, "evidences": {}}

)


# Test 15

expect_rejection(

    "Invalid evidence value type",

    PredictionRequest,

    {**patient, "evidences": {"E_91": 1.5}}

)


# Test 16

expect_rejection(

    "Nested evidence object rejection",

    PredictionRequest,

    {**patient, "evidences": {"E_91": {"x": 1}}}

)


# Tests 17-21

for invalid_top_k in [
    0,
    50,
    "5",
    2.5,
    True
]:

    expect_rejection(

        f"Invalid Top-K rejection ({invalid_top_k!r})",

        PredictionRequest,

        {**patient, "top_k": invalid_top_k}

    )


# Test 22

expect_rejection(

    "Unexpected field rejection",

    PredictionRequest,

    {**patient, "unknown_field": "invalid"}

)


# Test 23

missing_age = deepcopy(patient)

del missing_age["age"]

expect_rejection(

    "Missing required field rejection",

    PredictionRequest,

    missing_age

)


# ---------------------------------------------
# Health response checks
# ---------------------------------------------

health = HealthResponse(

    status="healthy",

    application="Smart Health Portal 2.0",

    version="0.1.0",

    environment="development",

    model_loaded=True,

    model_version="1.0.0"

)


# Test 24

check(

    "Health response schema",

    health.status == "healthy"
    and health.model_loaded is True

)


# Test 25

expect_rejection(

    "Health research-only protection",

    HealthResponse,

    {
        **health.model_dump(),
        "research_only": False
    }

)


# ---------------------------------------------
# Frozen model metadata checks
# ---------------------------------------------

engine = get_prediction_engine()

raw_model_info = engine.loader.get_model_info()

model_info = ModelInfoResponse.model_validate(
    raw_model_info
)


# Test 26

check(

    "Actual frozen model metadata compatibility",

    model_info.model_name
    == "Logistic Regression (Ablated)"

)


# Test 27

check(

    "Model feature dimensions",

    model_info.original_features == 989

    and model_info.retained_features == 974

    and model_info.removed_features == 15

)


# Test 28

check(

    "Model class count and integrity",

    model_info.disease_classes == 49

    and model_info.integrity_verified is True

)


# ---------------------------------------------
# Medical evidence schema checks
# ---------------------------------------------

binary_evidence = EvidenceDefinition(

    evidence_id="E_91",

    name="Fever",

    question="Do you have a fever?",

    data_type="B",

    input_type="boolean",

    default_value=0

)


# Test 29

check(

    "Binary evidence definition",

    binary_evidence.data_type == "B"

    and binary_evidence.options == []

)


categorical_evidence = EvidenceDefinition(

    evidence_id="E_59",

    name="Pain onset speed",

    question="How quickly did the pain start?",

    data_type="C",

    input_type="single_choice",

    default_value=0,

    options=[

        EvidenceOption(
            value=0,
            label="0"
        ),

        EvidenceOption(
            value=5,
            label="5"
        )

    ]

)


# Test 30

check(

    "Categorical evidence definition",

    categorical_evidence.data_type == "C"

    and len(categorical_evidence.options) == 2

)


multiple_evidence = EvidenceDefinition(

    evidence_id="E_55",

    name="Pain location",

    question="Where is the pain located?",

    data_type="M",

    input_type="multiple_choice",

    default_value="V_123",

    options=[

        EvidenceOption(
            value="V_14",
            label="Right iliac wing"
        ),

        EvidenceOption(
            value="V_15",
            label="Left iliac wing"
        )

    ]

)


# Test 31

check(

    "Multiple-choice evidence definition",

    multiple_evidence.data_type == "M"

    and len(multiple_evidence.options) == 2

)


evidence_list = EvidenceListResponse(

    total_evidences=3,

    binary_evidences=1,

    categorical_evidences=1,

    multiple_choice_evidences=1,

    evidences=[

        binary_evidence,

        categorical_evidence,

        multiple_evidence

    ]

)


# Test 32

check(

    "Evidence list response",

    evidence_list.total_evidences == 3

    and len(evidence_list.evidences) == 3

)


# Test 33

expect_rejection(

    "Unsupported evidence type rejection",

    EvidenceDefinition,

    {
        **binary_evidence.model_dump(),
        "data_type": "UNKNOWN"
    }

)


# ---------------------------------------------
# Actual inference response checks
# ---------------------------------------------

raw_prediction = predict_patient(
    patient,
    top_k=5
)

prediction = PredictionResponse.model_validate(
    raw_prediction
)


# Test 34

check(

    "Actual ML prediction response compatibility",

    prediction.status == "success"

)


# Test 35

check(

    "Prediction list length",

    len(prediction.predictions) == 5

)


# Test 36

check(

    "Prediction model metadata",

    prediction.model.input_features == 974

    and prediction.model.total_classes == 49

)


# Test 37

check(

    "Uncertainty response compatibility",

    prediction.uncertainty.confidence_level
    in ["HIGH", "MODERATE", "LOW"]

)


# Test 38

check(

    "Prediction summary compatibility",

    prediction.prediction_summary
    .returned_predictions == 5

)


# Test 39

check(

    "Prediction performance compatibility",

    prediction.performance.inference_time_ms >= 0

)


# Test 40

check(

    "Medical disclaimer preservation",

    prediction.disclaimer
    == raw_prediction["disclaimer"]

)


# Test 41

check(

    "Prediction response JSON serialization",

    isinstance(
        prediction.model_dump_json(),
        str
    )

)


# Test 42

invalid_prediction = deepcopy(raw_prediction)

invalid_prediction["predictions"][0][
    "model_probability"
] = 1.5

expect_rejection(

    "Invalid probability rejection",

    PredictionResponse,

    invalid_prediction

)


# Test 43

invalid_prediction = deepcopy(raw_prediction)

invalid_prediction["predictions"][0][
    "model_probability"
] = float("nan")

expect_rejection(

    "NaN probability rejection",

    PredictionResponse,

    invalid_prediction

)


# Test 44

invalid_prediction = deepcopy(raw_prediction)

del invalid_prediction["disclaimer"]

expect_rejection(

    "Missing medical disclaimer rejection",

    PredictionResponse,

    invalid_prediction

)


# Test 45

full_prediction = PredictionResponse.model_validate(

    predict_patient(patient, top_k=49)

)

check(

    "Full 49-class response compatibility",

    len(full_prediction.predictions) == 49

)


# ---------------------------------------------
# Error response checks
# ---------------------------------------------

error = ErrorResponse(

    error_code="VALIDATION_ERROR",

    message="Request validation failed.",

    details=[

        ErrorDetail(

            field="age",

            message="Invalid age.",

            code="INVALID_AGE"

        )

    ]

)


# Test 46

check(

    "Standardized error response",

    error.status == "error"

    and len(error.details) == 1

)


# Test 47

check(

    "Error response JSON serialization",

    isinstance(error.model_dump_json(), str)

)


# Test 48

expect_rejection(

    "Invalid error status rejection",

    ErrorResponse,

    {
        **error.model_dump(),
        "status": "success"
    }

)


# ---------------------------------------------
# Final verification
# ---------------------------------------------

assert passed == 48

print("\n" + "=" * 60)

print(f"ALL {passed} BACKEND SCHEMA TESTS PASSED")

print("=" * 60)
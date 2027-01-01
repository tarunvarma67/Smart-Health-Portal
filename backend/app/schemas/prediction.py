from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    field_validator
)


# ---------------------------------------------
# Shared types
# ---------------------------------------------

Probability = Annotated[
    float,
    Field(
        ge=0.0,
        le=1.0,
        allow_inf_nan=False
    )
]


EvidenceValue = (
    StrictBool
    | StrictInt
    | StrictStr
    | list[StrictInt | StrictStr]
)


# ---------------------------------------------
# Prediction request
# ---------------------------------------------

class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    age: StrictInt = Field(
        ge=0,
        le=120,
        description="Patient age in completed years."
    )

    sex: Literal["M", "F"] = Field(
        description=(
            "Sex category supported by the "
            "DDXPlus model."
        )
    )

    evidences: dict[StrictStr, EvidenceValue] = Field(
        min_length=1,
        description="Structured DDXPlus medical evidence."
    )

    top_k: StrictInt | None = Field(
        default=None,
        ge=1,
        le=49,
        description=(
            "Number of predictions to return. "
            "Uses application default when omitted."
        )
    )

    @field_validator("sex", mode="before")
    @classmethod
    def normalize_sex(cls, value):

        if isinstance(value, str):

            return value.strip().upper()

        return value


# ---------------------------------------------
# Model metadata
# ---------------------------------------------

class PredictionModelInfo(BaseModel):

    model_config = ConfigDict(extra="forbid")

    name: str

    version: str

    temperature: float = Field(
        gt=0,
        allow_inf_nan=False
    )

    input_features: int = Field(gt=0)

    total_classes: int = Field(gt=0)


# ---------------------------------------------
# Input summary
# ---------------------------------------------

class PredictionInputSummary(BaseModel):

    model_config = ConfigDict(extra="forbid")

    evidence_count: int = Field(ge=1)


# ---------------------------------------------
# Individual disease prediction
# ---------------------------------------------

class DiseasePrediction(BaseModel):

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)

    class_id: int = Field(ge=0)

    condition: str

    model_probability: Probability

    model_probability_percent: float = Field(
        ge=0,
        le=100,
        allow_inf_nan=False
    )


# ---------------------------------------------
# Uncertainty assessment
# ---------------------------------------------

class UncertaintyResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    top1_probability: Probability

    top2_probability: Probability

    probability_margin: Probability

    entropy: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    normalized_entropy: Probability

    active_evidence_count: int = Field(ge=0)

    confidence_level: Literal[
        "HIGH",
        "MODERATE",
        "LOW"
    ]

    requires_review: bool

    review_reasons: list[
        Literal[
            "LOW_TOP1_PROBABILITY",
            "SMALL_PROBABILITY_MARGIN",
            "HIGH_PREDICTIVE_ENTROPY",
            "LIMITED_MEDICAL_EVIDENCE"
        ]
    ]


# ---------------------------------------------
# Prediction summary
# ---------------------------------------------

class PredictionSummary(BaseModel):

    model_config = ConfigDict(extra="forbid")

    returned_predictions: int = Field(
        ge=1,
        le=49
    )

    returned_probability_mass: float = Field(
        ge=0,
        le=1.00000001,
        allow_inf_nan=False
    )

    remaining_probability_mass: Probability


# ---------------------------------------------
# Performance metadata
# ---------------------------------------------

class PredictionPerformance(BaseModel):

    model_config = ConfigDict(extra="forbid")

    inference_time_ms: float = Field(
        ge=0,
        allow_inf_nan=False
    )


# ---------------------------------------------
# Complete prediction response
# ---------------------------------------------

class PredictionResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"]

    model: PredictionModelInfo

    input_summary: PredictionInputSummary

    predictions: list[DiseasePrediction] = Field(
        min_length=1,
        max_length=49
    )

    uncertainty: UncertaintyResponse

    prediction_summary: PredictionSummary

    performance: PredictionPerformance

    disclaimer: str = Field(min_length=1)
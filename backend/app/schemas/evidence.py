from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr
)


EvidenceValue = StrictStr | StrictInt


class EvidenceOption(BaseModel):

    model_config = ConfigDict(extra="forbid")

    value: EvidenceValue

    label: str


class EvidenceDefinition(BaseModel):

    model_config = ConfigDict(extra="forbid")

    evidence_id: str

    name: str

    question: str
    code_question: str | None = None

    is_antecedent: bool = False

    data_type: Literal["B", "C", "M"]

    input_type: Literal[
        "boolean",
        "single_choice",
        "multiple_choice"
    ]

    default_value: EvidenceValue | None = None

    options: list[EvidenceOption] = Field(
        default_factory=list
    )


class EvidenceListResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    total_evidences: int = Field(ge=0)

    binary_evidences: int = Field(ge=0)

    categorical_evidences: int = Field(ge=0)

    multiple_choice_evidences: int = Field(ge=0)

    evidences: list[EvidenceDefinition]
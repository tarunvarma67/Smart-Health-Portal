from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelInfoResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    model_name: str

    model_version: str

    original_features: int = Field(gt=0)

    retained_features: int = Field(gt=0)

    removed_features: int = Field(ge=0)

    disease_classes: int = Field(gt=0)

    temperature: float = Field(
        gt=0,
        allow_inf_nan=False
    )

    dataset: str

    purpose: str

    integrity_verified: bool

    status: Literal["READY"]
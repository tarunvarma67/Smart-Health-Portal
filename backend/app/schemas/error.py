from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ErrorDetail(BaseModel):

    model_config = ConfigDict(extra="forbid")

    field: str | None = None

    message: str

    code: str | None = None


class ErrorResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    status: Literal["error"] = "error"

    error_code: str

    message: str

    details: list[ErrorDetail] = Field(
        default_factory=list
    )
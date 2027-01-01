from typing import Literal

from pydantic import BaseModel, ConfigDict


class HealthResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    status: Literal["healthy", "unavailable"]

    application: str

    version: str

    environment: str

    model_loaded: bool

    model_version: str | None = None

    research_only: Literal[True] = True
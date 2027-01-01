from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):

    # -----------------------------------------
    # Application metadata
    # -----------------------------------------

    app_name: str = "Smart Health Portal 2.0"

    app_version: str = "0.1.0"

    app_description: str = (
        "A research-oriented healthcare AI platform "
        "for structured medical evidence processing "
        "and machine learning-based disease classification."
    )

    environment: Literal[
        "development",
        "testing",
        "production"
    ] = "development"

    debug: bool = False

    # -----------------------------------------
    # API configuration
    # -----------------------------------------

    api_v1_prefix: Literal["/api/v1"] = "/api/v1"

    docs_url: str = "/docs"

    redoc_url: str = "/redoc"

    openapi_url: str = "/openapi.json"

    # -----------------------------------------
    # Server configuration
    # -----------------------------------------

    host: str = "127.0.0.1"

    port: int = Field(
        default=8000,
        ge=1,
        le=65535
    )

    # -----------------------------------------
    # Prediction configuration
    # -----------------------------------------

    default_top_k: int = Field(
        default=5,
        ge=1,
        le=49
    )

    maximum_top_k: int = Field(
        default=49,
        ge=1,
        le=49
    )

    # -----------------------------------------
    # Research and safety information
    # -----------------------------------------

    research_only: Literal[True] = True

    medical_disclaimer: str = (
        "This application is a research prototype "
        "developed using synthetic DDXPlus data. "
        "Model probabilities are not clinical risk "
        "estimates. Confidence levels and review "
        "flags are experimental heuristics and "
        "are not clinically validated. Predictions "
        "are not medical diagnoses and must not "
        "be used for clinical decision-making."
    )

    # -----------------------------------------
    # Environment configuration
    # -----------------------------------------

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="SHP_",
        case_sensitive=False,
        extra="ignore",
        frozen=True
    )

    # -----------------------------------------
    # Cross-field validation
    # -----------------------------------------

    @model_validator(mode="after")
    def validate_prediction_settings(self):

        if self.default_top_k > self.maximum_top_k:

            raise ValueError(
                "default_top_k cannot exceed "
                "maximum_top_k."
            )

        return self


# ---------------------------------------------
# Cached application settings
# ---------------------------------------------

@lru_cache(maxsize=1)
def get_settings():

    return Settings()
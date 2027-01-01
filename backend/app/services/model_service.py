from fastapi import Request

from backend.app.schemas.health import HealthResponse
from backend.app.schemas.model import ModelInfoResponse


class ModelUnavailableError(RuntimeError):
    """Raised when the ML inference engine is unavailable."""

    pass


class ModelService:

    @staticmethod
    def is_ready(request: Request) -> bool:

        state = request.app.state

        return (
            getattr(state, "ready", False) is True
            and getattr(
                state,
                "prediction_engine",
                None
            ) is not None
            and getattr(
                state,
                "model_info",
                None
            ) is not None
        )

    @classmethod
    def get_health(
        cls,
        request: Request
    ) -> HealthResponse:

        settings = request.app.state.settings

        ready = cls.is_ready(request)

        model_version = None

        if ready:

            model_version = (
                request.app.state
                .prediction_engine
                .loader
                .model_version
            )

        return HealthResponse(

            status=(
                "healthy"
                if ready
                else "unavailable"
            ),

            application=settings.app_name,

            version=settings.app_version,

            environment=settings.environment,

            model_loaded=ready,

            model_version=model_version,

            research_only=settings.research_only

        )

    @classmethod
    def get_model_info(
        cls,
        request: Request
    ) -> ModelInfoResponse:

        if not cls.is_ready(request):

            raise ModelUnavailableError(
                "ML inference engine is unavailable."
            )

        model_info = request.app.state.model_info

        return ModelInfoResponse.model_validate(
            model_info
        )
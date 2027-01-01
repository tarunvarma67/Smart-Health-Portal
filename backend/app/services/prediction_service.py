from fastapi import Request

from backend.app.schemas.prediction import (
    PredictionRequest,
    PredictionResponse
)

from backend.app.services.model_service import (
    ModelService,
    ModelUnavailableError
)


class PredictionLimitError(ValueError):
    """Raised when Top-K exceeds the configured limit."""

    pass


class PredictionService:

    @staticmethod
    def predict(
        request: Request,
        payload: PredictionRequest
    ) -> PredictionResponse:

        # -------------------------------------
        # 1. Verify inference engine readiness
        # -------------------------------------

        if not ModelService.is_ready(request):

            raise ModelUnavailableError(
                "ML inference engine is unavailable."
            )

        settings = request.app.state.settings

        engine = request.app.state.prediction_engine

        # -------------------------------------
        # 2. Resolve Top-K configuration
        # -------------------------------------

        top_k = (

            payload.top_k

            if payload.top_k is not None

            else settings.default_top_k

        )

        maximum_top_k = min(

            settings.maximum_top_k,

            engine.class_count

        )

        if not 1 <= top_k <= maximum_top_k:

            raise PredictionLimitError(

                f"top_k must be between "
                f"1 and {maximum_top_k}."

            )

        # -------------------------------------
        # 3. Construct inference input
        # -------------------------------------

        patient_input = payload.model_dump(

            include={
                "age",
                "sex",
                "evidences"
            },

            mode="python"

        )

        # -------------------------------------
        # 4. Execute existing inference engine
        # -------------------------------------

        result = engine.predict(

            patient_input,

            top_k=top_k

        )

        # -------------------------------------
        # 5. Validate prediction response
        # -------------------------------------

        return PredictionResponse.model_validate(
            result
        )
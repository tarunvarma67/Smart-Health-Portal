from fastapi import (
    APIRouter,
    HTTPException,
    Request,
    status
)

from backend.app.schemas.prediction import (
    PredictionRequest,
    PredictionResponse
)

from backend.app.services.prediction_service import (
    PredictionService,
    PredictionLimitError
)

from backend.app.services.model_service import (
    ModelUnavailableError
)

from ml.inference.input_validator import (
    InputValidationError
)


router = APIRouter(

    tags=["Prediction"]

)


@router.post(

    "/predict",

    response_model=PredictionResponse,

    summary="Generate ML-based condition predictions",

    description=(

        "Processes structured DDXPlus medical evidence "
        "using the frozen machine learning inference engine. "

        "Returns ranked condition predictions, model "
        "probabilities, experimental uncertainty assessments "
        "and inference performance metadata. "

        "This endpoint is intended exclusively for research "
        "and educational purposes. Predictions are not "
        "medical diagnoses."

    ),

    responses={

        422: {

            "description": (
                "Invalid patient input or prediction limit."
            )

        },

        503: {

            "description": (
                "ML inference engine unavailable."
            )

        }

    }

)
def predict(
    payload: PredictionRequest,
    request: Request
) -> PredictionResponse:

    try:

        return PredictionService.predict(

            request=request,

            payload=payload

        )

    except ModelUnavailableError:

        raise HTTPException(

            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
            ),

            detail=(
                "ML inference engine is unavailable."
            )

        ) from None

    except PredictionLimitError as exc:

        raise HTTPException(

            status_code=(
                status.HTTP_422_UNPROCESSABLE_ENTITY
            ),

            detail=str(exc)

        ) from None

    except InputValidationError:

        raise HTTPException(

            status_code=(
                status.HTTP_422_UNPROCESSABLE_ENTITY
            ),

            detail=(

                "Patient evidence validation failed. "
                "Check the supported evidence definitions."

            )

        ) from None
from fastapi import (
    APIRouter,
    HTTPException,
    Request,
    status
)

from backend.app.schemas.model import (
    ModelInfoResponse
)

from backend.app.services.model_service import (
    ModelService,
    ModelUnavailableError
)


router = APIRouter(

    prefix="/model",

    tags=["Model"]

)


@router.get(

    "/info",

    response_model=ModelInfoResponse,

    summary="Retrieve frozen ML model information",

    description=(
        "Returns verified metadata about the "
        "frozen machine learning model, including "
        "its version, feature dimensions, class "
        "count and artifact integrity status."
    ),

    responses={

        503: {

            "description": (
                "ML inference engine unavailable."
            )

        }

    }

)
def get_model_info(
    request: Request
) -> ModelInfoResponse:

    try:

        return ModelService.get_model_info(
            request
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
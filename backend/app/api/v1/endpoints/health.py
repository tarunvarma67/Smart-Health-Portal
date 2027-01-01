from fastapi import (
    APIRouter,
    Request,
    Response,
    status
)

from backend.app.schemas.health import HealthResponse

from backend.app.services.model_service import (
    ModelService
)


router = APIRouter(
    tags=["Health"]
)


@router.get(

    "/health",

    response_model=HealthResponse,

    summary="Check backend health and readiness",

    description=(
        "Returns the current backend readiness "
        "and ML inference engine availability."
    ),

    responses={

        503: {

            "model": HealthResponse,

            "description": (
                "ML inference engine unavailable."
            )

        }

    }

)
def get_health(
    request: Request,
    response: Response
) -> HealthResponse:

    health = ModelService.get_health(
        request
    )

    if health.status == "unavailable":

        response.status_code = (
            status.HTTP_503_SERVICE_UNAVAILABLE
        )

    return health
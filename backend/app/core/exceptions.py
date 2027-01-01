import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from starlette.exceptions import (
    HTTPException as StarletteHTTPException
)

from backend.app.schemas.error import (
    ErrorDetail,
    ErrorResponse
)

from backend.app.services.model_service import (
    ModelUnavailableError
)

from backend.app.services.prediction_service import (
    PredictionLimitError
)

from ml.inference.input_validator import (
    InputValidationError
)


logger = logging.getLogger(__name__)


# ---------------------------------------------
# Standardized error response builder
# ---------------------------------------------

def build_error_response(
    status_code: int,
    error_code: str,
    message: str,
    details: list[ErrorDetail] | None = None,
    headers: dict[str, str] | None = None
) -> JSONResponse:

    payload = ErrorResponse(
        error_code=error_code,
        message=message,
        details=details if details is not None else []
    )

    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(mode="json"),
        headers=headers
    )


# ---------------------------------------------
# Request validation exception handler
# ---------------------------------------------

async def request_validation_handler(
    request: Request,
    exc: RequestValidationError
) -> JSONResponse:

    details = []

    allowed_fields = {
        "age",
        "sex",
        "evidences",
        "top_k"
    }

    for error in exc.errors():

        location = error.get("loc", ())

        field = None

        if (
            len(location) >= 2
            and location[0] == "body"
            and location[1] in allowed_fields
        ):
            field = location[1]

        error_type = error.get(
            "type",
            "validation_error"
        )

        if error_type == "missing":
            message = "Required field is missing."

        elif error_type == "extra_forbidden":
            message = "Unexpected field provided."

        elif error_type == "json_invalid":
            message = "Invalid JSON request body."

        else:
            message = "Invalid field value."

        details.append(
            ErrorDetail(
                field=field,
                message=message,
                code=error_type
            )
        )

    return build_error_response(
        status_code=422,
        error_code="REQUEST_VALIDATION_ERROR",
        message="Request validation failed.",
        details=details
    )


# ---------------------------------------------
# Patient evidence validation handler
# ---------------------------------------------

async def patient_validation_handler(
    request: Request,
    exc: InputValidationError
) -> JSONResponse:

    return build_error_response(
        status_code=422,
        error_code="PATIENT_VALIDATION_ERROR",
        message=(
            "Patient evidence validation failed. "
            "Check the supported evidence definitions."
        )
    )


# ---------------------------------------------
# Prediction limit exception handler
# ---------------------------------------------

async def prediction_limit_handler(
    request: Request,
    exc: PredictionLimitError
) -> JSONResponse:

    return build_error_response(
        status_code=422,
        error_code="PREDICTION_LIMIT_ERROR",
        message=(
            "Requested prediction count exceeds "
            "the configured limits."
        ),
        details=[
            ErrorDetail(
                field="top_k",
                message=(
                    "Select a prediction count "
                    "within the configured range."
                ),
                code="invalid_prediction_limit"
            )
        ]
    )


# ---------------------------------------------
# Model unavailable exception handler
# ---------------------------------------------

async def model_unavailable_handler(
    request: Request,
    exc: ModelUnavailableError
) -> JSONResponse:

    return build_error_response(
        status_code=503,
        error_code="MODEL_UNAVAILABLE",
        message="ML inference engine is unavailable."
    )


# ---------------------------------------------
# Standard HTTP exception handler
# ---------------------------------------------

async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException
) -> JSONResponse:

    error_mapping = {

        400: (
            "BAD_REQUEST",
            "The request could not be processed."
        ),

        404: (
            "NOT_FOUND",
            "The requested endpoint was not found."
        ),

        405: (
            "METHOD_NOT_ALLOWED",
            "The HTTP method is not supported."
        ),

        422: (
            "UNPROCESSABLE_ENTITY",
            "The request could not be validated."
        ),

        503: (
            "SERVICE_UNAVAILABLE",
            "The requested service is unavailable."
        )

    }

    error_code, message = error_mapping.get(
        exc.status_code,
        (
            "HTTP_ERROR",
            "The request could not be completed."
        )
    )

    return build_error_response(
        status_code=exc.status_code,
        error_code=error_code,
        message=message,
        headers=exc.headers
    )


# ---------------------------------------------
# Unexpected internal exception handler
# ---------------------------------------------

async def internal_exception_handler(
    request: Request,
    exc: Exception
) -> JSONResponse:

    logger.error(
        "Unhandled backend exception. Type: %s",
        type(exc).__name__
    )

    return build_error_response(
        status_code=500,
        error_code="INTERNAL_SERVER_ERROR",
        message=(
            "An unexpected server error occurred. "
            "Please try again later."
        )
    )


# ---------------------------------------------
# Register all exception handlers
# ---------------------------------------------

def register_exception_handlers(
    app: FastAPI
) -> None:

    app.add_exception_handler(
        RequestValidationError,
        request_validation_handler
    )

    app.add_exception_handler(
        InputValidationError,
        patient_validation_handler
    )

    app.add_exception_handler(
        PredictionLimitError,
        prediction_limit_handler
    )

    app.add_exception_handler(
        ModelUnavailableError,
        model_unavailable_handler
    )

    app.add_exception_handler(
        StarletteHTTPException,
        http_exception_handler
    )

    app.add_exception_handler(
        Exception,
        internal_exception_handler
    )
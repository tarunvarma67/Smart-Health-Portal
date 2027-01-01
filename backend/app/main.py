import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.core.config import get_settings
from backend.app.api.router import api_router
from backend.app.core.exceptions import (
    register_exception_handlers
)

from ml.inference.predictor import get_prediction_engine


# ---------------------------------------------
# Application logger
# ---------------------------------------------

logger = logging.getLogger("uvicorn.error")


# ---------------------------------------------
# Application lifecycle
# ---------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    settings = app.state.settings

    app.state.ready = False

    logger.info("=" * 60)
    logger.info("Starting %s", settings.app_name)
    logger.info("Application version: %s", settings.app_version)
    logger.info("Environment: %s", settings.environment)
    logger.info("Initializing ML inference engine...")

    try:

        prediction_engine = get_prediction_engine()

        model_info = prediction_engine.loader.get_model_info()

        app.state.prediction_engine = prediction_engine
        app.state.model_info = model_info
        app.state.ready = True

        logger.info("ML inference engine initialized successfully.")
        logger.info(
            "Model: %s",
            prediction_engine.loader.model_name
        )
        logger.info(
            "Model version: %s",
            prediction_engine.loader.model_version
        )
        logger.info(
            "Disease classes: %s",
            prediction_engine.class_count
        )
        logger.info("Backend initialization completed.")
        logger.info("=" * 60)

    except Exception:

        app.state.ready = False

        logger.exception(
            "Backend initialization failed."
        )

        raise

    try:

        yield

    finally:

        app.state.ready = False

        app.state.prediction_engine = None
        app.state.model_info = None

        logger.info(
            "Smart Health Portal backend shutting down."
        )


# ---------------------------------------------
# Application factory
# ---------------------------------------------

def create_app() -> FastAPI:

    settings = get_settings()

    application = FastAPI(

        title=settings.app_name,

        version=settings.app_version,

        description=(
            settings.app_description
            + "\n\n"
            + settings.medical_disclaimer
        ),

        debug=settings.debug,

        docs_url=settings.docs_url,

        redoc_url=settings.redoc_url,

        openapi_url=settings.openapi_url,

        lifespan=lifespan

    )

    # -----------------------------------------
    # Application state
    # -----------------------------------------

    application.state.settings = settings

    application.state.ready = False

    application.state.prediction_engine = None

    application.state.model_info = None

    register_exception_handlers(application)

    # -----------------------------------------
    # Register versioned API router
    # -----------------------------------------

    application.include_router(
        api_router,
        prefix=settings.api_v1_prefix
    )

    # -----------------------------------------
    # Root endpoint
    # -----------------------------------------

    @application.get(
        "/",
        tags=["Application"],
        summary="Application information"
    )
    def root():

        return {

            "application": settings.app_name,

            "version": settings.app_version,

            "status": (
                "running"
                if application.state.ready
                else "initializing"
            ),

            "environment": settings.environment,

            "api_version": "v1",

            "api_prefix": settings.api_v1_prefix,

            "documentation": {

                "swagger": settings.docs_url,

                "redoc": settings.redoc_url,

                "openapi": settings.openapi_url

            },

            "research_only": settings.research_only,

            "disclaimer": settings.medical_disclaimer

        }

    return application


# ---------------------------------------------
# ASGI application entry point
# ---------------------------------------------

app = create_app()
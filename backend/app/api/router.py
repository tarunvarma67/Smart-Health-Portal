from fastapi import APIRouter

from backend.app.api.v1.endpoints import (
    health,
    model,
    evidences,
    prediction
)


api_router = APIRouter()


# Health endpoint

api_router.include_router(
    health.router
)


# Model information endpoint

api_router.include_router(
    model.router
)


# Medical evidence endpoint

api_router.include_router(
    evidences.router
)


# Prediction endpoint

api_router.include_router(
    prediction.router
)
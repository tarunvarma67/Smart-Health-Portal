from fastapi import APIRouter

from backend.app.schemas.evidence import (
    EvidenceListResponse
)

from backend.app.services.evidence_service import (
    get_evidence_service
)


router = APIRouter(

    tags=["Medical Evidence"]

)


@router.get(

    "/evidences",

    response_model=EvidenceListResponse,

    summary="Retrieve supported medical evidence definitions",

    description=(
        "Returns the DDXPlus medical evidence catalogue, "
        "including evidence identifiers, English questions, "
        "related question identifiers, antecedent indicators, "
        "input types, dataset defaults and selectable options. "
        "Intended for research questionnaire development. "
        "Dataset defaults must not be treated as recorded "
        "patient evidence."
    )

)
def get_evidences() -> EvidenceListResponse:

    service = get_evidence_service()

    return service.get_evidences()
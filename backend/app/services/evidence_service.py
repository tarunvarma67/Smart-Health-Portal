from collections import Counter
from functools import lru_cache

from backend.app.schemas.evidence import (
    EvidenceOption,
    EvidenceDefinition,
    EvidenceListResponse
)

from ml.inference.input_validator import (
    get_input_validator
)


class EvidenceService:

    INPUT_TYPE_MAPPING = {
        "B": "boolean",
        "C": "single_choice",
        "M": "multiple_choice"
    }

    def __init__(self):

        self.validator = get_input_validator()

        self.metadata = (
            self.validator.evidence_metadata
        )

        self._response = self._build_response()

    # -----------------------------------------
    # Option label resolution
    # -----------------------------------------

    @staticmethod
    def _resolve_option_label(
        value,
        value_meaning
    ) -> str:

        meaning = value_meaning.get(
            str(value),
            {}
        )

        if isinstance(meaning, dict):

            english_label = meaning.get("en")

            if (
                isinstance(english_label, str)
                and english_label.strip()
            ):

                return english_label

        return str(value)

    # -----------------------------------------
    # Transform individual evidence definition
    # -----------------------------------------

    def _transform_evidence(
        self,
        evidence_id,
        definition
    ) -> EvidenceDefinition:

        data_type = definition["data_type"]

        if data_type not in self.INPUT_TYPE_MAPPING:

            raise ValueError(
                f"Unsupported evidence type: {data_type}"
            )

        possible_values = definition[
            "possible-values"
        ]

        value_meaning = definition[
            "value_meaning"
        ]

        options = [

            EvidenceOption(

                value=value,

                label=self._resolve_option_label(
                    value,
                    value_meaning
                )

            )

            for value in possible_values

        ]

        return EvidenceDefinition(

            evidence_id=evidence_id,

            name=definition["name"],

            question=definition["question_en"],

            code_question=definition["code_question"],

            is_antecedent=definition["is_antecedent"],

            data_type=data_type,

            input_type=self.INPUT_TYPE_MAPPING[
                data_type
            ],

            default_value=definition["default_value"],

            options=options

        )

    # -----------------------------------------
    # Build complete metadata response
    # -----------------------------------------

    def _build_response(self) -> EvidenceListResponse:

        evidences = [

            self._transform_evidence(
                evidence_id,
                definition
            )

            for evidence_id, definition
            in self.metadata.items()

        ]

        counts = Counter(

            evidence.data_type

            for evidence in evidences

        )

        return EvidenceListResponse(

            total_evidences=len(evidences),

            binary_evidences=counts["B"],

            categorical_evidences=counts["C"],

            multiple_choice_evidences=counts["M"],

            evidences=evidences

        )

    # -----------------------------------------
    # Retrieve complete evidence metadata
    # -----------------------------------------

    def get_evidences(self) -> EvidenceListResponse:

        return self._response.model_copy(
            deep=True
        )


# ---------------------------------------------
# Cached evidence service
# ---------------------------------------------

@lru_cache(maxsize=1)
def get_evidence_service() -> EvidenceService:

    return EvidenceService()
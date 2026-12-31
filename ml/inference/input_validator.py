from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass
import json


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVIDENCE_PATH = (
    PROJECT_ROOT / "data" / "raw" / "release_evidences.json"
)


class InputValidationError(ValueError):
    """Raised when patient input is invalid."""

    def __init__(self, errors):
        self.errors = errors
        super().__init__("; ".join(errors))


@dataclass
class ValidatedPatient:
    age: int
    sex: str
    evidences: dict


class PatientInputValidator:

    def __init__(self):

        if not EVIDENCE_PATH.exists():
            raise FileNotFoundError(
                f"Evidence metadata not found: {EVIDENCE_PATH}"
            )

        with open(EVIDENCE_PATH, "r", encoding="utf-8") as file:
            self.evidence_metadata = json.load(file)

    def validate(self, patient):

        errors = []

        if not isinstance(patient, dict):
            raise InputValidationError([
                "Patient input must be a dictionary."
            ])

        # -----------------------------------------
        # 1. Validate required fields
        # -----------------------------------------

        required_fields = {"age", "sex", "evidences"}

        missing_fields = required_fields - patient.keys()
        unknown_fields = patient.keys() - required_fields

        for field in sorted(missing_fields):
            errors.append(f"Missing required field: {field}")

        for field in sorted(unknown_fields):
            errors.append(f"Unknown input field: {field}")

        if errors:
            raise InputValidationError(errors)

        age = patient["age"]
        sex = patient["sex"]
        evidences = patient["evidences"]

        # -----------------------------------------
        # 2. Validate age
        # -----------------------------------------

        if type(age) is not int:

            errors.append(
                "Age must be an integer."
            )

        elif not 0 <= age <= 120:

            errors.append(
                "Age must be between 0 and 120."
            )

        # -----------------------------------------
        # 3. Validate sex
        # -----------------------------------------

        if not isinstance(sex, str):

            errors.append(
                "Sex must be a string."
            )

        else:

            sex = sex.strip().upper()

            if sex not in {"M", "F"}:

                errors.append(
                    "Sex must be M or F."
                )

        # -----------------------------------------
        # 4. Validate evidence structure
        # -----------------------------------------

        if not isinstance(evidences, dict):

            errors.append(
                "Evidences must be a dictionary."
            )

        if errors:
            raise InputValidationError(errors)

        normalized_evidences = {}

        # -----------------------------------------
        # 5. Validate individual evidences
        # -----------------------------------------

        for evidence_id, value in evidences.items():

            if not isinstance(evidence_id, str):

                errors.append(
                    "Evidence IDs must be strings."
                )

                continue

            if evidence_id not in self.evidence_metadata:

                errors.append(
                    f"Unknown evidence ID: {evidence_id}"
                )

                continue

            metadata = self.evidence_metadata[evidence_id]

            data_type = metadata["data_type"]

            allowed_values = {
                str(item)
                for item in metadata.get(
                    "possible-values", []
                )
            }

            # Binary evidence

            if data_type == "B":

                if type(value) is bool:

                    is_present = value

                elif type(value) is int and value in (0, 1):

                    is_present = bool(value)

                else:

                    errors.append(
                        f"{evidence_id}: Invalid binary value."
                    )

                    continue

                if is_present:

                    normalized_evidences[evidence_id] = [1]

            # Categorical evidence

            elif data_type == "C":

                if type(value) not in (str, int):

                    errors.append(
                        f"{evidence_id}: Expected one categorical value."
                    )

                    continue

                normalized_value = str(value)

                if normalized_value not in allowed_values:

                    errors.append(
                        f"{evidence_id}: Invalid value {value}."
                    )

                    continue

                normalized_evidences[evidence_id] = [
                    normalized_value
                ]

            # Multi-choice evidence

            elif data_type == "M":

                if not isinstance(value, list) or not value:

                    errors.append(
                        f"{evidence_id}: Expected a non-empty list."
                    )

                    continue

                valid_values = []
                invalid_found = False

                for item in value:

                    if type(item) not in (str, int):

                        errors.append(
                            f"{evidence_id}: Invalid value type."
                        )

                        invalid_found = True
                        continue

                    normalized_value = str(item)

                    if normalized_value not in allowed_values:

                        errors.append(
                            f"{evidence_id}: Invalid value {item}."
                        )

                        invalid_found = True
                        continue

                    if normalized_value not in valid_values:

                        valid_values.append(normalized_value)

                if not invalid_found:

                    normalized_evidences[evidence_id] = valid_values

            else:

                errors.append(
                    f"{evidence_id}: Unsupported evidence type."
                )

        # -----------------------------------------
        # 6. Final validation
        # -----------------------------------------

        if not normalized_evidences:

            errors.append(
                "At least one encodable evidence is required."
            )

        if errors:

            raise InputValidationError(errors)

        return ValidatedPatient(
            age=age,
            sex=sex,
            evidences=normalized_evidences
        )


@lru_cache(maxsize=1)
def get_input_validator():

    return PatientInputValidator()
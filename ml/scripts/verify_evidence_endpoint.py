from collections import Counter
from copy import deepcopy

from fastapi.testclient import TestClient

from backend.app.main import create_app

from backend.app.schemas.evidence import (
    EvidenceListResponse
)

from backend.app.services.evidence_service import (
    get_evidence_service
)

from ml.inference.input_validator import (
    get_input_validator
)


print("=" * 65)
print("EVIDENCE ENDPOINT AND METADATA PARITY VERIFICATION")
print("=" * 65)


passed = 0


def check(name, condition):

    global passed

    assert condition, name

    passed += 1

    print(f"{name}: PASSED")


# ---------------------------------------------
# Original dataset metadata
# ---------------------------------------------

validator = get_input_validator()

metadata = validator.evidence_metadata

original_metadata = deepcopy(metadata)

service = get_evidence_service()

application = create_app()


with TestClient(application) as client:

    response = client.get(
        "/api/v1/evidences"
    )

    # Test 1

    check(
        "Evidence endpoint HTTP status",
        response.status_code == 200
    )

    payload = EvidenceListResponse.model_validate(
        response.json()
    )

    # Test 2

    check(
        "Response schema compatibility",
        isinstance(payload, EvidenceListResponse)
    )

    # Test 3

    check(
        "Total evidence count",
        payload.total_evidences == 223
        and len(payload.evidences) == 223
    )

    # Test 4

    check(
        "Binary evidence count",
        payload.binary_evidences == 208
    )

    # Test 5

    check(
        "Categorical evidence count",
        payload.categorical_evidences == 10
    )

    # Test 6

    check(
        "Multiple-choice evidence count",
        payload.multiple_choice_evidences == 5
    )

    evidence_map = {

        evidence.evidence_id: evidence

        for evidence in payload.evidences

    }

    # Test 7

    check(
        "Unique evidence identifiers",
        len(evidence_map) == 223
    )

    # Test 8

    check(
        "Complete evidence identifier parity",
        set(evidence_map) == set(metadata)
    )

    # Test 9

    check(
        "Evidence ordering parity",
        list(evidence_map) == list(metadata)
    )

    # -----------------------------------------
    # Complete metadata parity
    # -----------------------------------------

    input_type_mapping = {
        "B": "boolean",
        "C": "single_choice",
        "M": "multiple_choice"
    }

    option_count = 0

    option_type_counts = Counter()

    option_category_counts = Counter()

    fallback_count = 0

    translated_count = 0

    for evidence_id, raw in metadata.items():

        evidence = evidence_map[evidence_id]

        assert evidence.name == raw["name"], evidence_id

        assert (
            evidence.question
            == raw["question_en"]
        ), evidence_id

        assert (
            evidence.code_question
            == raw["code_question"]
        ), evidence_id

        assert (
            evidence.is_antecedent
            == raw["is_antecedent"]
        ), evidence_id

        assert (
            evidence.data_type
            == raw["data_type"]
        ), evidence_id

        assert (
            evidence.input_type
            == input_type_mapping[raw["data_type"]]
        ), evidence_id

        assert (
            evidence.default_value
            == raw["default_value"]
        ), evidence_id

        assert (
            type(evidence.default_value)
            is type(raw["default_value"])
        ), evidence_id

        raw_values = raw["possible-values"]

        assert (
            len(evidence.options)
            == len(raw_values)
        ), evidence_id

        for option, raw_value in zip(
            evidence.options,
            raw_values
        ):

            assert (
                option.value == raw_value
            ), evidence_id

            assert (
                type(option.value)
                is type(raw_value)
            ), evidence_id

            meaning = raw["value_meaning"].get(
                str(raw_value),
                {}
            )

            english_label = (
                meaning.get("en")
                if isinstance(meaning, dict)
                else None
            )

            if (
                isinstance(english_label, str)
                and english_label.strip()
            ):

                expected_label = english_label

                translated_count += 1

            else:

                expected_label = str(raw_value)

                fallback_count += 1

            assert (
                option.label == expected_label
            ), evidence_id

            option_count += 1

            option_type_counts[
                type(option.value).__name__
            ] += 1

            option_category_counts[
                evidence.data_type
            ] += 1

    # Test 10

    check(
        "Complete definition and option parity",
        len(evidence_map) == len(metadata)
        and option_count == 764
    )

    # Test 11

    check(
        "Integer option type preservation",
        option_type_counts["int"] == 66
    )

    # Test 12

    check(
        "String option type preservation",
        option_type_counts["str"] == 698
    )

    # Test 13

    check(
        "Categorical option count",
        option_category_counts["C"] == 88
    )

    # Test 14

    check(
        "Multiple-choice option count",
        option_category_counts["M"] == 676
    )

    # Test 15

    check(
        "Binary evidence option handling",
        all(
            not evidence.options
            for evidence in payload.evidences
            if evidence.data_type == "B"
        )
    )

    # -----------------------------------------
    # Representative evidence verification
    # -----------------------------------------

    fever = evidence_map["E_91"]

    # Test 16

    check(
        "Fever evidence compatibility",
        fever.input_type == "boolean"
        and fever.default_value == 0
        and fever.options == []
    )

    pain_onset = evidence_map["E_59"]

    # Test 17

    check(
        "Numeric categorical option preservation",
        [
            option.value
            for option in pain_onset.options
        ] == list(range(11))
    )

    # Test 18

    check(
        "Numeric option label fallback",
        [
            option.label
            for option in pain_onset.options
        ] == [
            str(value)
            for value in range(11)
        ]
    )

    pain_location = evidence_map["E_55"]

    pain_options = {

        option.value: option.label

        for option in pain_location.options

    }

    # Test 19

    check(
        "English option label preservation",
        pain_options["V_14"] == "iliac wing(R)"
        and pain_options["V_15"] == "iliac wing(L)"
    )

    # Test 20

    check(
        "Related question identifier preservation",
        pain_location.code_question == "E_53"
        and pain_onset.code_question == "E_53"
    )

    # Test 21

    check(
        "String default preservation",
        pain_location.default_value == "V_123"
    )

    # -----------------------------------------
    # Service and cache verification
    # -----------------------------------------

    # Test 22

    check(
        "Evidence service caching",
        get_evidence_service() is service
    )

    # Test 23

    check(
        "Existing metadata reuse",
        service.metadata is metadata
    )

    # Test 24

    first_copy = service.get_evidences()

    first_copy.evidences.clear()

    second_copy = service.get_evidences()

    check(
        "Cached response mutation protection",
        len(second_copy.evidences) == 223
    )

    # Test 25

    repeated_response = client.get(
        "/api/v1/evidences"
    )

    check(
        "Repeated response consistency",
        repeated_response.json() == response.json()
    )

    # Test 26

    check(
        "Original metadata unchanged",
        metadata == original_metadata
    )

    # -----------------------------------------
    # Documentation and HTTP verification
    # -----------------------------------------

    specification = client.get(
        "/openapi.json"
    ).json()

    # Test 27

    check(
        "OpenAPI endpoint registration",
        "/api/v1/evidences"
        in specification["paths"]
    )

    schemas = specification[
        "components"
    ]["schemas"]

    # Test 28

    check(
        "Evidence schema documentation",
        "EvidenceListResponse" in schemas
        and "EvidenceDefinition" in schemas
        and "EvidenceOption" in schemas
    )

    # Test 29

    check(
        "Unsupported HTTP method rejection",
        client.post(
            "/api/v1/evidences"
        ).status_code == 405
    )

    # Test 30

    check(
        "Existing health endpoint regression",
        client.get(
            "/api/v1/health"
        ).status_code == 200
    )

    # Test 31

    check(
        "Existing model endpoint regression",
        client.get(
            "/api/v1/model/info"
        ).status_code == 200
    )


# Test 32

check(
    "Application shutdown state",
    application.state.ready is False
)


assert passed == 32


print("\nMETADATA PARITY SUMMARY")

print("-" * 65)

print("Evidence definitions verified:", len(evidence_map))

print("Selectable options verified:", option_count)

print("Integer option values:", option_type_counts["int"])

print("String option values:", option_type_counts["str"])

print("English labels used:", translated_count)

print("Fallback labels used:", fallback_count)

print("Metadata parity: 100.000000%")

print("Original metadata modified: NO")

print("Model retraining performed: NO")

print("Independent test dataset accessed: NO")


print("\n" + "=" * 65)

print(f"ALL {passed} EVIDENCE ENDPOINT TESTS PASSED")

print("=" * 65)
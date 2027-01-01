from collections import Counter
import json

from ml.inference.input_validator import (
    get_input_validator
)


validator = get_input_validator()

metadata = validator.evidence_metadata


print("=" * 65)
print("DDXPLUS EVIDENCE METADATA INSPECTION")
print("=" * 65)


# ---------------------------------------------
# 1. Overall metadata structure
# ---------------------------------------------

print("\n1. OVERALL METADATA STRUCTURE")

print("Metadata type:", type(metadata).__name__)

print("Total evidence definitions:", len(metadata))


# ---------------------------------------------
# 2. Evidence type distribution
# ---------------------------------------------

print("\n2. EVIDENCE TYPE DISTRIBUTION")

type_counts = Counter(

    definition.get("data_type", "UNKNOWN")

    for definition in metadata.values()

)

for evidence_type, count in sorted(
    type_counts.items()
):

    print(f"{evidence_type}: {count}")


# ---------------------------------------------
# 3. Metadata field coverage
# ---------------------------------------------

print("\n3. METADATA FIELD COVERAGE")

field_counts = Counter()

for definition in metadata.values():

    field_counts.update(
        definition.keys()
    )

for field, count in sorted(
    field_counts.items()
):

    print(
        f"{field:<35} "
        f"{count}/{len(metadata)}"
    )


# ---------------------------------------------
# 4. Representative evidence definitions
# ---------------------------------------------

print("\n4. REPRESENTATIVE DEFINITIONS")

for evidence_id in [
    "E_91",
    "E_59",
    "E_55"
]:

    print("\nEvidence ID:", evidence_id)

    definition = metadata.get(
        evidence_id
    )

    print(

        json.dumps(
            definition,
            indent=2,
            ensure_ascii=False
        )

    )


# ---------------------------------------------
# 5. Default value types
# ---------------------------------------------

print("\n5. DEFAULT VALUE TYPES")

default_types = Counter(

    type(
        definition.get("default_value")
    ).__name__

    for definition in metadata.values()

)

for value_type, count in sorted(
    default_types.items()
):

    print(f"{value_type}: {count}")


# ---------------------------------------------
# 6. Possible option value types
# ---------------------------------------------

print("\n6. POSSIBLE OPTION VALUE TYPES")

option_types = Counter()

for definition in metadata.values():

    possible_values = definition.get(
        "possible-values",
        []
    )

    for value in possible_values:

        option_types[
            type(value).__name__
        ] += 1

for value_type, count in sorted(
    option_types.items()
):

    print(f"{value_type}: {count}")


# ---------------------------------------------
# 7. Evidence option counts
# ---------------------------------------------

print("\n7. EVIDENCE OPTION COUNTS")

for evidence_type in ["B", "C", "M"]:

    option_counts = [

        len(
            definition.get(
                "possible-values",
                []
            )
        )

        for definition in metadata.values()

        if definition.get("data_type")
        == evidence_type

    ]

    if option_counts:

        print(

            f"{evidence_type}: "

            f"minimum={min(option_counts)}, "

            f"maximum={max(option_counts)}, "

            f"total={sum(option_counts)}"

        )


# ---------------------------------------------
# 8. Empty or missing metadata fields
# ---------------------------------------------

print("\n8. EMPTY OR MISSING METADATA FIELDS")

for field in sorted(field_counts):

    missing = sum(

        field not in definition

        for definition in metadata.values()

    )

    empty = sum(

        definition.get(field) is None

        or definition.get(field) == ""

        or definition.get(field) == []

        or definition.get(field) == {}

        for definition in metadata.values()

        if field in definition

    )

    print(

        f"{field:<35} "

        f"missing={missing:<5} "

        f"empty={empty}"

    )


# ---------------------------------------------
# Final inspection status
# ---------------------------------------------

print("\n" + "=" * 65)

print("EVIDENCE METADATA INSPECTION COMPLETED")

print("=" * 65)
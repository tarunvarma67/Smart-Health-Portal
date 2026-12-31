from ml.inference.input_validator import (
    get_input_validator,
    InputValidationError
)


validator = get_input_validator()

print("=" * 60)
print("PATIENT INPUT VALIDATION")
print("=" * 60)


# Test 1: Valid patient

valid_patient = {
    "age": 25,
    "sex": "M",
    "evidences": {
        "E_91": True,
        "E_59": 5,
        "E_55": ["V_14", "V_15"]
    }
}

result = validator.validate(valid_patient)

assert result.age == 25
assert result.sex == "M"

assert result.evidences == {
    "E_91": [1],
    "E_59": ["5"],
    "E_55": ["V_14", "V_15"]
}

print("\nValidated patient:")
print(result)

print("\nValid patient input: PASSED")


# Test 2: Sex normalization

patient = {
    **valid_patient,
    "sex": " f "
}

assert validator.validate(patient).sex == "F"

print("Sex normalization: PASSED")


# Test 3: Binary absence

patient = {
    **valid_patient,
    "evidences": {
        "E_91": False,
        "E_59": 5
    }
}

result = validator.validate(patient)

assert "E_91" not in result.evidences

print("Binary absence handling: PASSED")


# Test 4: Duplicate multi-choice values

patient = {
    **valid_patient,
    "evidences": {
        "E_55": ["V_14", "V_14", "V_15"]
    }
}

result = validator.validate(patient)

assert result.evidences["E_55"] == [
    "V_14", "V_15"
]

print("Duplicate value handling: PASSED")


# Test invalid patient inputs

invalid_cases = [
    (
        "Invalid age",
        {**valid_patient, "age": 150}
    ),
    (
        "Negative age",
        {**valid_patient, "age": -1}
    ),
    (
        "Non-integer age",
        {**valid_patient, "age": 25.5}
    ),
    (
        "Boolean age",
        {**valid_patient, "age": True}
    ),
    (
        "Invalid sex",
        {**valid_patient, "sex": "X"}
    ),
    (
        "Unknown evidence",
        {
            **valid_patient,
            "evidences": {"E_99999": True}
        }
    ),
    (
        "Invalid binary value",
        {
            **valid_patient,
            "evidences": {"E_91": 7}
        }
    ),
    (
        "Invalid categorical value",
        {
            **valid_patient,
            "evidences": {"E_59": 99}
        }
    ),
    (
        "Multiple categorical values",
        {
            **valid_patient,
            "evidences": {"E_59": [2, 5]}
        }
    ),
    (
        "Invalid multi-choice value",
        {
            **valid_patient,
            "evidences": {"E_55": ["V_99999"]}
        }
    ),
    (
        "Empty evidence profile",
        {
            **valid_patient,
            "evidences": {}
        }
    ),
    (
        "Missing required field",
        {
            "age": 25,
            "sex": "M"
        }
    )
]


for test_name, patient in invalid_cases:

    try:

        validator.validate(patient)

    except InputValidationError:

        print(f"{test_name} rejection: PASSED")

    else:

        raise AssertionError(
            f"{test_name} should have been rejected."
        )


# Test metadata caching

assert get_input_validator() is get_input_validator()

print("Validator caching: PASSED")

print("\n" + "=" * 60)
print("ALL INPUT VALIDATION TESTS PASSED")
print("=" * 60)
import numpy as np

from ml.inference.uncertainty import (
    UncertaintyAnalyzer
)


analyzer = UncertaintyAnalyzer()

print("=" * 60)
print("UNCERTAINTY MODULE VERIFICATION")
print("=" * 60)


def make_probabilities(top1, top2):

    remaining = (1 - top1 - top2) / 47

    return np.array(
        [top1, top2] + [remaining] * 47,
        dtype=np.float64
    )


# Test 1: High confidence

high = analyzer.analyze(
    make_probabilities(0.92, 0.05),
    active_evidence_count=15
)

assert high.confidence_level == "HIGH"
assert not high.requires_review

print("High confidence assessment: PASSED")


# Test 2: Moderate confidence

moderate = analyzer.analyze(
    make_probabilities(0.65, 0.20),
    active_evidence_count=12
)

assert moderate.confidence_level == "MODERATE"

print("Moderate confidence assessment: PASSED")


# Test 3: Low confidence

low = analyzer.analyze(
    make_probabilities(0.35, 0.32),
    active_evidence_count=10
)

assert low.confidence_level == "LOW"
assert low.requires_review

assert (
    "LOW_TOP1_PROBABILITY"
    in low.review_reasons
)

print("Low confidence assessment: PASSED")


# Test 4: Probability margin

assert np.isclose(
    high.probability_margin,
    0.87
)

print("Probability margin calculation: PASSED")


# Test 5: Small probability margin

assert (
    "SMALL_PROBABILITY_MARGIN"
    in low.review_reasons
)

print("Small probability margin detection: PASSED")


# Test 6: Uniform distribution

uniform = np.full(49, 1 / 49)

uniform_result = analyzer.analyze(
    uniform,
    active_evidence_count=15
)

assert np.isclose(
    uniform_result.normalized_entropy,
    1.0
)

assert (
    "HIGH_PREDICTIVE_ENTROPY"
    in uniform_result.review_reasons
)

print("Maximum entropy detection: PASSED")


# Test 7: Deterministic distribution

deterministic = np.zeros(49)

deterministic[0] = 1.0

deterministic_result = analyzer.analyze(
    deterministic,
    active_evidence_count=15
)

assert np.isclose(
    deterministic_result.normalized_entropy,
    0.0
)

assert deterministic_result.confidence_level == "HIGH"

print("Minimum entropy detection: PASSED")


# Test 8: Limited evidence

limited = analyzer.analyze(
    make_probabilities(0.92, 0.05),
    active_evidence_count=1
)

assert limited.requires_review

assert (
    "LIMITED_MEDICAL_EVIDENCE"
    in limited.review_reasons
)

print("Limited evidence detection: PASSED")


# Test 9: Entropy bounds

for result in [
    high,
    moderate,
    low,
    uniform_result,
    deterministic_result,
    limited
]:

    assert 0 <= result.normalized_entropy <= 1

print("Normalized entropy bounds: PASSED")


# Test 10: Invalid probability distributions

invalid_distributions = [
    ("Incorrect class count", np.zeros(48)),
    ("Invalid dimensions", np.zeros((1, 49))),
    ("Invalid probability sum", np.zeros(49)),
    ("Negative probability", np.array([-0.1] + [0.0] * 48)),
    ("Probability above one", np.array([1.1] + [0.0] * 48)),
    ("NaN probability", np.full(49, np.nan)),
    ("Infinite probability", np.full(49, np.inf))
]

for name, probabilities in invalid_distributions:

    try:

        analyzer.analyze(
            probabilities,
            active_evidence_count=10
        )

    except ValueError:

        print(f"{name} rejection: PASSED")

    else:

        raise AssertionError(
            f"{name} should have been rejected."
        )


# Test 11: Invalid evidence count

for count in [-1, 2.5, True]:

    try:

        analyzer.analyze(
            uniform,
            active_evidence_count=count
        )

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Invalid evidence count accepted."
        )

print("Invalid evidence count rejection: PASSED")


# Test 12: Dictionary serialization

result_dict = high.to_dict()

assert isinstance(result_dict, dict)

assert isinstance(
    result_dict["review_reasons"],
    list
)

print("Dictionary serialization: PASSED")


print("\nHIGH CONFIDENCE EXAMPLE")
print("-" * 50)

for key, value in high.to_dict().items():

    print(f"{key}: {value}")


print("\nLOW CONFIDENCE EXAMPLE")
print("-" * 50)

for key, value in low.to_dict().items():

    print(f"{key}: {value}")


print("\n" + "=" * 60)
print("ALL UNCERTAINTY TESTS PASSED")
print("=" * 60)
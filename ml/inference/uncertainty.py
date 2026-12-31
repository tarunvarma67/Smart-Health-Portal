from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class UncertaintyAssessment:

    top1_probability: float
    top2_probability: float
    probability_margin: float
    entropy: float
    normalized_entropy: float
    active_evidence_count: int
    confidence_level: str
    requires_review: bool
    review_reasons: tuple

    def to_dict(self):

        result = asdict(self)

        result["review_reasons"] = list(
            self.review_reasons
        )

        return result


class UncertaintyAnalyzer:

    def __init__(
        self,
        high_confidence_threshold=0.80,
        moderate_confidence_threshold=0.50,
        minimum_margin=0.15,
        maximum_normalized_entropy=0.50,
        minimum_evidence_count=3
    ):

        self.high_confidence_threshold = (
            high_confidence_threshold
        )

        self.moderate_confidence_threshold = (
            moderate_confidence_threshold
        )

        self.minimum_margin = minimum_margin

        self.maximum_normalized_entropy = (
            maximum_normalized_entropy
        )

        self.minimum_evidence_count = (
            minimum_evidence_count
        )

    # -----------------------------------------
    # Validate probability distribution
    # -----------------------------------------

    def _validate_probabilities(self, probabilities):

        probabilities = np.asarray(
            probabilities,
            dtype=np.float64
        )

        if probabilities.ndim != 1:

            raise ValueError(
                "Probabilities must be one-dimensional."
            )

        if len(probabilities) != 49:

            raise ValueError(
                "Expected probabilities for 49 classes."
            )

        if not np.isfinite(probabilities).all():

            raise ValueError(
                "Probabilities contain invalid values."
            )

        if np.any(probabilities < 0):

            raise ValueError(
                "Negative probabilities are not allowed."
            )

        if np.any(probabilities > 1):

            raise ValueError(
                "Probabilities cannot exceed 1."
            )

        if not np.isclose(
            probabilities.sum(),
            1.0,
            rtol=0,
            atol=1e-8
        ):

            raise ValueError(
                "Probabilities must sum to 1."
            )

        return probabilities

    # -----------------------------------------
    # Calculate uncertainty indicators
    # -----------------------------------------

    def analyze(
        self,
        probabilities,
        active_evidence_count
    ):

        probabilities = self._validate_probabilities(
            probabilities
        )

        if (
            type(active_evidence_count) is not int
            or active_evidence_count < 0
        ):

            raise ValueError(
                "Evidence count must be a non-negative integer."
            )

        sorted_probabilities = np.sort(
            probabilities
        )[::-1]

        top1 = float(sorted_probabilities[0])

        top2 = float(sorted_probabilities[1])

        margin = top1 - top2

        # Shannon entropy

        positive_probabilities = probabilities[
            probabilities > 0
        ]

        entropy = float(
            -np.sum(
                positive_probabilities
                * np.log(positive_probabilities)
            )
        )

        maximum_entropy = np.log(
            len(probabilities)
        )

        normalized_entropy = float(
            np.clip(
                entropy / maximum_entropy,
                0.0,
                1.0
            )
        )

        # Confidence classification

        if top1 >= self.high_confidence_threshold:

            confidence_level = "HIGH"

        elif top1 >= self.moderate_confidence_threshold:

            confidence_level = "MODERATE"

        else:

            confidence_level = "LOW"

        # Review conditions

        review_reasons = []

        if top1 < self.moderate_confidence_threshold:

            review_reasons.append(
                "LOW_TOP1_PROBABILITY"
            )

        if margin < self.minimum_margin:

            review_reasons.append(
                "SMALL_PROBABILITY_MARGIN"
            )

        if (
            normalized_entropy
            > self.maximum_normalized_entropy
        ):

            review_reasons.append(
                "HIGH_PREDICTIVE_ENTROPY"
            )

        if (
            active_evidence_count
            < self.minimum_evidence_count
        ):

            review_reasons.append(
                "LIMITED_MEDICAL_EVIDENCE"
            )

        return UncertaintyAssessment(
            top1_probability=top1,
            top2_probability=top2,
            probability_margin=margin,
            entropy=entropy,
            normalized_entropy=normalized_entropy,
            active_evidence_count=active_evidence_count,
            confidence_level=confidence_level,
            requires_review=bool(review_reasons),
            review_reasons=tuple(review_reasons)
        )
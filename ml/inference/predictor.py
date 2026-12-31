from functools import lru_cache
import time

import numpy as np

from ml.inference.model_loader import (
    get_model_loader
)

from ml.inference.input_validator import (
    get_input_validator
)

from ml.inference.evidence_encoder import (
    get_evidence_encoder
)

from ml.inference.uncertainty import (
    UncertaintyAnalyzer
)


class PredictionEngine:

    def __init__(self):

        self.loader = get_model_loader()

        self.validator = get_input_validator()

        self.encoder = get_evidence_encoder()

        self.class_count = len(
            self.loader.class_labels
        )

        self.uncertainty_analyzer = UncertaintyAnalyzer()


    # -----------------------------------------
    # Validate Top-K parameter
    # -----------------------------------------

    def _validate_top_k(self, top_k):

        if type(top_k) is not int:

            raise TypeError(
                "top_k must be an integer."
            )

        if not 1 <= top_k <= self.class_count:

            raise ValueError(
                f"top_k must be between 1 "
                f"and {self.class_count}."
            )

    # -----------------------------------------
    # Generate model probabilities
    # -----------------------------------------

    def _predict_probabilities(self, model_input):

        probabilities = self.loader.model.predict_proba(
            model_input
        )

        expected_shape = (
            1,
            self.class_count
        )

        if probabilities.shape != expected_shape:

            raise ValueError(
                "Unexpected probability dimensions."
            )

        probabilities = probabilities[0].astype(
            np.float64
        )

        probabilities = (
            self.uncertainty_analyzer
            ._validate_probabilities(probabilities)
        )

        return probabilities

    # -----------------------------------------
    # Apply frozen temperature
    # -----------------------------------------

    def _apply_temperature(self, probabilities):

        temperature = self.loader.temperature

        # Preserve original probabilities when T = 1

        if temperature == 1.0:

            return probabilities.copy()

        # Temperature scaling in log-probability space

        positive = probabilities > 0

        scaled_logits = np.full_like(
            probabilities,
            -np.inf
        )

        log_probabilities = np.log(
            probabilities[positive]
        )

        scaled_logits[positive] = (
            log_probabilities
            - np.max(log_probabilities)
        ) / temperature

        exponentials = np.exp(
            scaled_logits
        )

        calibrated_probabilities = (
            exponentials / exponentials.sum()
        )

        return calibrated_probabilities

    # -----------------------------------------
    # Rank predicted medical conditions
    # -----------------------------------------

    def _rank_predictions(
        self,
        probabilities,
        top_k
    ):

        ranked_indices = np.argsort(
            -probabilities,
            kind="stable"
        )[:top_k]

        ranked_class_ids = (
            self.loader.class_labels[
                ranked_indices
            ]
        )

        disease_names = (
            self.loader.label_encoder
            .inverse_transform(ranked_class_ids)
        )

        predictions = []

        for rank, index in enumerate(
            ranked_indices,
            start=1
        ):

            probability = float(
                probabilities[index]
            )

            predictions.append({
                "rank": rank,

                "class_id": int(
                    ranked_class_ids[rank - 1]
                ),

                "condition": str(
                    disease_names[rank - 1]
                ),

                "model_probability": probability,

                "model_probability_percent": round(
                    probability * 100,
                    4
                )
            })

        return predictions

    # -----------------------------------------
    # Main prediction interface
    # -----------------------------------------

    def predict(self, patient_input, top_k=5):

        start_time = time.perf_counter()

        self._validate_top_k(top_k)

        # Step 1: Validate patient input

        patient = self.validator.validate(
            patient_input
        )

        # Step 2: Encode model input

        model_input = self.encoder.encode_for_model(
            patient
        )

        # Step 3: Generate probabilities

        raw_probabilities = (
            self._predict_probabilities(
                model_input
            )
        )

        # Step 4: Apply frozen temperature

        probabilities = self._apply_temperature(
            raw_probabilities
        )

        # Step 5: Calculate uncertainty

        evidence_count = len(
            patient.evidences
        )

        uncertainty = (
            self.uncertainty_analyzer.analyze(
                probabilities,
                active_evidence_count=evidence_count
            ).to_dict()
        )
        # Step 6: Rank predictions

        predictions = self._rank_predictions(
            probabilities,
            top_k
        )

        returned_probability_mass = float(
            sum(
                item["model_probability"]
                for item in predictions
            )
        )

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        # Step 7: Construct structured response

        return {
            "status": "success",

            "model": {
                "name": self.loader.model_name,
                "version": self.loader.model_version,
                "temperature": float(
                    self.loader.temperature
                ),
                "input_features": int(
                    model_input.shape[1]
                ),
                "total_classes": self.class_count
            },

            "input_summary": {
                "evidence_count": evidence_count
            },

            "predictions": predictions,

            "uncertainty": uncertainty,

            "prediction_summary": {
                "returned_predictions": top_k,

                "returned_probability_mass":
                    returned_probability_mass,

                "remaining_probability_mass": float(
                    np.clip(
                        1.0 - returned_probability_mass,
                        0.0,
                        1.0
                    )
                )
            },

            "performance": {
                "inference_time_ms": round(
                    elapsed_ms,
                    4
                )
            },

            "disclaimer": (
                "This research prototype was developed "
                "using synthetic DDXPlus data. Model "
                "probabilities are not clinical risk "
                "estimates. Confidence levels and review "
                "flags are based on experimental heuristic "
                "thresholds and are not clinically validated. "
                "Predictions are not medical diagnoses and "
                "must not be used for clinical decision-making."
            )
        }


@lru_cache(maxsize=1)
def get_prediction_engine():

    return PredictionEngine()


def predict_patient(patient_input, top_k=5):

    return get_prediction_engine().predict(
        patient_input,
        top_k=top_k
    )
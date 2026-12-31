from pathlib import Path
from functools import lru_cache
import json

import numpy as np

from ml.inference.model_loader import get_model_loader

from ml.inference.input_validator import (
    get_input_validator,
    ValidatedPatient
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

FEATURE_NAMES_PATH = (
    PROCESSED_DIR / "feature_names.json"
)

FEATURE_MAPPING_PATH = (
    PROCESSED_DIR / "feature_mapping.json"
)


class EvidenceEncoder:

    def __init__(self):

        self.loader = get_model_loader()
        self.validator = get_input_validator()

        self.evidence_metadata = (
            self.validator.evidence_metadata
        )

        # Load original feature artifacts

        with open(
            FEATURE_NAMES_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            self.feature_names = json.load(file)

        with open(
            FEATURE_MAPPING_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            self.feature_mapping = json.load(file)

        self.retained_indices = np.asarray(
            self.loader.retained_indices,
            dtype=np.int64
        )

        self.sex_mapping = {
            "F": 0,
            "M": 1
        }

        self._validate_feature_schema()

    # -----------------------------------------
    # Validate feature artifacts
    # -----------------------------------------

    def _validate_feature_schema(self):

        if len(self.feature_names) != 989:

            raise ValueError(
                "Expected 989 original features."
            )

        if len(self.feature_mapping) != 989:

            raise ValueError(
                "Invalid feature mapping size."
            )

        if len(self.retained_indices) != 974:

            raise ValueError(
                "Expected 974 retained features."
            )

        if self.feature_names != list(
            self.loader.original_feature_names
        ):

            raise ValueError(
                "Original feature names do not match "
                "the frozen model bundle."
            )

        for index, feature in enumerate(
            self.feature_names
        ):

            if self.feature_mapping.get(feature) != index:

                raise ValueError(
                    f"Feature mapping mismatch: {feature}"
                )

        retained_names = [
            self.feature_names[index]
            for index in self.retained_indices
        ]

        if retained_names != list(
            self.loader.retained_feature_names
        ):

            raise ValueError(
                "Retained feature ordering mismatch."
            )

    # -----------------------------------------
    # Activate a feature
    # -----------------------------------------

    def _activate_feature(self, vector, feature):

        if feature not in self.feature_mapping:

            raise ValueError(
                f"Unknown feature: {feature}"
            )

        index = self.feature_mapping[feature]

        vector[index] = 1

    # -----------------------------------------
    # Encode original 989 features
    # -----------------------------------------

    def encode_original(self, patient):

        if not isinstance(patient, ValidatedPatient):

            raise TypeError(
                "Expected a ValidatedPatient object."
            )

        vector = np.zeros(
            len(self.feature_names),
            dtype=np.uint8
        )

        # Encode demographics

        vector[
            self.feature_mapping["AGE"]
        ] = patient.age

        vector[
            self.feature_mapping["SEX_MALE"]
        ] = self.sex_mapping[patient.sex]

        # Encode medical evidence

        for evidence_id, values in patient.evidences.items():

            metadata = self.evidence_metadata[evidence_id]

            data_type = metadata["data_type"]

            # Binary evidence

            if data_type == "B":

                self._activate_feature(
                    vector,
                    evidence_id
                )

            # Categorical and multi-choice evidence

            elif data_type in ("C", "M"):

                recorded_feature = (
                    f"{evidence_id}__RECORDED"
                )

                self._activate_feature(
                    vector,
                    recorded_feature
                )

                for value in values:

                    feature_name = (
                        f"{evidence_id}__{value}"
                    )

                    self._activate_feature(
                        vector,
                        feature_name
                    )

            else:

                raise ValueError(
                    f"Unsupported evidence type: {data_type}"
                )

        return vector

    # -----------------------------------------
    # Apply frozen feature selection
    # -----------------------------------------

    def select_retained_features(self, vector):

        if not isinstance(vector, np.ndarray):

            raise TypeError(
                "Feature vector must be a NumPy array."
            )

        if vector.shape != (989,):

            raise ValueError(
                f"Invalid original vector shape: {vector.shape}"
            )

        retained_vector = vector[
            self.retained_indices
        ]

        if retained_vector.shape != (974,):

            raise ValueError(
                "Invalid retained feature shape."
            )

        return retained_vector

    # -----------------------------------------
    # Generate model-ready dense input
    # -----------------------------------------

    def encode_for_model(self, patient):

        original_vector = self.encode_original(
            patient
        )

        retained_vector = self.select_retained_features(
            original_vector
        )

        model_input = retained_vector.astype(
            np.float64
        ).reshape(1, -1)

        if model_input.shape != (1, 974):

            raise ValueError(
                "Invalid model input dimensions."
            )

        if not np.isfinite(model_input).all():

            raise ValueError(
                "Model input contains invalid values."
            )

        return model_input

    # -----------------------------------------
    # Inspect active original features
    # -----------------------------------------

    def get_active_features(self, patient):

        vector = self.encode_original(patient)

        return {
            feature: int(vector[index])
            for index, feature in enumerate(
                self.feature_names
            )
            if vector[index] != 0
        }


@lru_cache(maxsize=1)
def get_evidence_encoder():

    return EvidenceEncoder()
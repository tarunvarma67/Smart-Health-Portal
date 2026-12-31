
from pathlib import Path
from functools import lru_cache
from sklearn.pipeline import Pipeline
import hashlib
import json
import io

import joblib
import numpy as np

from sklearn.linear_model import LogisticRegression


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = PROJECT_ROOT / "ml" / "models"

MODEL_PATH = MODELS_DIR / "final_model_bundle.joblib"

CONFIG_PATH = MODELS_DIR / "final_model_config.json"


class ModelLoader:

    def __init__(self):

        self.bundle = None
        self.config = None
        self.model = None
        self.label_encoder = None

        self.original_feature_names = None
        self.retained_feature_names = None
        self.retained_indices = None
        self.class_labels = None

        self.temperature = None
        self.model_name = None
        self.model_version = None

        self.loaded = False

    def load(self):

        if self.loaded:
            return self

        # Verify required files

        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Model bundle not found: {MODEL_PATH}"
            )

        if not CONFIG_PATH.is_file():
            raise FileNotFoundError(
                f"Model configuration not found: {CONFIG_PATH}"
            )

        # Load model configuration

        with open(CONFIG_PATH, "r") as file:
            self.config = json.load(file)

        # Verify model integrity before deserialization

        model_bytes = MODEL_PATH.read_bytes()

        actual_checksum = hashlib.sha256(
            model_bytes
        ).hexdigest()

        expected_checksum = self.config["model_sha256"]

        if actual_checksum != expected_checksum:
            raise ValueError(
                "Model integrity verification failed."
            )

        # Load locally generated, trusted model bundle

        self.bundle = joblib.load(
            io.BytesIO(model_bytes)
        )

        if not isinstance(self.bundle, dict):
            raise TypeError(
                "Invalid model bundle format."
            )

        required_keys = {
            "label_encoder",
            "original_feature_names",
            "retained_feature_names",
            "retained_indices",
            "class_labels",
            "temperature"
        }

        missing_keys = required_keys - self.bundle.keys()

        if missing_keys:
            raise KeyError(
                f"Missing bundle keys: {missing_keys}"
            )

        # Identify the frozen Logistic Regression estimator

        estimators = [
            value
            for value in self.bundle.values()
            if isinstance(value, LogisticRegression)
        ]

        # Load the frozen model pipeline
        self.model = self.bundle.get("model")

        if not isinstance(self.model, Pipeline):
            raise TypeError(
                "Expected the frozen model to be a scikit-learn Pipeline."
            )

        # Verify the final estimator
        final_estimator = self.model.steps[-1][1]

        if not isinstance(final_estimator, LogisticRegression):
            raise TypeError(
                "Expected Logistic Regression as the final pipeline estimator."
            )
        self.label_encoder = self.bundle["label_encoder"]

        self.original_feature_names = list(
            self.bundle["original_feature_names"]
        )

        self.retained_feature_names = list(
            self.bundle["retained_feature_names"]
        )

        self.retained_indices = np.asarray(
            self.bundle["retained_indices"]
        )

        self.class_labels = np.asarray(
            self.bundle["class_labels"]
        )

        self.temperature = float(
            self.bundle["temperature"]
        )

        self.model_name = self.config["model_name"]

        self.model_version = self.config["model_version"]

        # Validate all loaded artifacts

        self._validate_artifacts()

        self.loaded = True

        return self

    def _validate_artifacts(self):

        original_count = len(
            self.original_feature_names
        )

        retained_count = len(
            self.retained_feature_names
        )

        if original_count != self.config["original_feature_count"]:
            raise ValueError(
                "Original feature count mismatch."
            )

        if retained_count != self.config["retained_feature_count"]:
            raise ValueError(
                "Retained feature count mismatch."
            )

        if len(set(self.original_feature_names)) != original_count:
            raise ValueError(
                "Duplicate original feature names detected."
            )

        if self.retained_indices.ndim != 1:
            raise ValueError(
                "Invalid retained feature indices."
            )

        if not np.issubdtype(
            self.retained_indices.dtype,
            np.integer
        ):
            raise ValueError(
                "Feature indices must be integers."
            )

        if len(self.retained_indices) != retained_count:
            raise ValueError(
                "Retained feature index count mismatch."
            )

        if len(np.unique(self.retained_indices)) != retained_count:
            raise ValueError(
                "Duplicate retained feature indices."
            )

        if np.any(self.retained_indices < 0):
            raise ValueError(
                "Negative feature indices detected."
            )

        if np.any(self.retained_indices >= original_count):
            raise ValueError(
                "Feature index out of range."
            )

        expected_features = [
            self.original_feature_names[index]
            for index in self.retained_indices
        ]

        if expected_features != self.retained_feature_names:
            raise ValueError(
                "Retained feature order mismatch."
            )

        if self.model.n_features_in_ != retained_count:
            raise ValueError(
                "Model input feature count mismatch."
            )

        if len(self.class_labels) != self.config["class_count"]:
            raise ValueError(
                "Disease class count mismatch."
            )

        if not np.array_equal(
            self.model.classes_,
            self.class_labels
        ):
            raise ValueError(
                "Model class order mismatch."
            )

        expected_classes = np.arange(
            len(self.label_encoder.classes_)
        )

        if not np.array_equal(
            self.class_labels,
            expected_classes
        ):
            raise ValueError(
                "Label encoder class mapping mismatch."
            )

        if not np.isfinite(self.temperature):
            raise ValueError(
                "Invalid temperature parameter."
            )

        if self.temperature <= 0:
            raise ValueError(
                "Temperature must be positive."
            )

        if self.temperature != float(self.config["temperature"]):
            raise ValueError(
                "Temperature configuration mismatch."
            )

    def get_model_info(self):

        if not self.loaded:
            raise RuntimeError(
                "Model has not been loaded."
            )

        return {
            "model_name": self.model_name,

            "model_version": self.model_version,

            "original_features": len(
                self.original_feature_names
            ),

            "retained_features": len(
                self.retained_feature_names
            ),

            "removed_features": (
                len(self.original_feature_names)
                - len(self.retained_feature_names)
            ),

            "disease_classes": len(
                self.class_labels
            ),

            "temperature": self.temperature,

            "dataset": self.bundle.get("dataset"),

            "purpose": self.bundle.get("purpose"),

            "integrity_verified": True,

            "status": "READY"
        }


@lru_cache(maxsize=1)
def get_model_loader():

    return ModelLoader().load()

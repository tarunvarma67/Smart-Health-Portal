import numpy as np
import joblib

from pathlib import Path
from ml.inference.model_loader import get_model_loader


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load the model through our inference module
loader = get_model_loader()
model = loader.model

# Read the frozen model metadata
bundle = joblib.load(
    PROJECT_ROOT / "ml/models/final_model_bundle.joblib"
)

original_features = bundle["original_feature_names"]
retained_features = bundle["retained_feature_names"]
retained_indices = np.asarray(bundle["retained_indices"])
class_labels = np.asarray(bundle["class_labels"])

print("=" * 60)
print("MODEL LOADER VERIFICATION")
print("=" * 60)

# Verify feature dimensions
assert len(original_features) == 989
assert len(retained_features) == 974
assert len(retained_indices) == 974
assert len(class_labels) == 49

assert model.n_features_in_ == len(retained_features)

# Verify retained feature ordering
assert np.all(retained_indices >= 0)
assert np.all(retained_indices < len(original_features))
assert len(np.unique(retained_indices)) == len(retained_indices)

assert [
    original_features[i] for i in retained_indices
] == retained_features

print("Original feature count:", len(original_features))
print("Retained feature count:", len(retained_features))
print("Disease class count:", len(class_labels))
print("Feature ordering: PASSED")

# Create a dense synthetic input for technical testing only
original_input = np.zeros(
    (1, len(original_features)),
    dtype=np.float64
)

# Apply the frozen feature selection
model_input = original_input[:, retained_indices]

# Generate predictions
prediction = model.predict(model_input)
probabilities = model.predict_proba(model_input)

# Verify probability output
assert probabilities.shape == (1, len(class_labels))
assert np.isfinite(probabilities).all()
assert np.all(probabilities >= 0)
assert np.all(probabilities <= 1)
assert np.allclose(probabilities.sum(axis=1), 1.0)

# Verify class ordering
assert np.array_equal(model.classes_, class_labels)

# Verify prediction consistency
assert prediction[0] == class_labels[
    np.argmax(probabilities[0])
]

print("\nOriginal input shape:", original_input.shape)
print("Model input shape:", model_input.shape)
print("Probability output shape:", probabilities.shape)
print("Probability sum:", round(probabilities.sum(), 8))

print("\nFeature compatibility: PASSED")
print("Probability validation: PASSED")
print("Class ordering: PASSED")
print("Prediction consistency: PASSED")

print("\nModel loader verification: COMPLETED")
print("Model retraining: NONE")
print("Independent test dataset: NOT ACCESSED")
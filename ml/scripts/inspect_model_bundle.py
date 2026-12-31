from pathlib import Path
import hashlib
import json

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = PROJECT_ROOT / "ml" / "models"

MODEL_PATH = MODELS_DIR / "final_model_bundle.joblib"

CONFIG_PATH = MODELS_DIR / "final_model_config.json"


print("=" * 65)
print("SMART HEALTH PORTAL 2.0")
print("FROZEN MODEL BUNDLE INSPECTION")
print("=" * 65)


assert MODEL_PATH.exists(), "Final model bundle not found."

assert CONFIG_PATH.exists(), "Model configuration not found."


# Load our locally generated model bundle

bundle = joblib.load(MODEL_PATH)

print("\nBundle type:", type(bundle).__name__)


# Inspect bundle contents

if isinstance(bundle, dict):

    print("\nBUNDLE CONTENTS")
    print("-" * 65)

    for key, value in bundle.items():

        print(f"\nKey: {key}")
        print(f"Type: {type(value).__name__}")

        if hasattr(value, "shape"):
            print("Shape:", value.shape)

        elif isinstance(value, (list, tuple, dict)):
            print("Length:", len(value))

        elif isinstance(value, (str, int, float, bool)):
            print("Value:", value)

        if hasattr(value, "n_features_in_"):
            print("Model input features:", value.n_features_in_)

        if hasattr(value, "classes_"):
            print("Number of classes:", len(value.classes_))


# Inspect configuration

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

print("\nMODEL CONFIGURATION")
print("-" * 65)

print(json.dumps(config, indent=4))


# Calculate model checksum

actual_sha256 = hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest()

print("\nMODEL FILE INFORMATION")
print("-" * 65)

print("Filename:", MODEL_PATH.name)

print(
    "File size (MB):",
    round(MODEL_PATH.stat().st_size / (1024 ** 2), 4)
)

print("SHA256:", actual_sha256)

print("\nModel bundle inspection: COMPLETED")
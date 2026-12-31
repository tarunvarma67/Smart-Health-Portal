from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def load_json(path):
    with open(path, "r") as file:
        return json.load(file)


feature_names = load_json(
    PROCESSED_DIR / "feature_names.json"
)

feature_mapping = load_json(
    PROCESSED_DIR / "feature_mapping.json"
)

metadata = load_json(
    PROCESSED_DIR / "preprocessing_metadata.json"
)

evidences = load_json(
    RAW_DIR / "release_evidences.json"
)

print("\nFEATURE NAMES")
print("-" * 50)
print("Total features:", len(feature_names))
print("First 30 features:", feature_names[:30])
print("Last 10 features:", feature_names[-10:])

print("\nFEATURE MAPPING")
print("-" * 50)

for key, value in list(feature_mapping.items())[:10]:
    print(key, ":", str(value)[:300])

print("\nPREPROCESSING METADATA")
print("-" * 50)
print(json.dumps(metadata, indent=2))

print("\nEVIDENCE TYPES")
print("-" * 50)

for evidence_type in ["B", "C", "M"]:

    for key, evidence in evidences.items():

        if evidence.get("data_type") == evidence_type:

            print("\nType:", evidence_type)
            print("Evidence ID:", key)
            print(json.dumps(evidence, indent=2))
            break

print("\nEncoding schema inspection: COMPLETED")
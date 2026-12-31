from pathlib import Path
import json


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RAW_DIR = PROJECT_ROOT / "data" / "raw"


files = {
    "Feature Mapping":
        PROCESSED_DIR / "feature_mapping.json",

    "Feature Names":
        PROCESSED_DIR / "feature_names.json",

    "Class Mapping":
        PROCESSED_DIR / "class_mapping.json",

    "Preprocessing Metadata":
        PROCESSED_DIR / "preprocessing_metadata.json",

    "Medical Evidence Definitions":
        RAW_DIR / "release_evidences.json"
}


for name, path in files.items():

    print("\n" + "=" * 65)
    print(name.upper())
    print("=" * 65)

    assert path.exists(), f"Missing file: {path}"

    with open(path, "r") as file:
        data = json.load(file)

    print("Data type:", type(data).__name__)

    print("Total entries:", len(data))

    if isinstance(data, dict):

        sample = dict(list(data.items())[:3])

    elif isinstance(data, list):

        sample = data[:10]

    else:

        sample = data

    print("\nSample contents:")

    print(
        json.dumps(
            sample,
            indent=4,
            ensure_ascii=False
        )
    )


print("\nFeature artifact inspection: COMPLETED")
import ast
import time

import numpy as np
import pandas as pd

from ml.inference.input_validator import (
    get_input_validator
)

from ml.inference.evidence_encoder import (
    get_evidence_encoder
)

from ml.inference.model_loader import (
    get_model_loader
)


validator = get_input_validator()
encoder = get_evidence_encoder()
loader = get_model_loader()

start_time = time.perf_counter()

print("=" * 60)
print("TRAINING DATA ENCODING PARITY")
print("=" * 60)


# -----------------------------------------
# 1. Reconstruct original training subset
# -----------------------------------------

train_df = pd.read_csv(
    "data/raw/release_train_patients.csv",
    nrows=50000
)

train_clean = (
    train_df
    .drop_duplicates()
    .reset_index(drop=True)
)

print("\nTRAINING DATA RECONSTRUCTION")
print("-" * 50)

print("Selected records:", len(train_df))
print("Cleaned records:", len(train_clean))

print(
    "Duplicates removed:",
    len(train_df) - len(train_clean)
)

assert len(train_clean) == 49937

print("Training reconstruction: PASSED")


# -----------------------------------------
# 2. Load original processed training data
# -----------------------------------------

with np.load(
    "data/processed/train.npz",
    allow_pickle=False
) as data:

    original_X = data["X"]
    original_y = data["y"]


assert original_X.shape == (49937, 989)
assert original_X.dtype == np.uint8
assert original_y.shape == (49937,)

print("\nOriginal feature shape:", original_X.shape)
print("Original feature dtype:", original_X.dtype)

print("Processed artifact validation: PASSED")


# -----------------------------------------
# 3. Verify target alignment
# -----------------------------------------

reconstructed_y = loader.label_encoder.transform(
    train_clean["PATHOLOGY"]
)

assert np.array_equal(
    reconstructed_y,
    original_y
), "Training target alignment mismatch."

print("Training target alignment: PASSED")


# -----------------------------------------
# 4. Convert raw evidence into API format
# -----------------------------------------

def convert_raw_patient(row):

    raw_evidences = ast.literal_eval(
        row.EVIDENCES
    )

    patient_evidences = {}

    for item in raw_evidences:

        if "_@_" in item:

            evidence_id, value = item.split(
                "_@_", 1
            )

        else:

            evidence_id = item
            value = True

        metadata = validator.evidence_metadata[
            evidence_id
        ]

        data_type = metadata["data_type"]

        if data_type == "B":

            if value is not True:
                raise ValueError(
                    f"Invalid binary evidence: {item}"
                )

            if evidence_id in patient_evidences:
                raise ValueError(
                    f"Duplicate binary evidence: {item}"
                )

            patient_evidences[evidence_id] = True

        elif data_type == "C":

            if evidence_id in patient_evidences:

                raise ValueError(
                    f"Duplicate categorical evidence: "
                    f"{evidence_id}"
                )

            patient_evidences[evidence_id] = value

        elif data_type == "M":

            patient_evidences.setdefault(
                evidence_id, []
            ).append(value)

        else:

            raise ValueError(
                f"Unsupported evidence type: {data_type}"
            )

    return {
        "age": int(row.AGE),
        "sex": row.SEX,
        "evidences": patient_evidences
    }


# -----------------------------------------
# 5. Generate new feature vectors
# -----------------------------------------

generated_X = np.zeros(
    original_X.shape,
    dtype=np.uint8
)

mismatch_count = 0
mismatched_features = 0
mismatch_examples = []

total_records = len(train_clean)

print("\nFULL ENCODING PARITY VERIFICATION")
print("-" * 50)

for index, row in enumerate(
    train_clean.itertuples(index=False)
):

    patient_input = convert_raw_patient(row)

    validated_patient = validator.validate(
        patient_input
    )

    generated_vector = encoder.encode_original(
        validated_patient
    )

    generated_X[index] = generated_vector

    difference = np.flatnonzero(
        generated_vector != original_X[index]
    )

    if len(difference) > 0:

        mismatch_count += 1
        mismatched_features += len(difference)

        if len(mismatch_examples) < 5:

            mismatch_examples.append({
                "row_index": index,
                "features": [
                    {
                        "feature": encoder.feature_names[i],
                        "expected": int(original_X[index, i]),
                        "generated": int(generated_vector[i])
                    }
                    for i in difference[:10]
                ]
            })

    if (
        (index + 1) % 5000 == 0
        or index + 1 == total_records
    ):

        print(
            f"Verified {index + 1:,} / "
            f"{total_records:,} records"
        )


# -----------------------------------------
# 6. Original feature parity results
# -----------------------------------------

matched_records = total_records - mismatch_count

parity_percentage = (
    matched_records / total_records
) * 100

print("\nORIGINAL FEATURE PARITY")
print("-" * 50)

print("Total records:", total_records)
print("Matched records:", matched_records)
print("Mismatched records:", mismatch_count)
print("Mismatched feature values:", mismatched_features)

print(
    f"Encoding parity: {parity_percentage:.6f}%"
)

if mismatch_examples:

    print("\nMismatch examples:")

    for example in mismatch_examples:

        print(example)

assert mismatch_count == 0, "Encoding parity failed."

assert np.array_equal(
    original_X,
    generated_X
)

print("Original feature parity: PASSED")


# -----------------------------------------
# 7. Retained feature parity
# -----------------------------------------

retained_indices = loader.retained_indices

original_retained = original_X[
    :, retained_indices
]

generated_retained = generated_X[
    :, retained_indices
]

assert original_retained.shape == (49937, 974)

assert np.array_equal(
    original_retained,
    generated_retained
)

print("\nRETAINED FEATURE PARITY")
print("-" * 50)

print(
    "Retained matrix shape:",
    generated_retained.shape
)

print("Retained feature parity: PASSED")


# -----------------------------------------
# 8. Prediction probability parity
# -----------------------------------------

rng = np.random.default_rng(42)

sample_indices = rng.choice(
    total_records,
    size=1000,
    replace=False
)

original_model_input = original_retained[
    sample_indices
].astype(np.float64)

generated_model_input = generated_retained[
    sample_indices
].astype(np.float64)

original_probabilities = loader.model.predict_proba(
    original_model_input
)

generated_probabilities = loader.model.predict_proba(
    generated_model_input
)

assert original_probabilities.shape == (1000, 49)

assert np.isfinite(original_probabilities).all()
assert np.isfinite(generated_probabilities).all()

maximum_difference = np.max(
    np.abs(
        original_probabilities
        - generated_probabilities
    )
)

assert np.allclose(
    original_probabilities,
    generated_probabilities,
    rtol=0,
    atol=1e-12
)

print("\nPREDICTION PROBABILITY PARITY")
print("-" * 50)

print("Compared records:", len(sample_indices))

print(
    "Probability matrix shape:",
    generated_probabilities.shape
)

print(
    "Maximum probability difference:",
    maximum_difference
)

print("Prediction probability parity: PASSED")


# -----------------------------------------
# 9. Final verification summary
# -----------------------------------------

elapsed_time = time.perf_counter() - start_time

print("\n" + "=" * 60)
print("FINAL ENCODING PARITY SUMMARY")
print("=" * 60)

print("Training records verified:", total_records)
print("Original features verified:", 989)
print("Retained features verified:", 974)

print(
    "Original feature values compared:",
    f"{original_X.size:,}"
)

print(
    "Retained feature values compared:",
    f"{original_retained.size:,}"
)

print(
    f"Encoding parity: {parity_percentage:.6f}%"
)

print(
    f"Execution time: {elapsed_time:.2f} seconds"
)

print("Independent test dataset accessed: NO")
print("Model retraining performed: NO")
print("Model modification performed: NO")

print("\nALL ENCODING PARITY CHECKS PASSED")
print("=" * 60)
# Day 5 — Advanced Model Evaluation and Final Model Selection

## Objective

Perform comprehensive evaluation of candidate machine learning models, investigate reliability under incomplete medical evidence, select the final model and evaluate it using the independent DDXPlus test dataset.

## Tasks Completed

- Training and validation generalization analysis.
- Evidence-recording feature ablation experiments.
- Disease-wise classification performance analysis.
- Confusion matrix and misclassification investigation.
- Probability calibration using temperature scaling.
- Robustness testing under incomplete medical evidence.
- Comparative evaluation of five candidate models.
- Final model selection and configuration freezing.
- Independent test dataset evaluation.
- Evaluation report generation and artifact verification.

## Models Evaluated

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- Ablated Logistic Regression

## Final Model Selection

**Selected Model:** Ablated Logistic Regression  
**Model Version:** 1.0.0  
**Dataset:** DDXPlus  
**Disease Classes:** 49  
**Temperature Parameter:** 1.0

The ablated Logistic Regression model was selected based on its classification performance, probability reliability, computational simplicity and robustness under incomplete medical evidence.

Evidence-recording indicators were removed to reduce reliance on potential dataset-specific shortcuts.

## Final Evaluation Results

| Metric | Validation | Independent Test |
|---|---:|---:|
| Accuracy | 99.7394% | 99.6286% |
| Macro F1 | 99.6454% | 99.5273% |
| Top-3 Accuracy | 100% | 100% |
| Log Loss | 0.009419 | 0.011532 |
| Brier Score | 0.004675 | 0.005884 |
| ECE | 0.001580 | 0.001523 |

## Independent Test Summary

- Total test records: 9,963
- Correct predictions: 9,926
- Incorrect predictions: 37
- Disease classes with perfect F1: 37 out of 49
- Minimum disease F1: 91.43%
- Minimum disease recall: 85.91%
- Frozen model integrity: Passed
- Model retraining during test evaluation: None

## Robustness Testing Results

| Evidence Removed | Model Accuracy |
|---|---:|
| 0% | 99.7795% |
| 10% | 99.3986% |
| 25% | 98.7771% |
| 50% | 97.0195% |
| 75% | 93.6047% |

The selected model demonstrated stronger robustness than the evaluated tree-based models under substantial simulated evidence removal.

## Key Findings

- The selected model maintained strong performance on held-out synthetic records.
- Feature ablation improved overall validation performance and robustness.
- Temperature scaling did not improve the selected model sufficiently to justify its application.
- Acute rhinosinusitis remained the weakest disease class.
- The original Logistic Regression model produced fewer high-confidence errors under substantial evidence removal.
- The correct disease appeared among the top three predictions for every independent test record.

## Generated Artifacts

- `ml/notebooks/04_model_evaluation.ipynb`
- `ml/models/final_model_bundle.joblib`
- `ml/models/final_model_config.json`
- `ml/reports/day05/` — 20 CSV reports and one JSON metadata file.

## Limitations

The model was trained and evaluated using synthetic patient records. Its performance on real-world patients remains unknown.

High-confidence incorrect predictions and clinically significant disease misclassifications remain possible. Simulated evidence removal does not fully represent real-world missing medical information.

Model probabilities must not be interpreted as clinically validated disease risks.

The system is intended for research and educational purposes and must not replace professional medical diagnosis.

## Next Steps

- Develop a reusable model inference pipeline.
- Implement patient evidence encoding and input validation.
- Generate ranked differential disease predictions.
- Develop uncertainty handling and safety assessment mechanisms.
- Prepare the model for backend integration.

## Status

Day 5 model development and evaluation completed successfully.
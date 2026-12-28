# Day 04 — Machine Learning Model Development

## Objective

Develop, train and compare multiple machine learning classifiers for medical condition prediction using the preprocessed DDXPlus dataset.

## 1. Environment Preparation

- Verified the Python 3.11 environment.
- Installed and verified XGBoost and LightGBM.
- Confirmed compatibility of the required machine learning libraries.
- Verified system resources: ARM64 architecture, 10 CPU cores and 16 GB RAM.

## 2. Dataset Configuration

| Parameter | Value |
|---|---:|
| Training records | 49,937 |
| Validation records | 9,976 |
| Testing records | 9,963 |
| Total records | 69,876 |
| Input features | 989 |
| Medical conditions | 49 |

The independent testing dataset was reserved for subsequent evaluation.

## 3. Model Development

Six classifiers were developed and evaluated:

- Dummy Classifier — Most Frequent
- Dummy Classifier — Stratified
- Logistic Regression
- Random Forest
- XGBoost
- LightGBM

The dummy classifiers established baseline performance for comparison.

## 4. Validation Performance

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| LightGBM | 99.71% | 0.9966 |
| XGBoost | 99.68% | 0.9956 |
| Random Forest | 99.61% | 0.9951 |
| Logistic Regression | 99.71% | 0.9951 |
| Dummy — Stratified | 2.76% | 0.0207 |
| Dummy — Most Frequent | 6.40% | 0.0025 |

LightGBM achieved the highest validation Macro F1-score and was identified as the leading predictive performance candidate.

## 5. Computational Efficiency

| Model | Training Time (s) | Prediction Time (s) |
|---|---:|---:|
| Logistic Regression | 3.7990 | 0.0214 |
| Random Forest | 4.2816 | 0.1288 |
| XGBoost | 60.5282 | 0.0929 |
| LightGBM | 7.2684 | 0.3793 |

Logistic Regression demonstrated the highest computational efficiency among the four predictive classifiers.

## 6. Feature Importance Analysis

LightGBM gain-based feature importance was evaluated across 989 input features.

- Highest-ranked feature: E_54__RECORDED
- Highest individual feature importance: 2.97%
- Combined importance of the top 10 features: 19.83%

Evidence-recording indicators require further investigation for potential dataset-specific shortcuts.

## 7. Prediction Confidence Analysis

| Model | Mean Confidence | High-Confidence Errors |
|---|---:|---:|
| Logistic Regression | 99.64% | 11 |
| Random Forest | 88.95% | 0 |
| XGBoost | 99.57% | 13 |
| LightGBM | 99.72% | 15 |

High-confidence errors were defined as incorrect predictions with confidence greater than or equal to 90%.

Random Forest produced no high-confidence errors on the validation dataset, although further probability calibration and reliability assessment are required.

## 8. Model Serialization

Four candidate models were serialized using Joblib:

- logistic_regression.joblib
- random_forest.joblib
- xgboost.joblib
- lightgbm.joblib

Saved models were reloaded and verified for prediction consistency, probability consistency, class ordering and input feature dimensions.

## 9. Generated Evaluation Artifacts

- model_comparison.csv
- computational_efficiency.csv
- prediction_audit.csv
- prediction_confidence.csv
- lightgbm_feature_importance.csv
- saved_model_summary.csv
- model_verification.csv
- model_development_metadata.json

Total trained model artifacts: 4

Total evaluation artifacts: 8

Total Day 4 artifacts: 12

## 10. Repository Management

- Updated project dependencies.
- Excluded generated model evaluation reports from version control.
- Preserved reproducible model development code.
- Maintained separation between source code, datasets, trained models and evaluation reports.

## 11. Limitations

- Evaluation was performed on synthetic patient data.
- High validation accuracy does not establish clinical reliability.
- Potential dataset-specific shortcuts require investigation.
- Model probabilities should not be interpreted as clinical risk estimates.
- Independent testing and probability calibration remain pending.

## 12. Final Outcome

All six classifiers were successfully evaluated. Four predictive candidate models and eight evaluation artifacts were saved and verified.

Final model selection remains pending detailed reliability assessment.

**Status: MODEL DEVELOPMENT COMPLETED**

## Next Phase

Detailed model evaluation, probability calibration, feature ablation, robustness testing and final model selection.
# Day 02 – Exploratory Data Analysis

## Objective

Understand the structure, quality, distribution and medical evidence representation of the DDXPlus dataset before developing the machine learning pipeline.

## Tasks Completed

- Configured the Jupyter notebook with the smarthealth Python environment.
- Loaded a subset of 50,000 training records.
- Loaded medical condition and evidence metadata.
- Examined dataset structure and data types.
- Analyzed missing values and duplicate records.
- Visualized patient age and sex distributions.
- Analyzed medical condition distribution and class imbalance.
- Parsed medical evidence strings into Python lists.
- Analyzed evidence frequency and evidence count distribution.
- Mapped evidence IDs to English medical questions.
- Explored binary, categorical and multiple-choice evidence.
- Classified evidence using antecedent metadata.
- Generated a condition–evidence relationship heatmap.
- Documented final EDA observations.

## Key Results

| Metric | Result |
|---|---|
| Training records analyzed | 50,000 |
| Original dataset columns | 6 |
| Medical conditions | 49 |
| Evidence types | 223 |
| Missing values | 0 |
| Exact duplicate records | 63 |
| Average patient age | 39.45 |
| Class imbalance ratio | 217.07 |
| Binary evidence | 208 |
| Categorical evidence | 10 |
| Multiple-choice evidence | 5 |
| Antecedents | 113 |
| Non-antecedents | 110 |
| Unmapped evidence IDs | 0 |

## Challenges Identified

- Significant class imbalance.
- Complex medical evidence representation.
- Default and negative evidence values.
- Duplicate records.
- Potential target leakage from diagnosis-related columns.
- Limitations of simulated medical data.

## Tools and Libraries Used

- Python 3.11
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- JSON
- AST
- Collections

## Deliverables

- `ml/notebooks/01_exploratory_data_analysis.ipynb`
- `docs/day-02.md`

## Next Steps

Develop a reusable data preprocessing and feature engineering pipeline that converts raw medical evidence into structured machine-learning-ready features.

## Status

Exploratory Data Analysis Completed.
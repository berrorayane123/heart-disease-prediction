# Predicting Cardiovascular Disease from Routine Medical Exams

An end-to-end, explainable machine learning project: from raw data to a model that catches **80% of sick patients**, with every prediction explained.

Master 2 in Data Science, Machine Learning course project, Lebanese University.

## Results at a glance

| Metric (test set, 13,713 unseen patients) | Threshold 0.50 | Medical threshold 0.38 |
|---|---|---|
| Accuracy | 73.2% | 72.1% |
| ROC-AUC | 0.803 | 0.803 |
| Recall (sick patients caught) | 68.7% | **79.6%** |
| Precision | 75.0% | 68.8% |
| Sick patients missed | 2,125 | **1,384** |

Lowering the threshold to 0.38 means **741 fewer missed sick patients** for 888 extra check-ups.

## Dataset

[Cardiovascular Disease dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) (Kaggle): 70,000 patients, 11 features from a routine exam (age, gender, height, weight, systolic and diastolic blood pressure, cholesterol, glucose, smoking, alcohol, physical activity) and a binary target `cardio`. Balanced (50/50), no missing values.

## What the project does

1. **Data cleaning**: removed the irrelevant `id` column, 24 duplicated rows and medically impossible values (e.g. blood pressure of 16,020), keeping 97.9% of patients.
2. **Feature engineering**: BMI, pulse pressure, mean arterial pressure, AHA blood-pressure stage, WHO BMI class. An ablation study showed no accuracy gain, but the features make the model easier to explain.
3. **Exploratory analysis**: blood pressure is the strongest factor (22% disease at normal pressure vs 78% in hypertension stage 2).
4. **Statistical tests**: Mann-Whitney U and chi-square, with effect sizes (Cohen's d, Cramér's V).
5. **Modelling**: 7 models compared with stratified 5-fold cross-validation (Logistic Regression, Naive Bayes, KNN, Decision Tree, Random Forest, Gradient Boosting, MLP), with scaling inside pipelines to avoid data leakage.
6. **Tuning and stacking**: randomized search and a stacking ensemble; the simpler tuned Gradient Boosting was kept (Occam's razor).
7. **Medical decision threshold**: 0.38 instead of 0.50, chosen on cross-validated training predictions to reach 80% recall.
8. **Evaluation**: calibration (Brier score 0.180), overfitting check, learning curve, error analysis, and why the data has a ceiling around 73%.
9. **Explainability**: permutation importance, partial dependence and Shapley values coded from scratch.
10. **Fairness check**: performance by gender and age group.

![Disease rate by blood-pressure stage](images/blood_pressure.png)
![Model comparison](images/model_comparison.png)
![Precision / recall trade-off](images/threshold.png)
![Partial dependence](images/partial_dependence.png)

## Repository structure

| File | Content |
|---|---|
| `heart_disease_project.ipynb` | The full notebook, with explanations and outputs |
| `heart_disease_project.py` | The same pipeline as a Python script |
| `cardio.csv` | The dataset |
| `heart_risk_calculator.html` | A small interactive risk calculator (open in a browser) |
| `images/` | Charts used in this README |

## How to run

```bash
pip install -r requirements.txt
jupyter notebook heart_disease_project.ipynb
```

Or run the script: `python heart_disease_project.py`. The full run takes a few minutes (tuning and stacking are the slowest steps).

## Limitations

No ECG or family history in the data, self-reported lifestyle, a single data source, and more errors in younger patients. This is a screening aid to support doctors, not a diagnostic tool.

## Author

Rayane Berro

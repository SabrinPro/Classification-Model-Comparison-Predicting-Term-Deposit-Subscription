# Classification Model Comparison: Predicting Term Deposit Subscription

Comparative performance analysis of four classification algorithms — **Logistic Regression**, **Decision Tree**, **Gaussian Naive Bayes**, and **SVM (RBF kernel)** — on the UCI **Bank Marketing** dataset, to predict whether a customer subscribes to a term deposit after a telephone marketing campaign.

![Model comparison](assets/results_comparison.png)

## Overview

- **Task:** Binary classification (`y`: 0 = no, 1 = yes)
- **Dataset:** [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) — 45,211 rows, 17 columns
- **Models compared:** Logistic Regression, Decision Tree, Gaussian Naive Bayes, SVM (RBF kernel)
- **Evaluation:** One shared, stratified train/test split; 8 metrics (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Specificity, Balanced Accuracy) to properly account for severe class imbalance (88.3% "no" vs. 11.7% "yes")

## Key EDA Findings

1. **Severe class imbalance** — only 5,289 of 45,211 customers (11.7%) subscribed.
2. **`duration` leaks the outcome** — average call duration is more than 2x longer for subscribers, so it is dropped from the feature set to avoid training on information the bank wouldn't have *before* placing the call.
3. **Prior campaign success is the strongest available signal** — customers with `poutcome = success` subscribe 64.7% of the time vs. 9–17% for every other outcome category.
4. **Occupation and life-stage matter** — students (28.7%) and retirees (22.8%) subscribe at roughly 2–3x the overall rate; blue-collar workers subscribe least (7.3%).
5. **Existing debt correlates with lower uptake** — customers with no housing/personal loan subscribe at roughly double the rate of those who have one.
6. Several categorical columns (`poutcome`, `contact`, `education`, `job`) use the literal string `"unknown"` for missing data — kept as its own category rather than imputed or dropped, since it's informative (e.g. `poutcome = unknown` strongly correlates with never having been contacted before).

## Methodology

- **Leakage-safe preprocessing:** a separate `ColumnTransformer` + `Pipeline` per model, since different algorithms need different preprocessing (scaling for Logistic Regression and SVM, none needed for the Decision Tree, dense-scaled input for Gaussian NB). All encoders/scalers are fit only inside `Pipeline

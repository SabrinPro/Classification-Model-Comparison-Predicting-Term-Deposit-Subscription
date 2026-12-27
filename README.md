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

- **Leakage-safe preprocessing:** a separate `ColumnTransformer` + `Pipeline` per model, since different algorithms need different preprocessing (scaling for Logistic Regression and SVM, none needed for the Decision Tree, dense-scaled input for Gaussian NB). All encoders/scalers are fit only inside `Pipeline.fit()` on the training fold — never on the test set.
- **Split:** stratified 80/20 train/test split (`random_state=42`) to preserve the 88.3%/11.7% class ratio in both sets.
- **SVM calibration:** `SVC(probability=True)` is deprecated in recent scikit-learn in favor of `CalibratedClassifierCV(SVC(...), method="sigmoid", cv=3, ensemble=False)`, which performs the same Platt-scaling calibration without libsvm's internal 5-fold refit (~7x faster on this dataset) while keeping the same underlying SVM (`C=1.0`, RBF kernel, `gamma="scale"`).
- **No resampling:** per the project brief, the main experiment uses the original class distribution — no SMOTE, oversampling, or class weighting.
- **Bonus tuning:** `GridSearchCV` (3-fold stratified CV, scored on F1) for Logistic Regression and the Decision Tree, evaluated once on the held-out test set.

## Results

Main comparison (original class distribution, 0.5 decision threshold):

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | PR AUC | Specificity | Balanced Acc. |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.8933 | 0.6632 | 0.1786 | 0.2815 | **0.7717** | **0.4111** | 0.9880 | 0.5833 |
| Decision Tree | 0.8928 | 0.6344 | 0.1985 | 0.3024 | 0.7144 | 0.3201 | 0.9848 | 0.5917 |
| Gaussian NB | 0.8452 | 0.3708 | **0.4641** | **0.4123** | 0.7514 | 0.3500 | 0.8957 | **0.6799** |
| SVM | 0.8931 | **0.6643** | 0.1739 | 0.2757 | 0.7184 | 0.4032 | **0.9884** | 0.5811 |

![Confusion matrices](assets/confusion_matrices.png)

**No single model wins on every metric.** Logistic Regression leads on Accuracy, ROC-AUC and PR-AUC (best for ranking customers by likelihood to subscribe); Gaussian NB leads clearly on Recall, F1 and Balanced Accuracy (best for catching the most subscribers, at the cost of more wasted calls to false positives).

**Bonus — hyperparameter tuning (GridSearchCV, F1-scored):**

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | PR AUC |
|---|---|---|---|---|---|---|
| Logistic Regression (tuned) | 0.8936 | 0.6678 | 0.1805 | 0.2842 | 0.7717 | 0.4109 |
| Decision Tree (tuned) | 0.8905 | 0.5813 | 0.2297 | 0.3293 | 0.7453 | 0.3703 |

## Recommendation

**Logistic Regression** as the primary production model — cheap to train and score, fully interpretable, and the strongest ranking quality (ROC-AUC/PR-AUC), paired with a **lowered decision threshold** (tuned on a validation split) to trade some precision for better recall before deployment. **Gaussian NB** is kept as a fast, high-recall second opinion for flagging additional borderline leads.

## Limitations

- Single train/test split rather than repeated cross-validation.
- No resampling/class-weighting applied in the main experiment (as specified by the brief).
- `pdays = -1` / high "unknown" rate in `poutcome` and `contact` caps how much any model can learn about returning customers specifically.
- No cost data (value of a subscription vs. cost of a call) was available, so results are a relative model comparison rather than a profit-optimal operating point.

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── classification-model-comparison.ipynb
└── assets/
    ├── results_comparison.png
    └── confusion_matrices.png
```

## Getting Started

### 1. Clone and install dependencies

```bash
git clone <your-repo-url>
cd classification-model-comparison
pip install -r requirements.txt
```

### 2. Get the dataset

Download `bank.zip` from the [UCI Bank Marketing page](https://archive.ics.uci.edu/dataset/222/bank+marketing), extract `bank-full.csv`, and place it in a local `data/` folder. Then update the file path in the first data-loading cell of the notebook to point to it, e.g.:

```python
df = pd.read_csv("data/bank-full.csv", sep=";")
```

### 3. Run the notebook

```bash
jupyter notebook classification-model-comparison.ipynb
```

## Dataset Citation

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

## License

Add a license of your choice (e.g. MIT) before publishing — see [choosealicense.com](https://choosealicense.com/) if you're not sure which one fits.

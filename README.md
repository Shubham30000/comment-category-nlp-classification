# Comment Category Prediction — IITM BS Data Science MLP Project (t12026)

![Python](https://img.shields.io/badge/Python-3.12-blue) ![LightGBM](https://img.shields.io/badge/LightGBM-Ensemble-green) ![Kaggle Score](https://img.shields.io/badge/Kaggle%20Score-0.8167-brightgreen) ![Cutoff](https://img.shields.io/badge/Cutoff-0.80-orange)

## Overview

This project is part of the **Diploma Level Machine Learning Practice (MLP) Project** for the IIT Madras BS in Data Science and Applications program (Term t12026). The goal is to build a multi-class text classification model that predicts the **category label (0–3)** assigned to user-generated comments on an online platform.

- **Competition:** [Comment Category Prediction Challenge](https://www.kaggle.com/t/29651a586efd4d448941ba6fa5561e32)
- **Evaluation Metric:** Macro F1 Score
- **Score Cutoff to qualify for Viva:** 0.80
- **My Best Kaggle Score:** **0.8167** ✅
- **Notebook Name:** `[rollno]-notebook-t12026`

---

## Dataset Description

| File | Description |
|---|---|
| `train.csv` | 198,000 rows with features + target `label` |
| `test.csv` | 102,000 rows with features, no label |
| `Sample.csv` | Submission format template |

### Features

| Column | Type | Description |
|---|---|---|
| `comment` | text | Raw text content of the comment |
| `created_date` | datetime | Timestamp when comment was posted |
| `post_id` | int | Unique ID linking comment to a thread |
| `emoticon_1/2/3` | int | Presence of emoticon groups |
| `upvote` / `downvote` | int | User reaction counts |
| `if_1` / `if_2` | int | Internal hidden platform features |
| `race` / `religion` / `gender` | categorical | Identity-related topic detection flags |
| `disability` | bool | Ability-related topic detection flag |
| `label` | int (0–3) | **Target variable** — comment category |

---

## Project Structure
```
├── notebook.ipynb          # Final Kaggle notebook (all milestones)
├── submission.csv          # Best submission file
└── README.md               # This file
```

---

## Milestone Summary

### Milestone 1 — EDA & Baseline
- Loaded and inspected train/test data (198k / 102k rows)
- Identified feature types: numerical, categorical (with 73% missing), boolean, text, datetime
- Key findings:
  - **Label imbalance:** Label 0 = 57.6%, Label 3 = only 2.8%
  - `race`, `religion`, `gender` have ~145k missing values (~73%)
  - Comment lengths are right-skewed; labels 1 & 2 have longer comments
  - TF-IDF on comment text is the most predictive feature
- Visualizations: label distribution, comment length histogram, word count boxplot by label, correlation heatmap, upvote/downvote distributions, monthly comment counts
- Built baseline Logistic Regression model

### Milestone 2 — Linear Models & SGD
- Logistic Regression with `saga` solver, `class_weight='balanced'`, C=1.5 → **Val F1: 0.6400**
- SGD Classifier with `modified_huber` loss → **Val F1: 0.5992**
- Hyperparameter tuning: tested C ∈ {0.5, 1, 2, 5} for LinearSVC

### Milestone 3 — Dimensionality Reduction, NB, KNN, SVM
- **Complement Naive Bayes** (text-only TF-IDF pipeline) → **Val F1: 0.6018**
- **LinearSVC** with balanced class weights → **Val F1: 0.7023**
- **LR + TruncatedSVD** (300 components, dimensionality reduction) → **Val F1: 0.7054**
- Feature selection via `TruncatedSVD` for dense representation

### Milestone 4 — Ensemble & MLP
- **LightGBM** (500 trees) → **Val F1: 0.8149** 🏆
- **XGBoost** (500 trees, hist method) → **Val F1: 0.7876**
- **MLP** (256→128 hidden layers, early stopping) → **Val F1: 0.7278**
- Tuned LightGBM (1000 trees, lower LR, regularization) → **Val F1: 0.8163**

### Milestone 5 — End-to-End Repeat with Insights
- Rebuilt pipeline from scratch with clean feature/column separation
- Added engineered features: `avg_word_len`, `has_url`, `has_numbers`, `upper_ratio`, `vote_ratio`, `hour`
- Fixed train/test column mismatch bug (boosted Kaggle score from 0.619 → **0.8167**)
- Final model retrained and submitted

---

## Model Comparison

| Model | Val Macro F1 |
|---|---|
| **LightGBM (tuned)** | **0.8163** ✅ |
| LightGBM (base) | 0.8149 |
| XGBoost | 0.7876 |
| MLP (Neural Net) | 0.7278 |
| LR + TruncatedSVD | 0.7054 |
| LinearSVC | 0.7023 |
| Logistic Regression | 0.6400 |
| Complement Naive Bayes | 0.6018 |
| SGD Classifier | 0.5992 |

---

## Feature Engineering
```python
# Text features
char_len, word_count, avg_word_len
has_url, has_numbers, upper_ratio
exclamation_count, question_count

# Interaction features
total_emoticons, has_emoticon
vote_diff, vote_sum, vote_ratio

# Date features
month, day, dayofweek, hour, is_weekend

# Categorical (OHE with 'none' imputation)
race, religion, gender

# Boolean
disability → cast to int
```

---

## Final Pipeline
```python
ColumnTransformer([
    ('tfidf', TfidfVectorizer(
        stop_words='english', max_features=50000,
        ngram_range=(1,2), sublinear_tf=True, min_df=3
    ), 'comment'),
    ('cat', OneHotEncoder(handle_unknown='ignore'), ['race','religion','gender']),
    ('num', 'passthrough', numerical_cols)
])
→ LGBMClassifier(
    n_estimators=1000, learning_rate=0.05,
    num_leaves=127, class_weight='balanced',
    subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.1, reg_lambda=0.1
)
```

---

## Key Insights

1. **Text is king:** TF-IDF bigrams alone account for most of the predictive power. Non-text features add ~2–3% F1.
2. **Class imbalance matters:** Using `class_weight='balanced'` significantly improved recall for rare labels (1 and 3).
3. **Column consistency is critical:** A train/test feature mismatch caused Kaggle score to drop from 0.81 (val) to 0.61 (public). Fixing this with explicit `feature_cols` selection resolved it.
4. **LightGBM >> others for sparse text:** Gradient boosting handles high-dimensional sparse TF-IDF matrices much better than linear models at this scale.
5. **Char n-grams are powerful but slow:** `char_wb` TF-IDF with 30k features took 3+ hours on CPU — not feasible within Kaggle session limits.

---

## Libraries Used

`numpy` · `pandas` · `scikit-learn` · `lightgbm` · `xgboost` · `matplotlib` · `seaborn` · `scipy`

> All libraries comply with the allowed list specified in the MLP Project t12026 guidelines.

---

## Results

| Metric | Value |
|---|---|
| Best Validation Macro F1 | 0.8163 |
| **Kaggle Public Score** | **0.8167** |
| Cutoff Required | 0.80 |
| Status | ✅ Eligible for Viva |

---

## How to Run

1. Open the notebook on Kaggle inside the competition
2. Ensure dataset is attached: `comment-category-prediction-challenge`
3. Run all cells top to bottom — the final cell saves `submission.csv`
4. Submit `submission.csv` from the notebook output tab

---

*IIT Madras BS in Data Science and Applications — MLP Project t12026*

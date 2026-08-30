# Grade Predictions Model

A logistic regression model that predicts whether a student will pass or fail based on study hours, sleep hours, and class attendance. The script is built around a specific goal: catching at-risk students, not just maximizing overall accuracy.

## What it does

The script runs end to end and prints a full report to the console:

1. **Loads** student records from `student_data.csv`
2. **Cleans** the data by dropping records with attendance below 50 percent, which are treated as entry errors
3. **Engineers four features** on top of the three raw inputs
4. **Splits** the data 80/20, stratified to preserve the pass/fail ratio
5. **Balances** the training set with SMOTE, since failing students are the minority class
6. **Trains** a logistic regression with `class_weight='balanced'` for additional emphasis on that minority class
7. **Evaluates** with accuracy, AUC-ROC, a confusion matrix, and a full classification report
8. **Reports recall, precision, and F1 specifically for failing students** — the metrics that actually matter for early intervention
9. **Ranks feature importance** by coefficient magnitude
10. **Scores four example student profiles** and flags any predicted failure for intervention

## Features used

| Feature | Type | Description |
|---|---|---|
| `study_hours` | Raw | Hours spent studying |
| `sleep_hours` | Raw | Hours of sleep |
| `attendance` | Raw | Attendance percentage |
| `study_attendance` | Engineered | Study hours weighted by attendance rate |
| `sleep_quality` | Engineered | 1 if sleep falls between 6 and 8 hours, else 0 |
| `high_attendance` | Engineered | 1 if attendance is 90 percent or higher, else 0 |
| `low_study` | Engineered | 1 if study hours are 2 or fewer, else 0 |

The interaction term `study_attendance` is the key idea here: study hours mean less if a student is not in class to begin with.

## Why SMOTE

In most student datasets, far more students pass than fail. A model trained on that imbalance can hit high accuracy by predicting "pass" almost every time while missing nearly every student who needs help. SMOTE synthesizes additional minority-class examples so the model learns the failure pattern, and `class_weight='balanced'` reinforces it. The recall-for-failing-students metric is what verifies this worked.

## Requirements

```bash
pip install pandas numpy scikit-learn imbalanced-learn
```

## Input data

The script expects a file named `student_data.csv` in the same directory. **This file is not included in the repository** and must be supplied.

Required columns:

| Column | Type | Description |
|---|---|---|
| `study_hours` | numeric | Hours spent studying |
| `sleep_hours` | numeric | Hours of sleep per night |
| `attendance` | numeric | Attendance as a percentage, 0–100 |
| `passed` | 0 or 1 | Target variable: 1 if the student passed |

Example:

```csv
study_hours,sleep_hours,attendance,passed
5,7,88,1
2,5,61,0
7,8,96,1
```

## Running it

```bash
python grade-predictions-model.py
```

All output goes to the console. Nothing is written to disk.

## Interpreting the output

- **Model Accuracy** — overall correct predictions. Useful but not the headline number here.
- **Recall for Failing Students** — the share of students who actually failed that the model caught. This is the number to optimize.
- **Precision for Failing Students** — of the students flagged as at risk, how many actually failed. Low precision means wasted intervention effort.
- **Feature Coefficients** — positive values push toward passing, negative toward failing. Magnitude indicates influence.

## Possible next steps

- Persist the trained model with `joblib` so it can be reused without retraining
- Add cross-validation rather than relying on a single train/test split
- Compare against a random forest or gradient boosting baseline
- Tune the classification threshold, since 0.5 is rarely optimal when the cost of a missed at-risk student is high
- Move the hardcoded test cases into a separate prediction script that accepts input from the command line or a CSV

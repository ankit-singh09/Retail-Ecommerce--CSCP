# Churn Model Metrics

Saved model: **Random Forest (tuned)** (target: ROC-AUC >= 0.75)

Selection rule: highest cross-validated ROC-AUC on the training split. The test set is used only for reporting.

Grid search best parameters: `{'max_depth': 6, 'min_samples_leaf': 10}`

|                       |   Precision |   Recall |    F1 |   ROC-AUC |   CV ROC-AUC (mean) |
|:----------------------|------------:|---------:|------:|----------:|--------------------:|
| Logistic Regression   |       0.761 |    0.726 | 0.743 |     0.791 |               0.791 |
| Random Forest         |       0.756 |    0.731 | 0.743 |     0.794 |               0.8   |
| Random Forest (tuned) |       0.77  |    0.739 | 0.754 |     0.801 |               0.805 |

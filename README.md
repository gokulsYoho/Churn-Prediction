# Customer Churn Prediction Project
​
Machine learning project to predict telecom customer churn, compare models, and generate churn probabilities for new customers.
​
## Files in This Repository
* `part1_eda_and_baselines.ipynb` — Exploratory analysis (5 charts), 80/20 split, 4 new features, and 5-fold cross-validation baselines.
* `part2_task1_tuning_comparison.py` — Hyperparameter tuning, ROC comparison chart, business threshold selection, and feature importance chart.
* `predict_new.py` — Loads the saved model and saves predictions with probabilities to `predictions.csv`.
* `report.md` — Detailed one-page summary of the problem, data, method, results, limitations, and recommendations.
​
## How to Run
1. Run all cells in `part1_eda_and_baselines.ipynb`.
2. Run `python part2_task1_tuning_comparison.py`.
3. Run `python predict_new.py`.
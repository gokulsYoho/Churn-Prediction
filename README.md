#### Customer Churn Prediction — One-Page Report
​
#### 1. Problem Statement
​
Customer churn directly reduces recurring telecom revenue, and acquiring new subscribers costs significantly more than retaining existing ones. The objective of this project is to build a machine learning model that identifies high-risk customers before they cancel so the retention team can offer targeted incentives early. 
​
#### 2. Data Overview
​
* **Dataset:** 500 telecom customer records containing tenure, contract type (Month-to-month, One year, Two year), internet service (DSL, Fiber optic, No), technical support, online security, monthly charges, and total charges.
* **Target Balance:** Moderately imbalanced (~32% churned vs. 68% retained), with zero duplicate rows.
* **Validation Strategy:** Held out a stratified 20% test set (100 rows) immediately before exploratory analysis and feature engineering to prevent data leakage.
​
#### 3. Methodology
​
* **Feature Engineering:** Created 4 domain features—tenure_group (New, Mid, Loyal), spend_per_month, service_count (active add-ons), and charge_ratio (monthly-to-total spend).
* **Leak-Free Pipeline:** Used ColumnTransformer and Pipeline (SimpleImputer + StandardScaler for numeric columns; SimpleImputer + OneHotEncoder for categorical columns) so all transformations run strictly inside each 5-fold cross-validation split.
* **Model Comparison & Tuning:** Evaluated Logistic Regression, Random Forest, and XGBoost (handling class imbalance via class_weight="balanced" and scale_pos_weight), tuning the top models with RandomizedSearchCV optimizing roc_auc.
​
#### 4. Results
​
* **Model Performance:** Tuned XGBoost achieved the strongest overall ranking performance on the held-out test set (ROC-AUC ~0.78+), outperforming baseline Logistic Regression and Random Forest.
* **Threshold Optimization:** Lowering the classification threshold below the default 0.50 to achieve at least **75% recall** ensured most at-risk churners were captured while maintaining balanced F1 precision.
* **Key Churn Drivers:** Contract type (Month-to-month), short customer tenure (< 12 months), Fiber optic pricing, lack of Tech Support, and higher monthly spend ratios were the strongest predictors of cancellation.
​
#### 5. Limitations
​
* **Sample Size & Synthetic Scope:** A 500-row dataset limits deep subgroup analysis across niche customer segments.
* **Missing Behavioral Signals:** Real-world indicators such as customer support call frequency, billing disputes, network outages, and competitor promotions were not available.
​
#### 6. Business Recommendations
​
* **Target Early Month-to-Month Users:** Offer discounted 1-year contract upgrades to month-to-month subscribers during their first 6–12 months.
* **Bundle Support Add-Ons:** Include free 3-month trials of Tech Support and Online Security for new Fiber optic customers to reduce early frustration and churn.
* **Automate Weekly Scoring:** Run predict_new.py weekly to flag customers above the chosen probability threshold for proactive outreach by the retention team.

# README 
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
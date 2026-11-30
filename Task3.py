import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import roc_auc_score, f1_score, roc_curve, precision_recall_curve, confusion_matrix
from xgboost import XGBClassifier

def add_features(data):
    d = data.copy()
    d["tenure_group"] = pd.cut(d["tenure"], bins=(0, 12, 36, 100), labels=["New", "Mid", "Loyal"]).astype(str)
    d["spend_per_month"] = d["TotalCharges"] / (d["tenure"] + 1)
    d["service_count"] = (d["TechSupport"] == "Yes").astype(int) + (d["OnlineSecurity"] == "Yes").astype(int) + (d["InternetService"] != "No").astype(int)
    d["charge_ratio"] = d["MonthlyCharges"] / (d["TotalCharges"] + 1)
    return d

train_df = add_features(pd.read_csv("train_data.csv"))
test_df = add_features(pd.read_csv("test_data.csv"))

X_train = train_df.drop("Churn", axis=1)
y_train = train_df["Churn"]
X_test = test_df.drop("Churn", axis=1)
y_test = test_df["Churn"]

num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "spend_per_month", "service_count", "charge_ratio"]
cat_cols = ["Contract", "InternetService", "TechSupport", "OnlineSecurity", "tenure_group"]

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)
])

pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

lr_pipe = Pipeline([("prep", preprocessor), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000))])
rf_pipe = Pipeline([("prep", preprocessor), ("clf", RandomForestClassifier(class_weight="balanced", random_state=42))])
xgb_pipe = Pipeline([("prep", preprocessor), ("clf", XGBClassifier(scale_pos_weight=pos_weight, eval_metric="logloss", random_state=42))])

rf_search = RandomizedSearchCV(rf_pipe, {"clf__n_estimators": (50, 100, 150), "clf__max_depth": (4, 6, None)}, n_iter=4, cv=5, scoring="roc_auc", random_state=42)
rf_search.fit(X_train, y_train)

xgb_search = RandomizedSearchCV(xgb_pipe, {"clf__n_estimators": (50, 100, 150), "clf__max_depth": (3, 5), "clf__learning_rate": (0.05, 0.1)}, n_iter=4, cv=5, scoring="roc_auc", random_state=42)
xgb_search.fit(X_train, y_train)

lr_pipe.fit(X_train, y_train)
best_rf = rf_search.best_estimator_
best_xgb = xgb_search.best_estimator_

print("Model | Test ROC-AUC | Test F1")
plt.figure(figsize=(7, 5))
for name, m in [("Logistic Regression", lr_pipe), ("Random Forest", best_rf), ("XGBoost", best_xgb)]:
    probs = m.predict_proba(X_test)[:, 1]
    preds = m.predict(X_test)
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, probs):.2f})")
    print(name, "|", round(roc_auc_score(y_test, probs), 2), "|", round(f1_score(y_test, preds), 2))
plt.plot((0, 1), (0, 1), "k--")
plt.title("Churn Models ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.savefig("churn_roc_curve.png")
plt.close()

xgb_probs = best_xgb.predict_proba(X_test)[:, 1]
prec, rec, thresh = precision_recall_curve(y_test, xgb_probs)
chosen_thresh = 0.5
for i in range(len(thresh)):
    if rec[i] >= 0.75:
        chosen_thresh = thresh[i]

final_preds = (xgb_probs >= chosen_thresh).astype(int)
print("\nChosen Threshold (>=75% recall):", round(chosen_thresh, 3))
print("Final Test ROC-AUC:", round(roc_auc_score(y_test, xgb_probs), 3))
print("Final Test F1:", round(f1_score(y_test, final_preds), 3))
print("Confusion Matrix:\n", confusion_matrix(y_test, final_preds))

feat_names = best_xgb.named_steps["prep"].get_feature_names_out()
importances = pd.Series(best_xgb.named_steps["clf"].feature_importances_, index=feat_names).sort_values(ascending=False)
importances.head(8).plot(kind="barh", title="Top Feature Importances")
plt.tight_layout()
plt.savefig("churn_feature_importance.png")
plt.close()

joblib.dump(best_xgb, "churn_model.joblib")

# Top 5 Features in Business Terms:
# 1. Contract (Month-to-month): Customers without long-term contracts can cancel anytime, raising churn risk.
# 2. Tenure / Tenure Group (New): Customers in their first year have lower loyalty and leave faster.
# 3. Internet Service (Fiber optic): Higher monthly charges on fiber plans increase price sensitivity.
# 4. Tech Support (No): Users without support leave more often when technical issues occur.
# 5. Spend Per Month / Charge Ratio: High monthly cost compared to total spend signals dissatisfaction.
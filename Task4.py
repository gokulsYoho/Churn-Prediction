import joblib
import pandas as pd

def add_features(data):
    d = data.copy()
    d["tenure_group"] = pd.cut(d["tenure"], bins=(0, 12, 36, 100), labels=["New", "Mid", "Loyal"]).astype(str)
    d["spend_per_month"] = d["TotalCharges"] / (d["tenure"] + 1)
    d["service_count"] = (d["TechSupport"] == "Yes").astype(int) + (d["OnlineSecurity"] == "Yes").astype(int) + (d["InternetService"] != "No").astype(int)
    d["charge_ratio"] = d["MonthlyCharges"] / (d["TotalCharges"] + 1)
    return d

model = joblib.load("churn_model.joblib")
new_df = pd.read_csv("new_customers.csv")
X_new = add_features(new_df)

new_df["churn_probability"] = model.predict_proba(X_new)[:, 1].round(4)
new_df["predicted_churn"] = (new_df["churn_probability"] >= 0.40).astype(int)
new_df.to_csv("predictions.csv", index=False)
print("Saved predictions.csv")
  
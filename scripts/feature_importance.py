import pandas as pd
import joblib
import matplotlib.pyplot as plt

df = pd.read_csv("data/patient_data.csv")

X = df.drop("DEATH_EVENT", axis=1)

model = joblib.load(
    "models/patient_model.pkl"
)

importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance)

plt.figure(figsize=(10,6))

plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.title(
    "Feature Importance"
)

plt.tight_layout()
plt.show()
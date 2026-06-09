import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/patient_data.csv")

# Features only
X = df.drop("DEATH_EVENT", axis=1)

# Load trained model
model = joblib.load(
    "models/patient_model.pkl"
)

# Create explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer.shap_values(X)

print("Generating SHAP Summary Plot...")

# Global Feature Importance
shap.summary_plot(
    shap_values,
    X,
    show=True
)
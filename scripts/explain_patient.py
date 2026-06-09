import pandas as pd
import joblib
import shap

df = pd.read_csv(
    "data/patient_data.csv"
)

X = df.drop(
    "DEATH_EVENT",
    axis=1
)

model = joblib.load(
    "models/patient_model.pkl"
)

explainer = shap.TreeExplainer(
    model
)

patient = X.iloc[[0]]

prediction = model.predict(patient)

probability = model.predict_proba(
    patient
)[0][1]

print(
    "Prediction:",
    prediction[0]
)

print(
    "Probability:",
    probability
)

shap_values = explainer.shap_values(
    patient
)

shap.force_plot(
    explainer.expected_value,
    shap_values,
    patient,
    matplotlib=True
)
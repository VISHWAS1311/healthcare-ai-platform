from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(
    title="Healthcare AI API"
)

model = joblib.load(
    "models/patient_model.pkl"
)

class PatientData(BaseModel):

    age: float
    anaemia: int
    creatinine_phosphokinase: float
    diabetes: int
    ejection_fraction: float
    high_blood_pressure: int
    platelets: float
    serum_creatinine: float
    serum_sodium: float
    sex: int
    smoking: int
    time: float

@app.get("/")
def home():

    return {
        "message":
        "Healthcare AI Running"
    }

@app.post("/predict")
def predict(data: PatientData):

    features = np.array([
        [
            data.age,
            data.anaemia,
            data.creatinine_phosphokinase,
            data.diabetes,
            data.ejection_fraction,
            data.high_blood_pressure,
            data.platelets,
            data.serum_creatinine,
            data.serum_sodium,
            data.sex,
            data.smoking,
            data.time
        ]
    ])

    prediction = model.predict(features)[0]

    probability = model.predict_proba(features)[0][1]

    if probability < 0.3:
        risk = "LOW"
        recommendation = "Continue regular monitoring."
    elif probability < 0.7:
        risk = "MEDIUM"
        recommendation = "Increase monitoring frequency and review patient condition."
    else:
        risk = "HIGH"
        recommendation = "Immediate clinical review recommended."

    return {
        "prediction": int(prediction),
        "probability": round(float(probability), 4),
        "risk": risk,
        "recommendation": recommendation,
        "patient_summary": {
            "age": data.age,
            "ejection_fraction": data.ejection_fraction,
            "serum_creatinine": data.serum_creatinine,
            "serum_sodium": data.serum_sodium
        }
    }
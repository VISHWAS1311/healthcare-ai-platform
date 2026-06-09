from kafka import KafkaConsumer
from clinical_summary import generate_summary

from sqlalchemy import create_engine
from sqlalchemy import text

import json
import joblib
import numpy as np

# Load model
model = joblib.load(
    "models/patient_model.pkl"
)

# PostgreSQL Connection
engine = create_engine(
    "postgresql://localhost/healthcare_ai"
)

# Kafka Consumer
consumer = KafkaConsumer(
    "patient-stream",
    bootstrap_servers="localhost:9092",
    auto_offset_reset="earliest",
    group_id="healthcare-group",
    value_deserializer=lambda x:
    json.loads(x.decode("utf-8"))
)

print("Listening for patients...")

for msg in consumer:

    data = msg.value

    features = np.array([
        [
            data["age"],
            data["anaemia"],
            data["creatinine_phosphokinase"],
            data["diabetes"],
            data["ejection_fraction"],
            data["high_blood_pressure"],
            data["platelets"],
            data["serum_creatinine"],
            data["serum_sodium"],
            data["sex"],
            data["smoking"],
            data["time"]
        ]
    ])

    prediction = model.predict(features)[0]

    probability = model.predict_proba(features)[0][1]

    if probability < 0.3:
        risk = "LOW"
    elif probability < 0.7:
        risk = "MEDIUM"
    else:
        risk = "HIGH"

    # Generate Summary
    summary = generate_summary(
        risk,
        data["age"],
        data["ejection_fraction"],
        data["serum_creatinine"]
    )

    # Save to PostgreSQL
    with engine.connect() as conn:

        conn.execute(
            text(
                """
                INSERT INTO predictions
                (
                    age,
                    probability,
                    risk,
                    prediction
                )
                VALUES
                (
                    :age,
                    :probability,
                    :risk,
                    :prediction
                )
                """
            ),
            {
                "age": data["age"],
                "probability": float(probability),
                "risk": risk,
                "prediction": int(prediction)
            }
        )

        conn.commit()

    print("\n====================================")
    print("PATIENT DETERIORATION ALERT")
    print("====================================")

    print("Age:", data["age"])
    print("Risk:", risk)
    print("Probability:", round(float(probability), 4))

    print("\nCLINICAL SUMMARY")
    print(summary)

    print("\nSaved to PostgreSQL")
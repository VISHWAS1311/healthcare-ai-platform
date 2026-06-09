from kafka import KafkaProducer
import json
import random
import time

producer = KafkaProducer(
    bootstrap_servers="localhost:9092",
    value_serializer=lambda v:
    json.dumps(v).encode("utf-8")
)

while True:

    patient = {
        "age": random.randint(40,90),
        "anaemia": random.randint(0,1),
        "creatinine_phosphokinase": random.randint(20,8000),
        "diabetes": random.randint(0,1),
        "ejection_fraction": random.randint(15,70),
        "high_blood_pressure": random.randint(0,1),
        "platelets": random.randint(100000,500000),
        "serum_creatinine": round(random.uniform(0.5,6.0),2),
        "serum_sodium": random.randint(120,150),
        "sex": random.randint(0,1),
        "smoking": random.randint(0,1),
        "time": random.randint(1,300)
    }

    producer.send(
        "patient-stream",
        patient
    )

    print("Sent:", patient)

    time.sleep(5)
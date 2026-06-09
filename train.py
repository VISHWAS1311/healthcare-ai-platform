import pandas as pd
import joblib
import mlflow

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from xgboost import XGBClassifier

# Load dataset
df = pd.read_csv("data/patient_data.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# Features and Target
X = df.drop("DEATH_EVENT", axis=1)
y = df["DEATH_EVENT"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# MLflow Experiment
mlflow.set_experiment(
    "patient_deterioration_prediction"
)

with mlflow.start_run():

    # Model
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )

    # Train
    model.fit(X_train, y_train)

    # Predictions
    pred = model.predict(X_test)
    pred_proba = model.predict_proba(X_test)[:, 1]

    # Metrics
    accuracy = accuracy_score(y_test, pred)
    auc = roc_auc_score(y_test, pred_proba)

    print("\n========================")
    print("MODEL PERFORMANCE")
    print("========================")

    print(f"Accuracy : {accuracy:.4f}")
    print(f"ROC AUC  : {auc:.4f}")

    print("\nClassification Report")
    print(classification_report(y_test, pred))

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, pred))

    # MLflow Logging
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", 5)
    mlflow.log_param("learning_rate", 0.05)

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("roc_auc", auc)

    # Save Model
    joblib.dump(
        model,
        "models/patient_model.pkl"
    )

print("\nModel Saved Successfully!")
print("Location: models/patient_model.pkl")
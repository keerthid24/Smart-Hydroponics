import pandas as pd
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.covariance import EllipticEnvelope


# Load dataset
df = pd.read_csv("dataset/hydroponic_data.csv")

# Select input features
features = ["pH", "EC", "Temperature", "Humidity"]

X = df[features]

# Handle missing values
X = X.fillna(X.median())

# Create models folder
os.makedirs("models", exist_ok=True)


# Define four ML algorithms
models = {

    "Isolation Forest": Pipeline([
        ("scaler", StandardScaler()),
        ("model", IsolationForest(
            contamination=0.05,
            random_state=42
        ))
    ]),

    "Local Outlier Factor": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LocalOutlierFactor(
            contamination=0.05,
            novelty=True
        ))
    ]),

    "One-Class SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", OneClassSVM(
            nu=0.05,
            kernel="rbf",
            gamma="scale"
        ))
    ]),

    "Elliptic Envelope": Pipeline([
        ("scaler", StandardScaler()),
        ("model", EllipticEnvelope(
            contamination=0.05,
            random_state=42
        ))
    ])

}


# Train and save all models
for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X)

    predictions = model.predict(X)

    anomalies = (predictions == -1).sum()

    normal = (predictions == 1).sum()

    filename = name.lower().replace(" ", "_") + "_model.pkl"

    joblib.dump(model, os.path.join("models", filename))

    print("Normal readings:", normal)
    print("Anomalies detected:", anomalies)
    print("Model saved:", filename)


print("\nAll four ML algorithms trained successfully!")
import pandas as pd
import matplotlib.pyplot as plt
import os
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.covariance import EllipticEnvelope


# Load dataset
df = pd.read_csv("dataset/hydroponic_data.csv")

features = ["pH", "EC", "Temperature", "Humidity"]

X = df[features].fillna(df[features].median())

# Split dataset
X_train, X_test = train_test_split(
    X, test_size=0.2, random_state=42
)

# Define algorithms
models = {

    "Isolation Forest": IsolationForest(
        contamination=0.05,
        random_state=42
    ),

    "Local Outlier Factor": LocalOutlierFactor(
        contamination=0.05,
        novelty=True
    ),

    "One-Class SVM": OneClassSVM(
        nu=0.05,
        kernel="rbf"
    ),

    "Elliptic Envelope": EllipticEnvelope(
        contamination=0.05,
        random_state=42
    )
}

results = []

# Train and compare
for name, algorithm in models.items():

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", algorithm)
    ])

    start = time.time()

    model.fit(X_train)

    predictions = model.predict(X_test)

    end = time.time()

    anomalies = (predictions == -1).sum()
    normal = (predictions == 1).sum()

    results.append({
        "Algorithm": name,
        "Normal": normal,
        "Anomalies": anomalies,
        "Detection Rate (%)": round(
            anomalies / len(X_test) * 100, 2
        ),
        "Time (seconds)": round(end - start, 4)
    })

# Create results table
result_df = pd.DataFrame(results)

print("\nMACHINE LEARNING ALGORITHM COMPARISON")
print(result_df.to_string(index=False))

# Save results
os.makedirs("graphs", exist_ok=True)

result_df.to_csv(
    "graphs/model_comparison.csv",
    index=False
)

# Generate graph
plt.figure(figsize=(10, 5))

plt.bar(
    result_df["Algorithm"],
    result_df["Anomalies"]
)

plt.title("Comparison of Four ML Algorithms")
plt.xlabel("ML Algorithms")
plt.ylabel("Anomalies Detected")

plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig("graphs/model_comparison.png")

plt.show()

print("\nComparison completed successfully!")
print("Results saved in graphs folder.")
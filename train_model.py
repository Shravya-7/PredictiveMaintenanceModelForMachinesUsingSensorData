
import pandas as pd
import joblib
import sys

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import recall_score, precision_score

# Select dataset
# data_file = sys.argv[1] if len(sys.argv) > 1 else "fake_data.csv"

data_file = "ai4i2020.csv"
df = pd.read_csv(data_file)

# Input features
features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[features]
y = df["Machine failure"]

# Prepare categorical and numerical data
preprocessor = ColumnTransformer([
    ("type", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
    ("numbers", "passthrough", features[1:])
])

# Create model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    ))
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model.fit(X_train, y_train)

# Get probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# Check different thresholds
results = []

for threshold in [0.50, 0.40, 0.30, 0.20]:
    predictions = (probabilities >= threshold).astype(int)

    recall = recall_score(y_test, predictions, zero_division=0)
    precision = precision_score(y_test, predictions, zero_division=0)

    results.append(
        f"Threshold: {threshold:.2f}\n"
        f"Recall: {recall:.4f}\n"
        f"Precision: {precision:.4f}\n"
    )

# Train on the complete dataset
model.fit(X, y)

# Save model
joblib.dump(model, "model.joblib")

# Save results
with open("t1_results.txt", "w") as file:
    file.write(f"Data source: {data_file}\n")
    file.write("\n".join(results))

print("Model trained successfully!")
print("Model saved as model.joblib")
print("\nModel performance:")

for result in results:
    print(result)

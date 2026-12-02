import pandas as pd
import os

# Dataset file
DATA_FILE = "ai4i2020.csv"

# Sensor columns
SENSORS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# Load dataset
if not os.path.exists(DATA_FILE):
    print("Error: CSV file not found!")
    print("Place ai4i2020.csv in the same folder as this Python file.")

else:
    df = pd.read_csv(DATA_FILE)

    # Check required columns
    missing = [c for c in SENSORS if c not in df.columns]

    if missing:
        print("Missing columns:", missing)

    else:
        # Calculate sensor thresholds
        high = {
            c: df[c].quantile(0.90)
            for c in SENSORS
        }

        typical = {
            c: df[c].median()
            for c in SENSORS
        }

        # Risk classification
        def risk_label(prob):
            if prob >= 0.50:
                return "High"
            elif prob >= 0.20:
                return "Medium"
            else:
                return "Low"

        # Suggested action
        def suggested_action(label):
            actions = {
                "High": "Inspect this machine as soon as possible.",
                "Medium": "Schedule an inspection soon and monitor readings.",
                "Low": "No action needed. Continue normal monitoring."
            }

            return actions.get(label, "Invalid risk label")

        # Identify unusually high readings
        def high_readings(row):
            notes = []

            for c in SENSORS:
                value = float(row[c])

                if value > high[c]:
                    notes.append(
                        f"{c} is unusually high "
                        f"({value:.2f} vs typical {typical[c]:.2f})"
                    )

            return notes

        # Display results
        print("Dataset loaded successfully!")
        print("Total records:", len(df))

        probability = 0.65

        label = risk_label(probability)

        print("\nFailure Probability:", probability)
        print("Risk Level:", label)

        print("\nSuggested Action:")
        print(suggested_action(label))

        sample_row = df.iloc[0].to_dict()

        print("\nSensor Readings:")
        readings = high_readings(sample_row)

        if readings:
            for note in readings:
                print(note)
        else:
            print("No unusually high sensor readings found.")
            
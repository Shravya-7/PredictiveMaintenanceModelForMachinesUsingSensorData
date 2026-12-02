
import pandas as pd
import numpy as np

np.random.seed(42)

n = 1000

air = np.round(np.random.normal(300, 2, n), 1)
process = np.round(air + np.random.normal(10, 1.5, n), 1)
speed = np.random.randint(1200, 2800, n)
torque = np.round(np.random.normal(40, 10, n).clip(5, 75), 1)
wear = np.random.randint(0, 251, n)
machine_type = np.random.choice(["L", "M", "H"], n)

risk = (
    (wear > 200) * 0.20
    + (torque > 60) * 0.25
    + (speed < 1300) * 0.20
    + (air > 303) * 0.15
    + (process > 312) * 0.10
)

probability = np.clip(0.02 + risk, 0.02, 0.85)
failure = np.random.binomial(1, probability)

df = pd.DataFrame({
    "Type": machine_type,
    "Air temperature [K]": air,
    "Process temperature [K]": process,
    "Rotational speed [rpm]": speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": wear,
    "Machine failure": failure
})

df.to_csv("fake_data.csv", index=False)

print("Fake dataset created successfully!")
print(df.head())

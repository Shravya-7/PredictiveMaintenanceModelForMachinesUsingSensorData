# Predictive Maintenance Model for Machines Using Sensor Data

## Overview

This project predicts machine maintenance risks using sensor readings and machine learning.

The system analyzes sensor data, predicts failure probability, and classifies machines into:

- Low Risk
- Medium Risk
- High Risk

The application is built using Streamlit and Scikit-learn.

---

## Features

- Machine failure risk prediction
- Risk classification
- Maintenance recommendations
- Sensor reading analysis
- Interactive web interface

---

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib

---

## Installation

### Clone the repository

```bash
git clone https://github.com/Shravya-7/PredictiveMaintenanceModelForMachinesUsingSensorData.git
```

### Move into the project directory

```bash
cd PredictiveMaintenanceModelForMachinesUsingSensorData
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

Run:

```bash
streamlit run app.py
```

---

## Project Files

- `app.py` → Streamlit application
- `train_model.py` → Model training script
- `model.joblib` → Saved model
- `helpers.py` → Risk labels and explanations
- `requirements.txt` → Dependencies

---

## How It Works

1. User enters sensor readings.
2. Model predicts machine failure probability.
3. System assigns risk level.
4. Recommendations are displayed.

---

## Dataset

Machine sensor data is used to train the predictive maintenance model.

---

## Limitations

- Dependent on training data quality.
- Predictions are estimates.
- Not a replacement for professional maintenance decisions.

---

## Future Improvements

- Real-time IoT integration
- Advanced machine learning models
- Historical trend tracking

---

## Team Contributions

### T1

Dataset preparation and model training

### T2

Streamlit application development

### T3

Risk labels and sensor analysis logic

### T4

Documentation, README, presentation, and demo video

---

## Model Performance

- Dataset Source: AI4I 2020 Predictive Maintenance Dataset (ai4i2020.csv)

### Thresholds Evaluated

- 0.50
- 0.40
- 0.30
- 0.20

### Model Used

- Random Forest Classifier
- 100 Estimators
- Class Weight: Balanced
- Random State: 42

## Model Performance

### Dataset Source

- AI4I 2020 Predictive Maintenance Dataset (ai4i2020.csv)

### Thresholds Evaluated

| Threshold | Recall | Precision |
|------------|---------|-----------|
| 0.50 | 0.6765 | 0.7541 |
| 0.40 | 0.7353 | 0.5747 |
| 0.30 | 0.8382 | 0.5000 |
| 0.20 | 0.8676 | 0.3758 |

### Selected Model

- Random Forest Classifier
- 100 Estimators
- Class Weight: Balanced
- Random State: 42

### Observation

As the threshold decreases, recall increases while precision decreases. A threshold of 0.50 provides the highest precision, while a threshold of 0.20 provides the highest recall.

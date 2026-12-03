#PH - placeholder
import streamlit as st
import pandas as pd
import joblib
import train_model
from train_model import df
from Logic import risk_label, suggested_action, high_readings

st.set_page_config(page_title="Machine Risk Checker")
st.title("Machine Failure Risk Checker")
st.write("Set the sensor readings to see how risky this machine is.")

model = joblib.load("model.joblib")
# st.write(model)

#Slider range 
machine_type = st.selectbox("Machine Type", ["Low quality variant [L]", "Medium quality variant [M]", "High quality variant [H]"])

st.subheader("Sensor Readings")
with st.expander("Manual Sensor Entry"):
    air = st.number_input("Air temperature [K]",
                    float(df["Air temperature [K]"].min()),
                    float(df["Air temperature [K]"].max()),
                    float(df["Air temperature [K]"].mean())
    )
    process = st.number_input("Process temperature [K]",
                    float(df["Process temperature [K]"].min()),
                    float(df["Process temperature [K]"].max()),
                    float(df["Process temperature [K]"].mean())
    )
    speed = st.number_input("Rotational speed [rpm]", 
                    float(df["Rotational speed [rpm]"].min()),
                    float(df["Rotational speed [rpm]"].max()),
                    float(df["Rotational speed [rpm]"].mean())
    )
    torque = st.number_input("Torque [Nm]",
                    float(df["Torque [Nm]"].min()),
                    float(df["Torque [Nm]"].max()),
                    float(df["Torque [Nm]"].mean())
    )
    wear = st.number_input("Tool wear [min]", 
                    float(df["Tool wear [min]"].min()),
                    float(df["Tool wear [min]"].max()),
                    float(df["Tool wear [min]"].mean())
    )

row = {
    "Type": machine_type,
    "Air temperature [K]": air,
    "Process temperature [K]": process,
    "Rotational speed [rpm]": speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": wear,
}

input_df = pd.DataFrame([row]).reindex(columns=model.feature_names_in_, fill_value=0)
# st.write(model.feature_names_in_)
# st.write(input_df)
prob = model.predict_proba(input_df)[0][1]
label = risk_label(prob)

st.metric("Failure risk", f"{prob*100:.0f}%")
if label == "High":
    st.error("Risk level: HIGH")
elif label == "Medium":
    st.warning("Risk level: MEDIUM")
else:
    st.success("Risk level: LOW")

st.write("**Suggested action:**", suggested_action(label))
st.write("**Readings that stand out:**")
notes = high_readings(row)
if notes:
    for n in notes:
        st.write("-", n)
else:
    st.write("No single reading is unusually high.")

st.write(
    "An unusual reading does not necessarily imply imminent failure. "
    "The prediction is based on all sensor values together."
)

with st.expander("What does the model pay attention to overall?"):
    rf = model.named_steps["classifier"]
    feature_names = model.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    importance = pd.Series(
        rf.feature_importances_,
        index=feature_names
    )

    st.bar_chart(importance.sort_values())
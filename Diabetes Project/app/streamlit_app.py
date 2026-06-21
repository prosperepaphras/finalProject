import streamlit as st
import pandas as pd
import joblib
#Load Model and Scaler
ensemble = joblib.load("models/soft_voting_ensemble.pkl")

scaler = joblib.load("models/scaler.pkl")


# App Title 
st.title("Diabetes Risk Stratification System")

st.write(
    """
    This system uses a Soft Voting Ensemble of
    Logistic Regression, KNN, Random Forest,
    and SVM to predict diabetes risk.
    """
)
#Create Input Fields
pregnancies = st.number_input(
    "Pregnancies",
    min_value=0,
    max_value=20,
    value=0
)

glucose = st.number_input(
    "Glucose",
    min_value=0.0,
    value=120.0
)

blood_pressure = st.number_input(
    "Blood Pressure",
    min_value=0.0,
    value=70.0
)

skin_thickness = st.number_input(
    "Skin Thickness",
    min_value=0.0,
    value=20.0
)

insulin = st.number_input(
    "Insulin",
    min_value=0.0,
    value=80.0
)

bmi = st.number_input(
    "BMI",
    min_value=0.0,
    value=25.0
)

dpf = st.number_input(
    "Diabetes Pedigree Function",
    min_value=0.0,
    value=0.5
)

age = st.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=30
)

#Risk Stratification Function
def risk_level(prob):

    if prob <= 0.30:
        return "Low Risk"

    elif prob <= 0.60:
        return "Moderate Risk"

    else:
        return "High Risk"

#Prediction Button

if st.button("Predict Risk"):
    
    input_data = pd.DataFrame({
    "Pregnancies": [pregnancies],
    "Glucose": [glucose],
    "BloodPressure": [blood_pressure],
    "SkinThickness": [skin_thickness],
    "Insulin": [insulin],
    "BMI": [bmi],
    "DiabetesPedigreeFunction": [dpf],
    "Age": [age]
})
    #Scale Input 
    input_scaled = scaler.transform(input_data)

    #Predict
    prediction = ensemble.predict(input_scaled)[0]

    probability = ensemble.predict_proba(
    input_scaled
    )[0][1]

    risk = risk_level(probability)

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Diabetic")
    else:
        st.success("Non-Diabetic")

    st.write(
        f"Probability of Diabetes: {probability:.2%}"
    )
                                                        
    st.write(
        f"Risk Level: {risk}"
    )
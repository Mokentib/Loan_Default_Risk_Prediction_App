import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Loan Default Risk Checker", page_icon="🏦")
st.title("🏦 Loan Default Risk Checker")
st.write("Decision-support prototype ONLY. Not a production credit score. A loan officer must review every decision.")

@st.cache_resource
def load_model():
    return joblib.load('random_forest_pipeline.pkl')
model = load_model()

st.subheader("Applicant Details (at application time)")
with st.form("loan_form"):
    col1, col2 = st.columns(2)
    with col1:
        income = st.number_input("Income (0.0 - 1.0)", min_value=0.0, max_value=1.0, value=0.50, step=0.01)
        age = st.number_input("Age", min_value=21, max_value=80, value=35, step=1)
        experience = st.number_input("Experience (years)", min_value=0, max_value=50, value=5, step=1)
        job_yrs = st.number_input("Years in Current Job", min_value=0, max_value=50, value=3, step=1)
        house_yrs = st.number_input("Years in Current House", min_value=0, max_value=50, value=5, step=1)
    with col2:
        married = st.selectbox("Married / Single", ["Married", "Single"])
        house_own = st.selectbox("House Ownership", ["Owned", "Rented", "Norent"])
        car_own = st.selectbox("Car Ownership", ["Yes", "No"])
        profession = st.selectbox("Profession", ["Engineer", "Teacher", "Doctor", "Lawyer", "Accountant", "Business", "Other"])
    submitted = st.form_submit_button("Predict Default Risk")

if submitted:
    if job_yrs > experience + 1:
        st.error("Years in Current Job cannot be much greater than total Experience.")
        st.stop()
    if house_yrs > age:
        st.error("Years in Current House cannot be greater than Age.")
        st.stop()
    try:
        job_stability = job_yrs / (experience + 1)
        house_stability = min(house_yrs / age, 1.0)
        input_data = pd.DataFrame([{
            'Income': income, 'Age': age, 'Experience': experience,
            'CURRENT_JOB_YRS': job_yrs, 'CURRENT_HOUSE_YRS': house_yrs,
            'Job_Stability': job_stability, 'House_Stability': house_stability,
            'Married/Single': married, 'House_Ownership': house_own,
            'Car_Ownership': car_own, 'Profession': profession
        }])
        proba = model.predict_proba(input_data)[0, 1]
        st.subheader("Result")
        st.metric("Estimated Probability of Default", f"{proba:.1%}")
        if proba < 0.20:
            st.success("🟢 LOW RISK - Standard review. Probability < 20%.")
        elif proba < 0.50:
            st.warning("🟡 MEDIUM RISK - Extra review recommended. Probability 20-50%.")
        else:
            st.error("🔴 HIGH RISK - Senior review required. Probability >= 50%. Do NOT auto-reject.")
        st.caption("Random Forest pipeline, ROC-AUC 0.77 on test set. Threshold 0.5. Prototype only.")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
st.caption("No personal banking records or sensitive data are stored.")

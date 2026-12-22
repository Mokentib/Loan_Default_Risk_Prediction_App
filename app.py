import streamlit as st
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Loan Default Risk Prediction", layout="centered")
st.title("🏦 Loan Default Risk Prediction")
st.write("Enter applicant details to predict default risk. Model trains automatically on startup.")

@st.cache_resource
def train_models():
    df = pd.read_csv("CSE bank data project 1.csv")
    # Find target column
    target = None
    for c in df.columns:
        if "default" in c.lower():
            target = c
            break
    if target is None:
        target = df.columns[-1]
    # Drop ID-like columns
    drop_cols = [c for c in df.columns if c.lower() in ["id","customer_id","loan_id","customer id"]]
    X = df.drop(columns=[target] + drop_cols, errors="ignore")
    y = df[target]
    # Clean target: map Yes/No, True/False, 1/0
    if y.dtype == object:
        y = y.astype(str).str.strip().str.lower().map({"yes":1,"true":1,"1":1,"no":0,"false":0,"0":0}).fillna(y)
    y = y.astype(int)
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = X.select_dtypes(exclude=[np.number]).columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])
    lr = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])
    rf = Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))])
    lr.fit(X, y)
    rf.fit(X, y)
    return X, lr, rf, num, cat

try:
    X, lr_model, rf_model, num_cols, cat_cols = train_models()
except Exception as e:
    st.error(f"Training failed: {e}")
    st.stop()

st.sidebar.header("Model")
choice = st.sidebar.selectbox("Choose model", ["Logistic Regression", "Random Forest"])
model = lr_model if choice == "Logistic Regression" else rf_model

st.subheader("Applicant Details")
inputs = {}
for c in X.columns:
    if c in num_cols:
        med = float(X[c].median())
        mn, mx = float(X[c].min()), float(X[c].max())
        inputs[c] = st.number_input(c, value=med, min_value=mn, max_value=mx)
    else:
        opts = sorted(X[c].dropna().astype(str).unique().tolist())
        inputs[c] = st.selectbox(c, opts)

if st.button("Predict", type="primary"):
    row = pd.DataFrame([inputs])
    prob = model.predict_proba(row)[0, 1]
    pred = int(prob >= 0.5)
    st.metric("Default Probability", f"{prob:.1%}")
    if pred == 1:
        st.error("⚠️ HIGH RISK - Likely to Default")
    else:
        st.success("✅ LOW RISK - Unlikely to Default")
    st.progress(prob)

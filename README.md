# Loan Default Risk Prediction App

**Student Name:** Bontle
**Live App:** https://loan-default-risk-prediction-app-bontle.streamlit.app/

## 1. Problem Statement
Banks lose money when customers fail to repay loans. Currently, loan officers assess risk manually, which is slow and inconsistent. This project builds a data-driven tool that predicts the probability that a loan applicant will default, to support faster, fairer, and more consistent lending decisions.

## 2. Project Objectives
- Predict whether a loan applicant will default (1 = default, 0 = repay)
- Identify the most important factors that drive default
- Compare machine learning models and select the best one
- Deploy the best model as a live, user-friendly web app for loan officers

## 3. Dataset Description and Source
**Source:** Bank loan applications dataset (provided for coursework)

**Target Variable:** `Default`

**Default Rate:** ~12% defaulted, ~88% repaid (class imbalance)

**Features Used:**
- Demographic: Age, Income, Experience, Married/Single, Profession, CITY, STATE
- Ownership: House_Ownership, Car_Ownership
- Employment: CURRENT_JOB_YRS, CURRENT_HOUSE_YRS
- Loan: Loan Amount, Loan Tenure

## 4. Project Methodology
1. Exploratory Data Analysis (EDA)
2. Preprocessing: Handled missing values, removed duplicates, encoded categorical variables
3. Feature Engineering: Created **Loan-to-Income Ratio = Loan Amount / Income**
4. Train-Test Split: 80% Train / 20% Test with stratification
5. Model Training & Evaluation
6. Deployment with Streamlit

## 5. Tools and Technologies Used
- Language: Python
- Libraries: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
- Web App: Streamlit
- Development: Google Colab, VS Code
- Deployment: Streamlit Cloud
- Version Control: GitHub

## 6. Machine Learning Algorithms Implemented
1. Logistic Regression - Baseline model
2. Random Forest Classifier (200 trees) - Final selected model

## 7. Model Evaluation Results

| Model | ROC-AUC | Average Precision (AP) |
| :--- | :--- | :--- |
| Logistic Regression | 0.56 | 0.15 |
| **Random Forest** | **0.77** | **0.36** |

**ROC Curve:** Logistic Regression (0.56) is barely better than random guessing (0.50). Random Forest (0.77) separates defaulters from non-defaulters much better.

**Precision-Recall Curve:** Baseline is the default rate (~0.12). Logistic Regression (0.15) is only slightly above baseline. Random Forest (0.36) is 3x better than baseline.

## 8. Justification for the Selected Model
Random Forest was selected because:
- Much higher ROC-AUC (0.77 vs 0.56) and AP (0.36 vs 0.15)
- Handles both categorical and numerical data well
- Robust to outliers and captures non-linear relationships
- Provides feature importance for business interpretation

## 9. Application Description
The Streamlit web app allows a user to enter applicant details (Income, Age, Loan Amount, Employment, etc.) and instantly get:
- Default Probability (%)
- Risk Label: Low Risk / High Risk

Live Link: https://loan-default-risk-prediction-app-bontle.streamlit.app/

## 10. Instructions for Running the Project Locally
```bash
git clone https://github.com/YOUR-USERNAME/loan-default-risk-prediction-app.git
cd loan-default-risk-prediction-app
pip install -r requirements.txt
streamlit run app.py

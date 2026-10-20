import streamlit as st
import joblib
import pandas as pd

st.title("Loan Prediction App")
model = joblib.load("model.pkl")
cols = {
    'loan_id' : st.number_input('Loan_id'),
 ' no_of_dependents' : st.number_input('No of dependents'),
' education' : st.selectbox('Educational Status',[1, 0]),
' self_employed' : st.selectbox('Employment Status',[1,0]),
 ' income_annum' : st.number_input('Income_annum'),
 ' loan_amount' : st.number_input('Loan_amount'),
 ' loan_term' : st.number_input('Loan_term'),
' cibil_score' : st.number_input('Cibil_score'),
 ' residential_assets_value' : st.number_input('Residential_assets_value'),
 ' commercial_assets_value' : st.number_input('Commercial_assets_value'),
 ' luxury_assets_value' : st.number_input('Luxury_assets_value'),
 ' bank_asset_value' : st.number_input('Bank_asset_value'),
}

df = pd.DataFrame([cols])

#st.table(df)

if st.button('Predict', type='primary'):
    prediction = model.predict(df)
    st.success(f"The predicted result is : {prediction[0]}", icon="✅")


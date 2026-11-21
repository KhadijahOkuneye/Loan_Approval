from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

app = FastAPI(title = "Loan Approval App")

df = pd.read_csv("loan_approval_dataset.csv")
df.columns = df.columns.str.strip()

df = df.dropna()


for col in ['education', 'self_employed', 'loan_status']: 
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

X = df.drop(['loan_status', 'loan_id'], axis= 1) 
y = df['loan_status']

model = RandomForestClassifier(random_state= 42)
model.fit(X, y)

class LoanRequest(BaseModel):
    no_of_dependents : int
    education : int
    self_employed : int
    income_annum : float
    loan_amount : float
    loan_term : float
    cibil_score : float
    residential_assests_value : float
    commercial_assets_value : float
    luxury_assets_value : float
    bank_asset_value : float

@app.get("/")
def home(): return{"message": "Loan Approval API is Live!"}

@app.post("/predict")
def predict(loan: LoanRequest):
    data = [[loan.no_of_dependents, loan.education, loan.self_employed, loan.income_annum, loan.loan_amount, loan.loan_term, loan.cibil_score, loan.residential_assests_value, loan.commercial_assets_value, loan.luxury_assets_value, loan.bank_asset_value]]

    prediction = model.predict(data)[0]
    prob = model.predict_proba(data)[0].max()

    result = "APPROVED"  if prediction == 0 else  "REJECTED"

    return { 
        "decision": result, 
        "confidence": f"{prob*100:.1f}%",
        "message": f"loan {result} with {prob*100:.1f}% confidence"
    }





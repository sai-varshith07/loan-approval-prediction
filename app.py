from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import pandas as pd
import joblib


# ==========================================
# LOAD MODEL
# ==========================================

model = joblib.load("loan_model.pkl")


# ==========================================
# CREATE FASTAPI APP
# ==========================================

app = FastAPI(
    title="Loan Approval Prediction API",
    description="Machine Learning API for predicting loan approval",
    version="1.0"
)


# ==========================================
# SERVE FRONTEND
# ==========================================

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home():
    return FileResponse("static/index.html")


# ==========================================
# INPUT DATA
# ==========================================

class LoanData(BaseModel):

    Gender: str
    Married: str
    Education: str
    Self_Employed: str

    ApplicantIncome: float
    LoanAmount: float
    Loan_Amount_Term: float
    Credit_History: float

    Property_Area: str


# ==========================================
# PREDICTION
# ==========================================

@app.post("/predict")
def predict_loan(data: LoanData):

    input_data = data.model_dump()

    df = pd.DataFrame([input_data])

    prediction = model.predict(df)[0]

    probability = model.predict_proba(df)[0]

    classes = model.classes_

    approved_probability = 0

    if "Y" in classes:

        approved_index = list(classes).index("Y")

        approved_probability = probability[approved_index]

    if prediction == "Y":

        result = "Loan Approved"

    else:

        result = "Loan Rejected"


    return {

        "prediction": prediction,

        "result": result,

        "approval_probability":
            round(float(approved_probability) * 100, 2)
    }
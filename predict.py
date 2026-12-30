# fastapi dev predict.py

# Build the FastAPI Inference App
# Trained model to Deployed model

import pandas as pd
import joblib
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel,Field #ValidationError
from typing import Dict,Any,Literal,Annotated

# In your deployment script or application, load the saved file and use it directly for predictions.

# request

class Customer(BaseModel):
    gender: Literal["male","female"]
    SeniorCitizen: Literal[0,1]
    Partner: Literal["yes","no"]
    Dependents: Literal["yes","no"]
    PhoneService: Literal["yes","no"]
    tenure: Annotated[int, Field(ge=0)] # tenure is in months, range from data
    MultipleLines: Literal["yes","no", "no_phone_service"]
    InternetService:  Literal["fiber_optic","dsl", "no"]
    OnlineSecurity: Literal["no", "yes", "no_internet_service"]
    OnlineBackup: Literal["no", "yes", "no_internet_service"]
    DeviceProtection: Literal["no", "yes", "no_internet_service"]
    TechSupport: Literal["no", "yes", "no_internet_service"]
    StreamingTV: Literal["no", "yes", "no_internet_service"]
    StreamingMovies:  Literal["no", "yes", "no_internet_service"]
    Contract:  Literal["month-to_month", "two_year", "one_year"]
    PaperlessBilling: Literal["yes","no"]
    PaymentMethod: Literal["electronic_check","mailed_check", "bank_transfer_(automatic)", "credit_card_(automatic)"]
    MonthlyCharges: Annotated[float, Field(ge=0)] # from min/max in data
    TotalCharges: Annotated[float, Field(ge=0)]  # from min/max in data

# response

# Load the saved model from disk
loaded_model = joblib.load("model_decisiontree.joblib")

# Create FastAPI App and Prediction Endpoint
app = FastAPI(title="Customer Churn Prediction API")

@app.get("/")
async def root():
    return {"message": "Welcome to the API"}

@app.get("/ping")
def ping():
    return "PONG"

# @app.get("/square")
# async def square(num: int):
#     result = num ** 2
#     return {"squared": result}

# def predict_single(customer):
#     prob = loaded_model.predict_proba(customer)[0,1] # [0,1]: probablity of churning.
#     # result = pipeline.preditct_predict_proba(customer)[0,1]
#     return float(prob)

def predict_single(customer: Dict[str, Any]) -> float:
    df = pd.DataFrame([customer])
    prob = loaded_model.predict_proba(df)[0, 1]
    return float(prob)


@app.post("/predict")
def predict(customer: Dict[str, Any]):
    churn_prob = predict_single(customer)

    return {
        "churn_probabilty": churn_prob,
        "churn": bool(churn_prob >= 0.5)
        }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9696)



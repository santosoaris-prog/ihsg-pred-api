from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib
import yfinance as yf
import datetime as dt
import pandas as pd


# Load model
model = joblib.load("ihsg_model.pkl")

app = FastAPI(
    title="IHSG Prediction API",
    description="API untuk memprediksi IHSG menggunakan RandomForest dan data live dari Yahoo Finance",
    version="1.0.0"
)

class PredictRequest(BaseModel):
    days: int = 15  # default 15 hari ke depan

@app.get("/")
def root():
    return {"message": "Welcome to IHSG Prediction API"}

@app.post("/predict_next_days")
def predict_next_days(request: PredictRequest):
    n_days = request.days

    # Ambil data IHSG 30 hari terakhir dari Yahoo Finance (^JKSE = Jakarta Composite Index)
    end = dt.date.today()
    start = end - dt.timedelta(days=60)  # ambil range 60 hari untuk jaga-jaga ada hari libur
    df = yf.download("^JKSE", start=start, end=end, interval="1d")

    if df.empty:
        return {"error": "Gagal mengambil data dari Yahoo Finance"}
    
    ihsg_close_price = df[['Close']].reset_index()
    ihsg_close_price.columns.name = None
    ihsg_close_price.columns = ['Date', 'Close']
    ihsg_close_price['Date'] = ihsg_close_price['Date'].dt.strftime('%Y-%m-%d')
    
    last_30_array = ihsg_close_price['Close'].tail(30).to_numpy()

    predictions = []
    temp_array = last_30_array.copy()

    for _ in range(n_days):
        features = temp_array.reshape(1, -1)
        pred = model.predict(features)[0]
        predictions.append(float(pred))
        temp_array = np.append(temp_array[1:], pred)
    
    last_date = ihsg_close_price['Date'].iloc[-1]

    # Convert the last date string back to datetime object for calculations
    last_date_datetime = pd.to_datetime(last_date)

    date_list = [last_date_datetime + dt.timedelta(days=i) for i in range(1, (n_days+1))]
    df_predict = pd.DataFrame(date_list, columns=['Date'])
    df_predict['Date'] = df_predict['Date'].dt.strftime('%Y-%m-%d')
    df_predict['price'] = predictions
    return {
        "n_days": n_days,
        "last_30_data": ihsg_close_price.to_dict(orient='records'),
        "predictions": df_predict.to_dict(orient='records')
    }
from fastapi import FastAPI
from pydantic import BaseModel
from pathlib import Path
import joblib
import pandas as pd

app = FastAPI()
MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
model = joblib.load(MODEL_PATH)

class Features(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(f: Features):
    input_data = pd.DataFrame([f.dict()])
    prediction = int(model.predict(input_data)[0])
    failure_class_index = list(model.classes_).index(1)
    failure_probability = float(
        model.predict_proba(input_data)[0][failure_class_index]
    )
    return {
        "prediction": prediction,
        "failure_probability": failure_probability
    }

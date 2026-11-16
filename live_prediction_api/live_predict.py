from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import requests
import joblib 
import numpy as np
import pandas as pd

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins = ["*"],
    allow_methods = ["*"],
    allow_headers = ["*"],
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "machine_learning" / "runway_predict_wadd.pkl"

model = joblib.load(MODEL_PATH)

@app.get("/api/live-runway")
def get_live_runway():
    url = "https://aviationweather.gov/api/data/metar?ids=WADD&format=json"
    res = requests.get(url, headers = {"User-Agent": "LiveWeatherDenpasar/1.0"})
    data = res.json()

    if not data:
        return {"error": "Data METAR WADD tidak tersedia."}
    metar = data[0]

    wdir = 0.0 if metar.get("wdir") in ["VRB", None] else float(metar.get("wdir"))
    wspd = float(metar.get("wspd") or 0)
    wgst = float(metar.get("wgst") or wspd)
    temp = metar.get("temp")

    headwind_09 = round(wspd * np.cos(np.radians(wdir - 90)), 2)
    headwind_27 = round(wspd * np.cos(np.radians(wdir - 270)), 2)

    features = pd.DataFrame([[wdir, wspd, wgst, headwind_09, headwind_27]],
                            columns = ['wdir_clean', 'wspd_clean', 'wgst_clean', 'headwind_09', 'headwind_27'])

    pred_code = int(model.predict(features)[0])
    confidence = round(float(np.max(model.predict_proba(features))) * 100, 1)

    return {
        "airport": "WADD - I Gusti Ngurah Rai",
        "current_temperature": temp,
        "wind": {
            "direction_degree": wdir,
            "speed_kts": wspd,
            "gust_kts": wgst
        },
        "prediction": {
            "runway": "27" if pred_code == 1 else "09",
            "label": "Runway 27" if pred_code == 1 else "Runway 09",
            "confidence_percentage": confidence
        }
    }
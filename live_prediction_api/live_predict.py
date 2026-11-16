from fastapi import FastAPI, HTTPException
from datetime import datetime, timezone
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import requests
import joblib 
import numpy as np
import pandas as pd

app = FastAPI(
    title = "Live Runway Prediction API for WADD",
    description = "API Prediksi Runway Aktif di Bandara I Gusti Ngurah Rai (WADD) berdasarkan data METAR terkini.",
    version = "1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins = ["*"],
    allow_credentials = True,
    allow_methods = ["*"],
    allow_headers = ["*"],
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "machine_learning" / "runway_predict_wadd.pkl"
model = joblib.load(MODEL_PATH)

FEATURE_COLUMNS = ['wdir_clean', 'wspd_clean', 'wgst_clean', 'headwind_09', 'headwind_27']

@app.get("/")
def health_check():
    return {
        "status": "API is running",
        "service": "WADD live Runway Prediction",
        "docs_url": "/docs"
    }

@app.get("/api/live-runway")
def get_live_runway():
    url = "https://aviationweather.gov/api/data/metar?ids=WADD&format=json"
    headers = {"User-Agent": "LiveWeatherDenpasar/1.0"}

    try:
        res = requests.get(url, headers=headers, timeout=10)
        res.raise_for_status()
        data = res.json()
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Gagal mengambil data METAR dari AviationWeather: {str(e)}")

    if not data:
        raise HTTPException(status_code=404, detail="Data METAR untuk WADD sedang tidak tersedia")

    metar = data[0]

    # Bersihkan & ekstrak parameter angin
    raw_wdir = metar.get("wdir")
    is_variable = (raw_wdir == "VRB")
    wdir = 0.0 if raw_wdir in ["VRB", None] else float(raw_wdir)
    wspd = float(metar.get("wspd") or 0.0)
    wgst = float(metar.get("wgst") or wspd)
    temp = metar.get("temp")
    dewp = metar.get("dewp")

    # Hitung komponen angin terhadap Runway 09 (90°) dan Runway 27 (270°)
    headwind_09 = round(wspd * np.cos(np.radians(wdir - 90)), 2)
    headwind_27 = round(wspd * np.cos(np.radians(wdir - 270)), 2)
    crosswind = round(abs(wspd * np.sin(np.radians(wdir - 90))), 2)

    # Susun DataFrame fitur sesuai urutan saat training
    input_df = pd.DataFrame(
        [[wdir, wspd, wgst, headwind_09, headwind_27]],
        columns=FEATURE_COLUMNS
    )

    # Inferensi Model ML
    pred_code = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)
    confidence = round(float(np.max(probabilities)) * 100, 1)

    obs_timestamp = metar.get("obsTime")
    obs_utc = (
        datetime.fromtimestamp(obs_timestamp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        if obs_timestamp else None
    )

    return {
        "airport": {
            "icao": "WADD",
            "name": "I Gusti Ngurah Rai International Airport, Denpasar"
        },
        "metar": {
            "raw": metar.get("rawOb"),
            "observed_at": obs_utc,
            "temp_c": temp,
            "dewpoint_c": dewp,
            "visibility": metar.get("visib"),
            "altimeter_hpa": metar.get("altim")
        },
        "wind": {
            "direction_deg": wdir,
            "is_variable": is_variable,
            "speed_kt": wspd,
            "gust_kt": wgst,
            "headwind_09_kt": headwind_09,
            "headwind_27_kt": headwind_27,
            "crosswind_kt": crosswind
        },
        "prediction": {
            "runway": "27" if pred_code == 1 else "09",
            "label": "Runway 27 (Arah Barat)" if pred_code == 1 else "Runway 09 (Arah Timur)",
            "confidence_pct": confidence
        }
    }
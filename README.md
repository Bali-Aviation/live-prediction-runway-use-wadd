# WADD Live Runway Prediction API

Sistem prediksi arah penggunaan landasan pacu (*runway*) secara *real-time* untuk **Bandara Internasional I Gusti Ngurah Rai, Denpasar (ICAO: WADD)** menggunakan data meteorologi penerbangan (**METAR**) langsung dari Aviation Weather Center (`aviationweather.gov`) dan model *Machine Learning* (**Random Forest**).

---

## Fitur Utama
- **Live METAR Fetching:** Mengambil data cuaca dan angin aktual Bandara Ngurah Rai (`WADD`) secara langsung.
- **Aviation Wind Physics:** Menghitung komponen *headwind* dan *crosswind* untuk **Runway 09** ($090^\circ$) dan **Runway 27** ($270^\circ$).
- **ML-Powered Runway Prediction:** Memprediksi *runway* aktif (Runway 09 vs Runway 27) beserta tingkat kepercayaan (*confidence score*) menggunakan model `RandomForestClassifier` yang telah dikalibrasi dengan operasional ATC WADD.
- **REST API & Swagger Docs:** Dibangun dengan **FastAPI** lengkap dengan dokumentasi interaktif otomatis (`/docs`) dan dukungan CORS untuk integrasi ke *frontend* web (Next.js / React / Astro)[cite: 7, 9].

---

## Struktur Proyek

```text
live-prediction-runway-wadd/
├── live_prediction_api/          # Backend REST API (FastAPI)
│   └── live_predict.py           # Endpoint utama prediksi & METAR parser
├── machine_learning/             # Eksperimen & Model ML
│   ├── runway_prediction.ipynb   # Jupyter Notebook (EDA, Feature Engineering, Training)
│   └── runway_predict_wadd.pkl   # Model Random Forest terlatih (Joblib)
├── .gitignore                    # Konfigurasi ignore venv & cache Python
└── README.md
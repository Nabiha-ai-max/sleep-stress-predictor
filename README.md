# Sleep Quality & Stress Level Predictor

An end-to-end Machine Learning web application that predicts an individual's stress level (3–8) using sleep duration, sleep quality, physical activity, and blood pressure telemetry. Built as an educational prototype for Machine Learning Lab Assignment 4.

> **Disclaimer:** This is an educational habit and lifestyle pattern analyzer, not a medical diagnostic tool.

## Dataset
- **Source:** [Sleep Health and Lifestyle Dataset (Kaggle)](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset)
- **Author:** Laksika Tharmalingam | **License:** CC0: Public Domain
- **Size:** 400 rows × 13 columns (9 features used by the locked model schema)

## Project Structure
- `app.py` — Interactive Streamlit web interface
- `src/predictor.py` — Schema validation and model inference helper
- `models/stress_model.pkl` — Trained ML classification pipeline
- `models/schema.json` — Locked 9-feature input validation contract
- `output/` — Exploratory Data Analysis (EDA) charts
- `notebooks/` — Model training and evaluation Jupyter Notebook (`.ipynb`)
- `Data/sleep_health.csv` — Dataset file
- `.streamlit/config.toml` — Streamlit UI theme configuration
- `requirements.txt` — Python dependencies

## Setup & How to Run
1. Install the required packages:
   ```bash
   pip install -r requirements.txt
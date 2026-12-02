# 🚕 NYC Taxi Fare Prediction

[![CI](https://github.com/Ugoddy/Taxi-Fare-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Ugoddy/Taxi-Fare-Prediction/actions/workflows/ci.yml)

Predicts the fare of a New York City taxi trip **before it starts**, from the pickup and dropoff locations, the pickup time and the number of passengers. Ride-hailing companies solve this same pricing problem at scale.

This is a **regression** project, built end to end: notebook → FastAPI → Streamlit → Docker → GitHub Actions CI/CD → AWS → Databricks.

---

## 🌐 Live demo

**Try it:** http://16.171.29.112: pick a pickup and dropoff in New York and get a fare estimate.

Hosted on AWS EC2 (Docker, Amazon Linux 2023). The server may be switched off when not in use.

---

## Results

The models were tested on **103,315 trips they never saw during training**.

| Model | Average error (MAE) | RMSE | R² |
|---|---|---|---|
| Always guess the average fare (baseline) | $5.04 | $6.78 | 0.00 |
| Linear regression | $2.51 | $4.08 | 0.64 |
| **Random Forest (deployed)** | **$1.45** | **$2.42** | **0.87** |

**In plain terms:** the Random Forest prices a trip to within about **$1.45** on average. That's **71% lower** than guessing the average fare, and it explains **87%** of the variation in fares.

---

## What drives the fare

![Feature importance](images/feature_importance.png)

- **Trip distance** accounts for about 90% of the model's decisions, which is what you'd expect for metered taxi fares.
- **Year** comes second, because fares rose over 2009 to 2015.
- **Distance to LaGuardia and JFK airports** helps the model pick up airport trip patterns.
- Passenger count and time of day barely matter. That matches how NYC taxis are priced: the fare doesn't change with the number of passengers.

![Fare vs distance](images/fare_vs_distance.png)

---

## Approach

**1. Cleaning (1,048,575 → 1,033,148 trips)**
- Removed trips with GPS points outside the New York area
- Removed impossible fares and trips where the pickup and dropoff are the same point
- Kept trips with 1 to 6 passengers

**2. Feature engineering**
- **Trip distance in km** using the **Haversine formula**, which gives the real distance over the Earth's surface. Raw differences in latitude and longitude aren't a true distance, because one degree of longitude covers a different distance depending on latitude.
- **Distance to landmarks:** downtown Manhattan and the JFK, LaGuardia and Newark airports, for both pickup and dropoff
- Date and time features: year, month, day, weekday, hour and time-of-day buckets

**3. Modelling**
- Compared a mean baseline, linear regression and a Random Forest. My original neural network is kept in the notebook as an optional comparison.
- The Random Forest settings (`100 trees, max_depth=15, min_samples_leaf=20`) balance accuracy against file size, so the saved model is about 30 MB and fits within GitHub's limits.

**4. Deployment-ready pipeline**
- Feature building and the model are saved together as **one scikit-learn `Pipeline`** (`taxi_pipeline.joblib`), so the API takes a raw trip in and returns a fare.
- `taxi_features.py` holds the feature code, shared by the notebook, the API and the app, so features are built the same way everywhere.

---

## Known limitations

- **Fares in this dataset only go up to about $30** ($3.30 to $30.27), so expensive trips such as airport flat fares were removed before I received the data. The model **can't predict fares above about $30**. For example, Times Square to JFK is predicted at about $30, below the real flat fare.
- The training file has exactly 1,048,575 rows, which is Excel's row limit. It's a **sample** of the original NYC data, not the full dataset.
- The trips are from **2009 to 2015**. Current NYC fares are higher, so the model would need retraining on recent data to be used today.

---

## Prediction API (FastAPI)

`main.py` serves the model as a web API.

| Endpoint | What it does |
|---|---|
| `GET /` | Welcome message |
| `GET /health` | Confirms the app is running and the model loaded |
| `GET /model-info` | Model scores and valid input ranges |
| `POST /predict` | Send a trip, get the predicted fare |

Example request to `POST /predict`:

```json
{
  "pickup_longitude": -73.9855, "pickup_latitude": 40.7580,
  "dropoff_longitude": -73.9772, "dropoff_latitude": 40.7527,
  "passenger_count": 1, "pickup_datetime": "2013-03-05T09:30:00"
}
```

Response:

```json
{ "predicted_fare": 7.0, "currency": "USD", "trip_distance_km": 0.91, "note": null }
```

The API rejects trips it can't price reliably, returning a clear `422` error: locations outside New York, fewer than 1 or more than 6 passengers, dates outside 2009 to 2015, or the same pickup and dropoff point. For trips near the $30 limit of the training data, it adds a note that the real fare may be higher.

Run it locally:

```bash
pip install -r requirements.txt
python -m uvicorn main:app --reload --port 8001
# open http://127.0.0.1:8001/docs
python -m pytest -v   # 11 tests
```

---

## Web app (Streamlit)

`streamlit_app.py` is a web page where anyone can price a trip without writing code:

- Choose pickup and dropoff from 12 well-known NYC places, including Times Square, Wall Street and the JFK, LaGuardia and Newark airports, or enter custom coordinates
- Set the date (2009 to 2015), the time and the number of passengers
- See both points on a map, then click **Predict fare**
- The sidebar shows the model's accuracy and its limits

The app sends each trip to the FastAPI service and shows the fare it returns (**Streamlit → FastAPI → model**), the same set-up used in production systems.

Run both, in two terminals:

```bash
# Terminal 1: the API
python -m uvicorn main:app --reload --port 8001

# Terminal 2: the web app
python -m streamlit run streamlit_app.py --server.port 8502
# open http://localhost:8502
```

---

## Run with Docker (recommended)

The easiest way to run the project on any computer. No Python setup needed, just [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
git clone https://github.com/Ugoddy/Taxi-Fare-Prediction.git
cd Taxi-Fare-Prediction
docker compose up --build
```

- Web app: http://localhost:8502
- API docs: http://localhost:8001/docs

`docker compose` starts two containers from one image (Python 3.13, scikit-learn 1.7.2):

| Container | What it runs | Port |
|---|---|---|
| `api` | FastAPI service with the trained model, plus a health check | 8001 |
| `app` | Streamlit web app, which calls the API over Docker's internal network | 8502 |

The app container waits until the API passes its health check before starting. Training data and the notebook are left out of the image (`.dockerignore`) to keep it small.

Run the tests inside the container:

```bash
docker compose run --rm api python -m pytest -v
```

---

## Databricks: Spark + MLflow + Unity Catalog

[`databricks/taxi_fare_databricks.ipynb`](databricks/taxi_fare_databricks.ipynb) runs the project at scale on Databricks (serverless):

1. **Ingest:** downloads the CSVs from this repo into a Unity Catalog volume and saves Delta tables (`taxi_fare_train`: 1,048,575 trips; `taxi_fare_test`: 9,914 trips)
2. **PySpark:** cleans the data and engineers Haversine distance features across the whole dataset, saved as the Delta table `taxi_fare_features`
3. **Spark SQL:** average fare by distance, and how fares changed from 2009 to 2015
4. **MLflow:** tracks 4 models, logging their settings, metrics and signatures
5. **Unity Catalog:** registers the best model as `workspace.default.taxi_fare_model@champion`
6. **Batch scoring:** runs the champion as a Spark UDF over the test trips and writes 9,829 predictions to `taxi_fare_predictions`

| Model (MLflow run, 30% sample) | MAE | RMSE | R² |
|---|---|---|---|
| Baseline (mean) | $4.99 | $6.72 | 0.00 |
| Linear regression | $2.51 | $4.12 | 0.63 |
| Random Forest | $1.49 | $2.49 | 0.86 |
| **Hist Gradient Boosting (champion)** | **$1.36** | **$2.34** | **0.88** |

Gradient boosting beat the Random Forest used in the API, and trained about 35× faster.

---

## Repository contents

| File | What it is |
|---|---|
| `taxi_fare_prediction.ipynb` | Full analysis: cleaning, features, models, comparison, saving |
| `taxi_features.py` | Shared feature code (Haversine distances, date handling) |
| `taxi_pipeline.joblib` | Trained pipeline (features + Random Forest) |
| `taxi_config.json` | Input columns, valid ranges, metrics and the scikit-learn version |
| `train_fare.csv` / `test_fare.csv` | Training data and test trips |
| `predictions.csv` | Predicted fares for the 9,914 test trips |
| `main.py` | FastAPI prediction service |
| `streamlit_app.py` | Streamlit web app |
| `Dockerfile` / `docker-compose.yml` | Container setup for the API and the app |
| `tests/test_api.py` | 11 automated API tests |
| `requirements.txt` | Python dependencies |
| `databricks/taxi_fare_databricks.ipynb` | Databricks notebook: Spark, MLflow, Unity Catalog |
| `images/` | Charts and screenshots used in this README |

---

## Run it yourself

```bash
git clone https://github.com/Ugoddy/Taxi-Fare-Prediction.git
cd Taxi-Fare-Prediction
pip install pandas numpy scikit-learn==1.7.2 matplotlib joblib jupyter
jupyter notebook taxi_fare_prediction.ipynb
```

Price a single trip with the saved model:

```python
import joblib
from taxi_features import trip_to_row

model = joblib.load("taxi_pipeline.joblib")
trip = trip_to_row(pickup_lon=-73.9855, pickup_lat=40.7580,      # Times Square
                   dropoff_lon=-73.9772, dropoff_lat=40.7527,    # Grand Central area
                   passenger_count=1, pickup_datetime="2013-03-05T09:30:00")
print(f"Predicted fare: ${model.predict(trip)[0]:.2f}")          # about $7.00
```

> Load the model with **scikit-learn 1.7.2**, the version it was trained with.

---

## Roadmap

- [x] Notebook: cleaning, features, model comparison, saved pipeline
- [x] FastAPI prediction service (11 automated tests passing)
- [x] Streamlit web app (calls the FastAPI service)
- [x] Docker: API and web app run as two containers with one command
- [x] CI/CD with GitHub Actions: every push runs the tests, builds the Docker image and prices a live trip
- [x] Deployed on AWS (EC2, Docker): live at http://16.171.29.112
- [x] Databricks: Spark feature engineering, MLflow tracking, Unity Catalog model registry, Spark batch scoring

---

## Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Jupyter · FastAPI · pytest · Streamlit · Docker · GitHub Actions · AWS EC2. Databricks (Spark, MLflow, Unity Catalog)

## Related project

[Customer Churn Prediction](https://github.com/Ugoddy/Customer-Churn-Prediction): an end-to-end classification project following the same pipeline.

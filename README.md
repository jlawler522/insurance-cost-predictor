# Insurance Cost Predictor

DS 3500 Final Project - ML Model Integration Track

An application that predicts a person's yearly medical insurance charges from six inputs: age, sex, BMI, number of children, smoking status, and US region. Users can get a single prediction, view past predictions, check how accurate the model is, and run predictions on a whole CSV file at once.

**Team:** Jake ([@jlawler522](https://github.com/jlawler522)), May ([@yqli490](https://github.com/yqli490)), Jaswanthi ([@jaswanthivu](https://github.com/jaswanthivu)), Libby ([@libby-lixi](https://github.com/libby-lixi))

## How it works

The Streamlit interface never touches the model or database directly. Every page sends HTTP requests to the FastAPI server, which validates input, runs the model or queries the database, and returns the result.

## Data

- **Dataset:** [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance) (Kaggle), 1,338 rows, 7 columns
- **Already included** in the repo at `data/insurance.csv`, so no download is needed
- One exact duplicate row is dropped before training

## Model

`ml/train.py` splits the data 80/20 (fixed seed) and compares three models. Preprocessing (scaling numbers, one-hot encoding categories) is saved inside the model pipeline, so the API can pass raw values like `smoker: "yes"`.

| Model | MAE | RMSE | R<sup>2</sup> |
|---|---|---|---|
| Baseline (always predicts the average) | $9,862 | $13,612 | -0.01 |
| Linear regression | $4,177 | $5,956 | 0.81 |
| **Random forest (selected)** | **$2,441** | **$4,329** | **0.90** |

The random forest is about 75% more accurate than the baseline. It captures interactions such as smoking combined with high BMI, which a linear model can't.

The trained model (`ml/model.pkl`) and its scores (`ml/metrics.json`) are **already included** in the repo. To retrain:

```bash
python -m ml.train
```

## Setup

Requires Python 3.12.

```bash
git clone https://github.com/jlawler522/insurance-cost-predictor.git
cd insurance-cost-predictor
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **Mac/Linux:** `source .venv/bin/activate`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the app

The app needs two terminals, both in the project root with the virtual environment active.

**Terminal 1, the API:**
```bash
uvicorn api.main:app --reload
```
API docs: http://127.0.0.1:8000/docs

**Terminal 2, the interface:**
```bash
streamlit run ui/Predict.py
```
App: http://localhost:8501. Use the sidebar to switch between pages.

## Running tests

```bash
python -m pytest -v
```

All 20 tests should pass.

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Server status and whether the model is loaded |
| POST | `/predict` | Predict charges for one person (saved to history) |
| GET | `/history?limit=20` | Most recent saved predictions, newest first |
| GET | `/metrics` | Model comparison scores |
| POST | `/predict/batch` | Predict charges for many rows at once |

## Individual contributions

### Jake: Single prediction
- **Feature:** `POST /predict` endpoint and the Predict page. Inputs are validated to the training data ranges (age 18-64, BMI 15-55, children 0-5, valid categories), and bad input returns a 422. The model loads once at startup, every prediction is logged and saved to history, and a database error never blocks the user's prediction.
- **Files:** `api/main.py` (`/predict`, `/health`), `ui/Predict.py`, `ml/train.py`
- **Tests:** `tests/test_predict.py`: health check, valid input returns a positive charge, smoker predicted higher than non-smoker, and rejection of out-of-range age, invalid category, and missing field
- **Also:** repo and dataset setup, model training, connecting teammates' features into the main API, and combining all pages into one multipage app
- **Branches:** `feature/prediction`, `feature/connect-db-metrics`, `feature/integrate-pages`

### May: Prediction history
- **Feature:** Saves every prediction to SQLite and displays past predictions. The table is created automatically on first use, and inserts use parameterized queries.
- **Files:** `db/database.py`, `api/main.py` (`/history`), `ui/pages/1_History.py`
- **Tests:** `tests/test_database.py` (saving, reading, ordering, and rejecting incomplete input) and `tests/test_history_api.py` (`/history` returns rows, and `limit=0` is rejected)
- **Branches:** `add-api-db-ui`, `feature/history-page`

### Jaswanthi: Model performance
- **Feature:** `GET /metrics` returns each model's test scores, and the Model Performance page shows a comparison table and a bar chart with a selectable metric (MAE, RMSE, or R<sup>2</sup>).
- **Files:** `ml/metrics.py`, `api/metrics.py`, `ui/pages/2_Model_Performance.py`
- **Tests:** `tests/test_metrics.py`: metrics load correctly, and a missing metrics file returns an error
- **Branch:** `feature/model-metrics`

### Libby: Batch prediction
- **Feature:** Upload a CSV of many people and get a prediction for every valid row. Each row is validated separately, so bad rows are reported with row numbers and reasons instead of failing the whole batch. Messy text (extra spaces, capital letters) is cleaned automatically. Maximum 1,000 rows per request.
- **Files:** `api/batch.py`, `ui/pages/3_Batch_Predict.py`, `data/sample_batch.csv`, `data/demo_batch.csv`
- **Tests:** `tests/test_batch.py`: valid rows, a bad row is rejected, messy text is cleaned, and an empty batch is rejected
- **Branch:** `feature/batch-predict`

## Project structure
## Caching

Caching is optional for the ML track, and this app doesn't cache API responses. The trained model is loaded into memory once when the server starts instead of on every request, which avoids reloading the file for each prediction.

## Limitations

- **Small dataset** (1,338 people) covering only ages 18-64, so the app only accepts inputs in the range the model learned from.
- **Less accurate for very high-cost patients**, which is why RMSE ($4,329) is noticeably higher than MAE ($2,441).
- **Only six inputs** and no medical history, so predictions are estimates, not real insurance quotes.
- The model is trained once and does not learn from new predictions.

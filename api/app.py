import os
from contextlib import asynccontextmanager

import mlflow
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List

try:  # python-dotenv is optional at runtime (env vars may come from Docker/secrets)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - dotenv is declared in requirements.txt
    pass

MODEL_NAME = os.getenv("MODEL_NAME", "bank-churn-model")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")
# Model URI can be overridden to point at a stage/alias instead of a fixed version.
MODEL_URI = os.getenv("MODEL_URI", f"models:/{MODEL_NAME}/{MODEL_VERSION}")


def _configure_mlflow() -> None:
    """Configure MLflow tracking from the environment without ever crashing.

    Missing credentials are allowed: public registries and local runs work fine
    without them, and failing here would take the whole API down on boot.
    """
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise RuntimeError(
            "MLFLOW_TRACKING_URI is not set. Set it to your MLflow/DagsHub "
            "tracking server, e.g. "
            "https://dagshub.com/<user>/<repo>.mlflow"
        )

    mlflow.set_tracking_uri(tracking_uri)

    # Only set the credentials if they exist; never assign None into os.environ.
    for key in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
        value = os.getenv(key)
        if value:
            os.environ[key] = value


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Skip eager loading only when explicitly asked (tests / smoke checks).
    if os.getenv("SKIP_MODEL_LOAD", "").lower() in {"1", "true", "yes"}:
        print("SKIP_MODEL_LOAD set; deferring model load.")
    else:
        load_model()
    yield


app = FastAPI(
    title="bank-churn-mlops",
    description="predict if the bank will churn or not",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CustomerData(BaseModel):
    CreditScore: float
    Geography: str
    Gender: str
    Age: float
    Tenure: float
    Balance: float
    NumOfProducts: float
    HasCrCard: float
    IsActiveMember: float
    EstimatedSalary: float
    Satisfaction_Score: float
    Card_Type: str
    Point_Earned: float


class PredictionRequest(BaseModel):
    data: List[CustomerData]


class PredictionResponse(BaseModel):
    status: str
    predictions: List[dict]


# Feature-name mapping: API (underscored) -> training pipeline (spaced, as in the CSV).
COLUMN_RENAMES = {
    "Satisfaction_Score": "Satisfaction Score",
    "Card_Type": "Card Type",
    "Point_Earned": "Point Earned",
}

# Populated by load_model() during startup.
model = None
model_error: str | None = None


def load_model() -> None:
    """Load the registered MLflow model.

    Called from the FastAPI startup hook. If the model cannot be loaded the API
    still starts (so /health can report the problem) but /predict returns 503.
    """
    global model, model_error
    try:
        _configure_mlflow()
        print(f"Loading model from {MODEL_URI} ...")
        model = mlflow.pyfunc.load_model(MODEL_URI)
        model_error = None
        print("Model loaded successfully.")
    except Exception as exc:  # noqa: BLE001 - we want the API to stay up
        model = None
        model_error = str(exc)
        print(f"WARNING: model not loaded: {model_error}")


# Serve the bundled frontend (if present) so it can call "/predict" same-origin.
_FRONTEND_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "front-end"
)
if os.path.isdir(_FRONTEND_DIR):
    app.mount("/ui", StaticFiles(directory=_FRONTEND_DIR, html=True), name="ui")


@app.get("/")
def home():
    return {
        "message": "🏦 Bank Churn Prediction API",
        "status": "running ✅",
        "docs": "Go to /docs for Swagger UI",
        "ui": "/ui/ (if the frontend is bundled)",
    }


@app.get("/health")
def health():
    healthy = model is not None
    return {
        "status": "ok ✅" if healthy else "degraded ⚠️",
        "model_loaded": healthy,
        "model_name": MODEL_NAME,
        "model_stage": MODEL_VERSION,
        "model_uri": MODEL_URI,
        "error": model_error,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded. {model_error or 'Check MLflow configuration.'}",
        )

    try:
        input_df = pd.DataFrame([customer.model_dump() for customer in request.data])
        input_df = input_df.rename(columns=COLUMN_RENAMES)

        predictions = model.predict(input_df)

        results = []
        for i, pred in enumerate(predictions):
            label = int(pred)
            results.append(
                {
                    "customer_index": i + 1,
                    "prediction": label,
                    "result": "🚨 Will Churn" if label == 1 else "✅ Will Stay",
                }
            )

        return {"status": "success", "predictions": results}

    except Exception as e:  # noqa: BLE001 - surface as a 400 to the client
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    # Run as a module so "api.app" resolves correctly from the repo root.
    uvicorn.run("api.app:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))

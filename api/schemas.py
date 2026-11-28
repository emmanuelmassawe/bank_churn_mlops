"""Pydantic v2 contracts for the v1 API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.schema import VALID_CATEGORIES

Geography = Literal["France", "Germany", "Spain"]
Gender = Literal["Male", "Female"]
CardType = Literal["SILVER", "GOLD", "PLATINUM", "DIAMOND"]


class CustomerFeatures(BaseModel):
    """One customer. Field names mirror the CSV columns after mapping."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    CreditScore: float = Field(ge=300, le=900)
    Geography: Geography
    Gender: Gender
    Age: float = Field(ge=18, le=100)
    Tenure: float = Field(ge=0, le=20)
    Balance: float = Field(ge=0)
    NumOfProducts: float = Field(ge=1, le=4)
    HasCrCard: float = Field(ge=0, le=1)
    IsActiveMember: float = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0)
    Satisfaction_Score: float = Field(ge=1, le=5, alias="Satisfaction Score")
    Card_Type: CardType = Field(alias="Card Type")
    Point_Earned: float = Field(ge=0, le=1000, alias="Point Earned")

    @field_validator("Geography", "Gender", "Card_Type")
    @classmethod
    def _known_category(cls, v: str, info) -> str:
        # Field names use underscores for the API, the schema uses the CSV
        # spelling ("Card Type"). Map before lookup.
        from src.schema import API_TO_CSV

        column = API_TO_CSV.get(info.field_name, info.field_name)
        allowed = VALID_CATEGORIES[column]
        if v not in allowed:
            raise ValueError(f"must be one of {allowed}")
        return v

    def to_csv_names(self) -> dict:
        """Map API field names to the CSV column names the pipeline expects."""
        from src.schema import API_TO_CSV

        raw = self.model_dump(by_alias=False)
        return {API_TO_CSV.get(k, k): v for k, v in raw.items()}


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    data: list[CustomerFeatures] = Field(min_length=1)


class BatchPredictRequest(BaseModel):
    """Batch request; capped at MAX_BATCH_ROWS by the router."""

    model_config = ConfigDict(extra="forbid")
    data: list[CustomerFeatures] = Field(min_length=1)


class PredictionItem(BaseModel):
    request_id: str
    customer_index: int
    prediction: int
    probability: float
    label: str
    model_version: str | None = None
    served_by: str = "champion"


class PredictResponse(BaseModel):
    status: str = "success"
    predictions: list[PredictionItem]
    model_version: str | None = None


class BatchPredictResponse(BaseModel):
    status: str = "success"
    predictions: list[PredictionItem]
    model_version: str | None = None
    n_rows: int
    latency_ms: float


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=8, max_length=64)
    actual: int = Field(ge=0, le=1)


class FeedbackResponse(BaseModel):
    status: str
    request_id: str
    stored: bool


class ModelInfoResponse(BaseModel):
    champion: dict | None = None
    challenger: dict | None = None
    rollout: dict | None = None


class RolloutState(BaseModel):
    mode: Literal["off", "shadow", "canary"] = "off"
    canary_percent: float = Field(default=0.0, ge=0, le=100)
    challenger_version: str | None = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    model_stage: str
    model_uri: str
    error: str | None = None


# Alias kept for the legacy endpoint's response_model.
class PredictionResponse(BaseModel):
    status: str
    predictions: list[dict]

from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import PAIR_STEMS, build_symmetric_features

MODEL_PATH = Path("models/compatibility_model.joblib")

app = FastAPI(title="Friendship Compatibility API", version="1.0.0")


class PersonProfile(BaseModel):
    age: int = Field(..., ge=18, le=100)
    education: int = Field(..., ge=1, le=5)
    location: Literal["Urban", "Suburban", "Rural"]
    career_field: str
    career_ambition: float = Field(..., ge=0.0, le=1.0)
    openness: float = Field(..., ge=0.0, le=1.0)
    extraversion: float = Field(..., ge=0.0, le=1.0)
    agreeableness: float = Field(..., ge=0.0, le=1.0)
    conscientiousness: float = Field(..., ge=0.0, le=1.0)
    chronotype: float = Field(..., ge=0.0, le=1.0)
    spontaneity: float = Field(..., ge=0.0, le=1.0)
    emotional_expressiveness: float = Field(..., ge=0.0, le=1.0)


class PairRequest(BaseModel):
    person_a: PersonProfile
    person_b: PersonProfile


class PredictionResponse(BaseModel):
    probability: float
    compatible: bool
    threshold: float
    model_name: str


@app.on_event("startup")
def load_artifact() -> None:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model artifact not found at {MODEL_PATH}")
    bundle = joblib.load(MODEL_PATH)
    app.state.pipeline = bundle["pipeline"]
    app.state.threshold = float(bundle.get("threshold", 0.33))
    app.state.features = bundle.get("features")
    app.state.pair_stems = bundle.get("pair_stems", PAIR_STEMS)
    app.state.model_name = bundle.get("model_name", "logreg")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PairRequest) -> PredictionResponse:
    try:
        row: dict[str, object] = {}
        for k, v in payload.person_a.model_dump().items():
            row[f"a_{k}"] = v
        for k, v in payload.person_b.model_dump().items():
            row[f"b_{k}"] = v

        df_pair = pd.DataFrame([row])
        X = build_symmetric_features(
            df_pair,
            pair_stems=app.state.pair_stems,
            feature_order=app.state.features,
        )
        prob = float(app.state.pipeline.predict_proba(X)[0, 1])
        threshold = app.state.threshold

        return PredictionResponse(
            probability=round(prob, 4),
            compatible=prob >= threshold,
            threshold=threshold,
            model_name=app.state.model_name,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
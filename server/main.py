"""CardioSense FastAPI Backend.

Wraps the existing ML pipeline (`models/best_model.pkl`), SHAP explainability
(`src/explain.py`), and clinical recommendation engine (`src/recommend.py`),
and serves the static `web/` frontend at `/`.
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explain import (
    FEATURE_ORDER,
    READABLE_LIST,
    compute_linear_shap_array,
    explain_patient,
    preprocess_features,
)
from src.recommend import (
    LOW_RISK_MAX,
    MODERATE_RISK_MAX,
    classify_risk_level,
    generate_recommendations,
)
from src.train import load_and_split_data

DATA_PATH = PROJECT_ROOT / "data" / "framingham.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
WEB_DIR = PROJECT_ROOT / "web"

FEATURE_SPECS: list[dict[str, Any]] = [
    {
        "name": "age",
        "label": "Age",
        "unit": "years",
        "type": "integer",
        "section": "Demographics",
        "min": 20,
        "max": 100,
        "step": 1,
        "default": 52,
        "description": "Patient age in years (Framingham cohort range: 32–70).",
    },
    {
        "name": "male",
        "label": "Biological Sex",
        "unit": "0=Female, 1=Male",
        "type": "select",
        "section": "Demographics",
        "min": 0,
        "max": 1,
        "step": 1,
        "default": 1,
        "options": [{"value": 0, "label": "Female (0)"}, {"value": 1, "label": "Male (1)"}],
        "description": "Biological sex at birth (0 = Female, 1 = Male).",
    },
    {
        "name": "education",
        "label": "Education Level",
        "unit": "1–4 scale",
        "type": "select",
        "section": "Demographics",
        "min": 1,
        "max": 4,
        "step": 1,
        "default": 2,
        "options": [
            {"value": 1, "label": "1 — Some High School"},
            {"value": 2, "label": "2 — High School / GED"},
            {"value": 3, "label": "3 — Some College / Vocational"},
            {"value": 4, "label": "4 — College Degree+"},
        ],
        "description": "Highest education level completed (1 to 4).",
    },
    {
        "name": "currentSmoker",
        "label": "Current Smoker",
        "unit": "Yes / No",
        "type": "boolean",
        "section": "Lifestyle",
        "min": 0,
        "max": 1,
        "step": 1,
        "default": 0,
        "description": "Whether the patient currently smokes tobacco.",
    },
    {
        "name": "cigsPerDay",
        "label": "Cigarettes per Day",
        "unit": "cigs/day",
        "type": "number",
        "section": "Lifestyle",
        "min": 0,
        "max": 80,
        "step": 1,
        "default": 0,
        "description": "Average cigarettes smoked per day (0 for non-smokers).",
    },
    {
        "name": "sysBP",
        "label": "Systolic Blood Pressure",
        "unit": "mmHg",
        "type": "number",
        "section": "Clinical",
        "min": 70.0,
        "max": 300.0,
        "step": 1.0,
        "default": 134.0,
        "description": "Systolic blood pressure in mmHg (Elevated >= 130, Stage 2 >= 140).",
    },
    {
        "name": "diaBP",
        "label": "Diastolic Blood Pressure",
        "unit": "mmHg",
        "type": "number",
        "section": "Clinical",
        "min": 40.0,
        "max": 180.0,
        "step": 1.0,
        "default": 84.0,
        "description": "Diastolic blood pressure in mmHg (Elevated >= 80, Stage 2 >= 90). Must be below Systolic BP.",
    },
    {
        "name": "totChol",
        "label": "Total Cholesterol",
        "unit": "mg/dL",
        "type": "number",
        "section": "Clinical",
        "min": 80.0,
        "max": 700.0,
        "step": 1.0,
        "default": 238.0,
        "description": "Total serum cholesterol in mg/dL (Borderline >= 200, High >= 240).",
    },
    {
        "name": "BMI",
        "label": "Body Mass Index (BMI)",
        "unit": "kg/m²",
        "type": "number",
        "section": "Clinical",
        "min": 12.0,
        "max": 70.0,
        "step": 0.1,
        "default": 26.4,
        "description": "Body Mass Index in kg/m² (Overweight >= 25, Obese >= 30).",
    },
    {
        "name": "heartRate",
        "label": "Resting Heart Rate",
        "unit": "bpm",
        "type": "number",
        "section": "Clinical",
        "min": 35.0,
        "max": 180.0,
        "step": 1.0,
        "default": 75.0,
        "description": "Resting heart rate in beats per minute.",
    },
    {
        "name": "glucose",
        "label": "Fasting Glucose",
        "unit": "mg/dL",
        "type": "number",
        "section": "Clinical",
        "min": 35.0,
        "max": 500.0,
        "step": 1.0,
        "default": 88.0,
        "description": "Fasting blood glucose in mg/dL (Impaired >= 100, Diabetic >= 126).",
    },
    {
        "name": "prevalentHyp",
        "label": "Hypertension History",
        "unit": "Yes / No",
        "type": "boolean",
        "section": "Clinical",
        "min": 0,
        "max": 1,
        "step": 1,
        "default": 0,
        "description": "Prior clinical diagnosis of hypertension.",
    },
    {
        "name": "BPMeds",
        "label": "On BP Medication",
        "unit": "Yes / No",
        "type": "boolean",
        "section": "Clinical",
        "min": 0,
        "max": 1,
        "step": 1,
        "default": 0,
        "description": "Currently taking blood-pressure-lowering medication.",
    },
    {
        "name": "diabetes",
        "label": "Diabetes History",
        "unit": "Yes / No",
        "type": "boolean",
        "section": "Clinical",
        "min": 0,
        "max": 1,
        "step": 1,
        "default": 0,
        "description": "Prior clinical diagnosis of diabetes mellitus.",
    },
    {
        "name": "prevalentStroke",
        "label": "Prior Stroke History",
        "unit": "Yes / No",
        "type": "boolean",
        "section": "Clinical",
        "min": 0,
        "max": 1,
        "step": 1,
        "default": 0,
        "description": "History of prior stroke.",
    },
]


class PatientInput(BaseModel):
    """Validated 15-field Framingham patient payload."""

    age: float = Field(..., ge=20, le=100)
    male: int = Field(..., ge=0, le=1)
    education: float = Field(..., ge=1, le=4)
    currentSmoker: int = Field(..., ge=0, le=1)
    cigsPerDay: float = Field(..., ge=0, le=80)
    BPMeds: float = Field(..., ge=0, le=1)
    prevalentStroke: int = Field(..., ge=0, le=1)
    prevalentHyp: int = Field(..., ge=0, le=1)
    diabetes: int = Field(..., ge=0, le=1)
    totChol: float = Field(..., ge=80, le=700)
    sysBP: float = Field(..., ge=70, le=300)
    diaBP: float = Field(..., ge=40, le=180)
    BMI: float = Field(..., ge=12, le=70)
    heartRate: float = Field(..., ge=35, le=180)
    glucose: float = Field(..., ge=35, le=500)

    @model_validator(mode="after")
    def validate_clinical_consistency(self) -> "PatientInput":
        if self.diaBP >= self.sysBP:
            raise ValueError(
                f"Diastolic BP ({self.diaBP} mmHg) must be lower than Systolic BP ({self.sysBP} mmHg)."
            )
        if self.currentSmoker == 0 and self.cigsPerDay > 0:
            raise ValueError(
                f"Cigarettes per day is {self.cigsPerDay} while Current Smoker is off."
            )
        return self


class ShapContribution(BaseModel):
    label: str
    value: float | None
    shap: float
    direction: str


class RecommendationItem(BaseModel):
    category: str
    title: str
    advice: str
    severity: str


class PredictResponse(BaseModel):
    probability: float
    risk_level: str
    threshold: float
    shap_contributions: list[ShapContribution]
    recommendations: list[RecommendationItem]


_STATE: dict[str, Any] = {}


def _load_resources() -> None:
    """Load model, metadata, SHAP explainer, and test diagnostics once."""
    if _STATE.get("ready"):
        return

    model_path = MODELS_DIR / "best_model.pkl"
    meta_path = MODELS_DIR / "model_metadata.json"
    if not model_path.exists():
        raise RuntimeError(f"Model artifact not found: {model_path}")

    pipeline = joblib.load(model_path)
    metadata = {"tuned_threshold": 0.41, "default_threshold": 0.50, "best_model": "Logistic Regression"}
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    X_train, X_test, _, y_test = load_and_split_data(DATA_PATH)
    X_train_proc = preprocess_features(pipeline, X_train, readable_names=True)
    train_means = X_train_proc.values.mean(axis=0)

    probs = pipeline.predict_proba(X_test[FEATURE_ORDER])[:, 1]
    tuned_t = float(metadata.get("tuned_threshold", 0.41))
    default_t = float(metadata.get("default_threshold", 0.50))

    tn_t, fp_t, fn_t, tp_t = confusion_matrix(y_test, (probs >= tuned_t).astype(int)).ravel()
    tn_d, fp_d, fn_d, tp_d = confusion_matrix(y_test, (probs >= default_t).astype(int)).ravel()

    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc_val = float(roc_auc_score(y_test, probs))
    step = max(1, len(fpr) // 50)
    roc_points = [
        {"fpr": round(float(f), 4), "tpr": round(float(t), 4)}
        for f, t in zip(fpr[::step], tpr[::step])
    ]
    if roc_points[-1]["fpr"] != 1.0 or roc_points[-1]["tpr"] != 1.0:
        roc_points.append({"fpr": 1.0, "tpr": 1.0})

    # Global mean |SHAP| feature importance across held-out test set
    X_test_proc = preprocess_features(pipeline, X_test, readable_names=True)
    sv_values = compute_linear_shap_array(pipeline, X_test_proc, train_means)
    mean_abs_shap = np.abs(sv_values).mean(axis=0)
    feat_imp = [
        {"label": name, "mean_abs_shap": round(float(val), 4)}
        for name, val in zip(READABLE_LIST, mean_abs_shap)
    ]
    feat_imp.sort(key=lambda x: x["mean_abs_shap"], reverse=True)

    _STATE["pipeline"] = pipeline
    _STATE["metadata"] = metadata
    _STATE["train_means"] = train_means
    _STATE["dataset"] = {
        "rows": int(len(X_train) + len(X_test)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": len(FEATURE_ORDER),
    }
    _STATE["confusion_matrices"] = {
        "tuned_threshold": {
            "threshold": tuned_t,
            "tn": int(tn_t),
            "fp": int(fp_t),
            "fn": int(fn_t),
            "tp": int(tp_t),
        },
        "default_threshold": {
            "threshold": default_t,
            "tn": int(tn_d),
            "fp": int(fp_d),
            "fn": int(fn_d),
            "tp": int(tp_d),
        },
    }
    _STATE["roc_curve"] = {
        "model": metadata.get("best_model", "Logistic Regression"),
        "auc": round(roc_auc_val, 4),
        "points": roc_points,
    }
    _STATE["feature_importance"] = feat_imp[:10]
    _STATE["ready"] = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_resources()
    yield
    _STATE.clear()


app = FastAPI(
    title="CardioSense API",
    description="Explainable 10-year Coronary Heart Disease risk prediction & prevention API.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    details = [
        {
            "field": " -> ".join(str(x) for x in err.get("loc", [])),
            "message": err.get("msg", "Invalid value"),
        }
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={"error": "Invalid patient input", "details": details},
    )


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    _load_resources()
    meta = _STATE["metadata"]
    return {
        "status": "ok",
        "model_loaded": True,
        "best_model": meta.get("best_model", "Logistic Regression"),
        "threshold": float(meta.get("tuned_threshold", 0.41)),
    }


@app.get("/api/features")
def get_features() -> dict[str, Any]:
    return {
        "features": FEATURE_SPECS,
        "risk_cutoffs": {
            "low_max": LOW_RISK_MAX,
            "moderate_max": MODERATE_RISK_MAX,
        },
    }


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    _load_resources()
    comp_path = REPORTS_DIR / "model_comparison.csv"
    if not comp_path.exists():
        raise HTTPException(status_code=404, detail=f"Comparison table not found at {comp_path}")

    comp_df = pd.read_csv(comp_path)
    meta = _STATE["metadata"]
    return {
        "best_model": meta.get("best_model", "Logistic Regression"),
        "chosen_threshold": float(meta.get("tuned_threshold", 0.41)),
        "default_threshold": float(meta.get("default_threshold", 0.50)),
        "dataset": _STATE["dataset"],
        "test_metrics": meta.get("test_metrics_at_tuned_threshold", {}),
        "confusion_matrix": _STATE["confusion_matrices"]["tuned_threshold"],
        "confusion_matrix_default": _STATE["confusion_matrices"]["default_threshold"],
        "roc_curve": _STATE["roc_curve"],
        "feature_importance": _STATE["feature_importance"],
        "model_comparison": comp_df.to_dict(orient="records"),
    }


@app.post("/api/predict", response_model=PredictResponse)
def predict(patient: PatientInput) -> PredictResponse:
    _load_resources()
    pipeline = _STATE["pipeline"]
    train_means = _STATE["train_means"]
    threshold = float(_STATE["metadata"].get("tuned_threshold", 0.41))

    patient_df = pd.DataFrame([patient.model_dump()])[FEATURE_ORDER]
    explanation = explain_patient(
        patient_df,
        pipeline=pipeline,
        threshold=threshold,
        top_k=8,
        train_means=train_means,
    )

    prob = float(explanation["predicted_probability"])
    risk_level = classify_risk_level(prob)
    recs_raw = generate_recommendations(patient_df, explanation["top_features"])

    shap_contributions = [
        ShapContribution(
            label=item["feature"],
            value=item["value"],
            shap=item["shap_value"],
            direction=item["direction"],
        )
        for item in explanation["top_features"]
    ]

    recommendations = [
        RecommendationItem(
            category=rec["category"],
            title=f"{rec['category']} ({rec['observed']} · Target: {rec['guideline_target']})",
            advice=rec["recommendation"],
            severity=rec["severity"],
        )
        for rec in recs_raw
    ]

    return PredictResponse(
        probability=prob,
        risk_level=risk_level,
        threshold=float(explanation["threshold"]),
        shap_contributions=shap_contributions,
        recommendations=recommendations,
    )


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


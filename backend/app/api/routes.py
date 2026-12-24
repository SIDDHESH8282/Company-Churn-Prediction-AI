import io
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import pandas as pd
import urllib.request
from fastapi import APIRouter, File, Form, Header, HTTPException, Query, UploadFile, status
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..ai.retention_advisor import generate_retention_advice
from ..core.config import settings
from ..core.logging_config import logger
from ..database import sqlite_repo
from ..ml.automl import SHAP_AVAILABLE, XGBOOST_AVAILABLE, inspect_dataframe, universal_model_cache
from ..services.chat_assistant import answer_analytics_question
from ..services.data_engineering import get_csv_template_content
from ..services.industry_datasets import PUBLIC_DATASET_CATALOG, generate_industry_synthetic_dataset
from ..services.pipeline_service import (
    ensure_active_model_loaded,
    persist_universal_dataset,
    run_training_pipeline,
    score_dataset_customers,
)
from ..services.segmentation import compute_customer_segments

router = APIRouter(prefix="/api")


class CreateProfileRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    industry: str = Field(default="telecom")
    description: Optional[str] = Field(default=None, max_length=500)


class GenerateSyntheticRequest(BaseModel):
    industry: Optional[str] = None
    n_rows: int = Field(default=1200, ge=120, le=10000)
    name: Optional[str] = Field(default=None, max_length=150)
    activate: bool = True
    auto_train: bool = True
    seed: int = 42


class TrainAutoMLRequest(BaseModel):
    dataset_id: Optional[int] = None
    target_column: Optional[str] = None
    id_column: Optional[str] = None
    timestamp_column: Optional[str] = None
    excluded_columns: Optional[List[str]] = None
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)
    random_state: int = Field(default=42, ge=0, le=99999)
    include_xgboost: bool = True


class UniversalPredictRequest(BaseModel):
    external_customer_id: Optional[str] = None
    features: Optional[Dict[str, Any]] = None
    save_prediction: bool = False
    model_config = {"extra": "allow"}


class BatchPredictRequest(BaseModel):
    customers: List[Dict[str, Any]] = Field(..., min_length=1, max_length=500)


class UniversalSimulatorRequest(BaseModel):
    customer_id: Optional[int] = None
    base_profile: Optional[Dict[str, Any]] = None
    modifications: Dict[str, Any] = Field(default_factory=dict)


class RetentionAdviceRequest(BaseModel):
    force_refresh: bool = False


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)


def _get_profile_id(
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = None,
) -> int:
    candidate = profile_id
    if candidate is None and x_profile_id and x_profile_id.strip().isdigit():
        candidate = int(x_profile_id.strip())
    try:
        return sqlite_repo.resolve_profile_id(candidate)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


def _customer_feature_dict(c: Dict[str, Any]) -> Dict[str, Any]:
    extras = c.get("extra_features") or {}
    merged = {**c, **extras}
    merged["external_customer_id"] = c["external_customer_id"]
    return merged


def _extract_predict_payload(body: UniversalPredictRequest) -> Dict[str, Any]:
    if body.features and isinstance(body.features, dict):
        return dict(body.features)
    raw = body.model_dump()
    raw.pop("features", None)
    raw.pop("save_prediction", None)
    return raw


def _profile_baseline_stats(pid: int, ds_id: int) -> Dict[str, Any]:
    with sqlite_repo.get_conn() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS total,
                   COUNT(actual_churn) AS labeled,
                   SUM(CASE WHEN actual_churn = 1 THEN 1 ELSE 0 END) AS churned,
                   AVG(predicted_churn_prob) AS avg_pred
            FROM customers WHERE profile_id = ? AND dataset_id = ?
            """,
            (pid, ds_id),
        ).fetchone()
    labeled = int(row["labeled"] or 0)
    churned = int(row["churned"] or 0)
    return {
        "total_customers": int(row["total"] or 0),
        "actual_churn_rate": round(churned / labeled * 100, 2) if labeled else None,
        "avg_predicted_churn_rate": round(float(row["avg_pred"]) * 100, 2) if row["avg_pred"] is not None else None,
    }


# ---------------- Health & Profiles ----------------
@router.get("/health")
def health_check(
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    pid = _get_profile_id(profile_id, x_profile_id)
    profile = sqlite_repo.get_profile(pid)
    ds = sqlite_repo.get_active_dataset(pid)
    model = sqlite_repo.get_active_model(pid)
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "database_connected": True,
        "active_profile": profile,
        "active_dataset": ds["name"] if ds else None,
        "active_dataset_synthetic": ds["is_synthetic"] if ds else None,
        "active_model": model["version_tag"] if model else None,
        "xgboost_available": XGBOOST_AVAILABLE,
        "shap_available": SHAP_AVAILABLE or XGBOOST_AVAILABLE,
        "openai_configured": settings.openai_configured,
        "industries": sqlite_repo.INDUSTRIES,
        "risk_thresholds": {
            "medium": settings.RISK_THRESHOLD_MEDIUM,
            "high": settings.RISK_THRESHOLD_HIGH,
            "critical": settings.RISK_THRESHOLD_CRITICAL,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/profiles")
def list_profiles():
    return sqlite_repo.list_profiles()


@router.post("/profiles", status_code=status.HTTP_201_CREATED)
def create_profile(payload: CreateProfileRequest):
    if payload.industry not in sqlite_repo.INDUSTRIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported industry '{payload.industry}'. Allowed: {list(sqlite_repo.INDUSTRIES.keys())}",
        )
    return sqlite_repo.create_profile(
        name=payload.name,
        industry=payload.industry,
        description=payload.description,
    )


@router.delete("/profiles/{profile_id}")
def delete_profile(profile_id: int):
    try:
        deleted = sqlite_repo.delete_profile(profile_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not deleted:
        raise HTTPException(status_code=404, detail="Profile not found.")
    universal_model_cache.clear_profile(profile_id)
    return {"deleted": True, "profile_id": profile_id}


# ---------------- Dashboard Summary (Universal + Profile-Scoped) ----------------
@router.get("/dashboard/summary")
def dashboard_summary(
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    pid = _get_profile_id(profile_id, x_profile_id)
    profile = sqlite_repo.get_profile(pid)
    ds = sqlite_repo.get_active_dataset(pid)
    model = sqlite_repo.get_active_model(pid)

    if not ds:
        return {
            "has_data": False,
            "profile": profile,
            "dataset": None,
            "kpis": {},
            "charts": {},
            "top_high_risk_customers": [],
            "active_model": None,
            "has_churn_trend": False,
            "openai_configured": settings.openai_configured,
        }

    ds_id = ds["id"]
    with sqlite_repo.get_conn() as conn:
        totals = conn.execute(
            """
            SELECT COUNT(*) AS total,
                   COUNT(actual_churn) AS labeled,
                   SUM(CASE WHEN actual_churn = 1 THEN 1 ELSE 0 END) AS churned,
                   SUM(CASE WHEN actual_churn = 0 THEN 1 ELSE 0 END) AS retained,
                   AVG(monthly_charges) AS avg_monthly,
                   AVG(tenure) AS avg_tenure,
                   AVG(predicted_churn_prob) AS avg_pred
            FROM customers WHERE profile_id = ? AND dataset_id = ?
            """,
            (pid, ds_id),
        ).fetchone()

        risk_rows = conn.execute(
            """
            SELECT predicted_risk_category AS cat, COUNT(*) AS cnt
            FROM customers WHERE profile_id = ? AND dataset_id = ? AND predicted_risk_category IS NOT NULL
            GROUP BY predicted_risk_category
            """,
            (pid, ds_id),
        ).fetchall()

        contract_rows = conn.execute(
            """
            SELECT contract, COUNT(*) AS cnt, AVG(actual_churn) AS act, AVG(predicted_churn_prob) AS pred
            FROM customers WHERE profile_id = ? AND dataset_id = ? AND contract IS NOT NULL
            GROUP BY contract
            """,
            (pid, ds_id),
        ).fetchall()

        payment_rows = conn.execute(
            """
            SELECT payment_method, COUNT(*) AS cnt, AVG(actual_churn) AS act, AVG(predicted_churn_prob) AS pred
            FROM customers WHERE profile_id = ? AND dataset_id = ? AND payment_method IS NOT NULL
            GROUP BY payment_method
            """,
            (pid, ds_id),
        ).fetchall()

        internet_rows = conn.execute(
            """
            SELECT internet_service, COUNT(*) AS cnt, AVG(actual_churn) AS act, AVG(predicted_churn_prob) AS pred
            FROM customers WHERE profile_id = ? AND dataset_id = ? AND internet_service IS NOT NULL
            GROUP BY internet_service
            """,
            (pid, ds_id),
        ).fetchall()

        tenure_rows = conn.execute(
            "SELECT tenure, actual_churn, predicted_churn_prob FROM customers WHERE profile_id = ? AND dataset_id = ? AND tenure IS NOT NULL",
            (pid, ds_id),
        ).fetchall()

        charges_rows = conn.execute(
            "SELECT monthly_charges, actual_churn, predicted_churn_prob FROM customers WHERE profile_id = ? AND dataset_id = ? AND monthly_charges IS NOT NULL",
            (pid, ds_id),
        ).fetchall()

        top_risk_rows = conn.execute(
            """
            SELECT id, external_customer_id, contract, tenure, monthly_charges,
                   predicted_churn_prob, predicted_risk_category, actual_churn
            FROM customers
            WHERE profile_id = ? AND dataset_id = ? AND predicted_churn_prob IS NOT NULL
            ORDER BY predicted_churn_prob DESC LIMIT 8
            """,
            (pid, ds_id),
        ).fetchall()

        # Genuine churn trend ONLY if timestamp column exists
        trend_rows = conn.execute(
            """
            SELECT SUBSTR(event_timestamp, 1, 7) AS period,
                   COUNT(*) AS customers,
                   AVG(actual_churn) AS actual_rate,
                   AVG(predicted_churn_prob) AS pred_rate
            FROM customers
            WHERE profile_id = ? AND dataset_id = ? AND event_timestamp IS NOT NULL AND LENGTH(event_timestamp) >= 7
            GROUP BY period
            ORDER BY period ASC
            """,
            (pid, ds_id),
        ).fetchall()

    total_customers = int(totals["total"] or 0)
    labeled_count = int(totals["labeled"] or 0)
    churned_count = int(totals["churned"] or 0)
    retained_count = int(totals["retained"] or 0)
    actual_churn_rate = round(churned_count / labeled_count, 4) if labeled_count > 0 else None

    risk_map = {r["cat"]: int(r["cnt"]) for r in risk_rows}
    risk_distribution = [{"category": c, "count": risk_map.get(c, 0)} for c in ["Low", "Medium", "High", "Critical"]]

    by_contract = [
        {
            "contract": r["contract"] or "Unknown",
            "customers": int(r["cnt"]),
            "actual_churn_rate": round(float(r["act"]) * 100, 1) if r["act"] is not None else None,
            "avg_predicted_rate": round(float(r["pred"]) * 100, 1) if r["pred"] is not None else None,
        }
        for r in contract_rows
    ]
    by_contract.sort(key=lambda x: (x["actual_churn_rate"] or x["avg_predicted_rate"] or 0), reverse=True)

    by_payment = [
        {
            "payment_method": r["payment_method"] or "Unknown",
            "customers": int(r["cnt"]),
            "actual_churn_rate": round(float(r["act"]) * 100, 1) if r["act"] is not None else None,
            "avg_predicted_rate": round(float(r["pred"]) * 100, 1) if r["pred"] is not None else None,
        }
        for r in payment_rows
    ]
    by_payment.sort(key=lambda x: (x["actual_churn_rate"] or x["avg_predicted_rate"] or 0), reverse=True)

    by_internet = [
        {
            "internet_service": r["internet_service"] or "Unknown",
            "customers": int(r["cnt"]),
            "actual_churn_rate": round(float(r["act"]) * 100, 1) if r["act"] is not None else None,
            "avg_predicted_rate": round(float(r["pred"]) * 100, 1) if r["pred"] is not None else None,
        }
        for r in internet_rows
    ]

    by_tenure = []
    if tenure_rows:
        t_vals = [float(r[0]) for r in tenure_rows]
        max_t = max(t_vals) if t_vals else 72
        if max_t > 24:
            buckets = [("0-12", 0, 12), ("13-24", 13, 24), ("25-36", 25, 36), ("37-48", 37, 48), ("49-60", 49, 60), ("61+", 61, 1e9)]
        else:
            buckets = [("0-3", 0, 3), ("4-6", 4, 6), ("7-12", 7, 12), ("13+", 13, 1e9)]
        for label, lo, hi in buckets:
            sub = [r for r in tenure_rows if lo <= float(r[0]) <= hi]
            if not sub:
                continue
            acts = [r[1] for r in sub if r[1] is not None]
            preds = [r[2] for r in sub if r[2] is not None]
            by_tenure.append(
                {
                    "bucket": label,
                    "customers": len(sub),
                    "actual_churn_rate": round(sum(acts) / len(acts) * 100, 1) if acts else None,
                    "avg_predicted_rate": round(sum(preds) / len(preds) * 100, 1) if preds else None,
                }
            )

    by_charges = []
    if charges_rows:
        c_vals = [float(r[0]) for r in charges_rows]
        q_edges = sorted(set(round(float(pd.Series(c_vals).quantile(q)), 0) for q in [0, 0.25, 0.5, 0.75, 1.0]))
        if len(q_edges) >= 3:
            for i in range(len(q_edges) - 1):
                lo, hi = q_edges[i], q_edges[i + 1]
                sub = [r for r in charges_rows if (lo <= float(r[0]) <= hi if i == len(q_edges) - 2 else lo <= float(r[0]) < hi)]
                if not sub:
                    continue
                acts = [r[1] for r in sub if r[1] is not None]
                preds = [r[2] for r in sub if r[2] is not None]
                by_charges.append(
                    {
                        "bucket": f"${int(lo)}–${int(hi)}",
                        "customers": len(sub),
                        "actual_churn_rate": round(sum(acts) / len(acts) * 100, 1) if acts else None,
                        "avg_predicted_rate": round(sum(preds) / len(preds) * 100, 1) if preds else None,
                    }
                )

    churn_trend = [
        {
            "period": r["period"],
            "customers": int(r["customers"]),
            "actual_churn_rate": round(float(r["actual_rate"]) * 100, 1) if r["actual_rate"] is not None else None,
            "avg_predicted_rate": round(float(r["pred_rate"]) * 100, 1) if r["pred_rate"] is not None else None,
        }
        for r in trend_rows
        if r["period"]
    ]

    segments = sqlite_repo.list_segments(ds_id, pid)
    segment_chart = [
        {
            "name": s["name"],
            "customers": s["customer_count"],
            "avg_tenure": s["avg_tenure"],
            "avg_monthly_charges": s["avg_monthly_charges"],
            "actual_churn_rate": round(s["actual_churn_rate"] * 100, 1) if s["actual_churn_rate"] is not None else None,
            "avg_predicted_rate": round(s["avg_predicted_churn_prob"] * 100, 1) if s["avg_predicted_churn_prob"] is not None else None,
        }
        for s in segments
    ]

    return {
        "has_data": True,
        "profile": profile,
        "dataset": {
            "id": ds["id"],
            "name": ds["name"],
            "domain": ds["domain"],
            "source_type": ds["source_type"],
            "is_synthetic": ds["is_synthetic"],
            "has_churn_labels": ds["has_churn_labels"],
            "has_timestamps": bool(churn_trend),
            "target_column": ds.get("target_column"),
            "timestamp_column": ds.get("timestamp_column"),
            "row_count": ds["row_count"],
            "column_count": ds["column_count"],
        },
        "has_churn_trend": len(churn_trend) >= 2,
        "kpis": {
            "total_customers": total_customers,
            "actual_churn_rate": round(actual_churn_rate * 100, 2) if actual_churn_rate is not None else None,
            "actual_churn_count": churned_count,
            "retained_count": retained_count,
            "high_risk_customers": risk_map.get("High", 0),
            "critical_risk_customers": risk_map.get("Critical", 0),
            "medium_risk_customers": risk_map.get("Medium", 0),
            "low_risk_customers": risk_map.get("Low", 0),
            "avg_monthly_charges": round(float(totals["avg_monthly"]), 2) if totals["avg_monthly"] is not None else None,
            "avg_tenure": round(float(totals["avg_tenure"]), 1) if totals["avg_tenure"] is not None else None,
            "avg_predicted_churn_rate": round(float(totals["avg_pred"]) * 100, 2) if totals["avg_pred"] is not None else None,
            "model_roc_auc": round(float(model["roc_auc"]), 4) if model else None,
            "model_f1": round(float(model["f1_score"]), 4) if model else None,
            "model_recall": round(float(model["recall"]), 4) if model else None,
        },
        "charts": {
            "actual_churn_distribution": [
                {"name": "Retained", "value": retained_count},
                {"name": "Churned", "value": churned_count},
            ],
            "risk_distribution": risk_distribution,
            "by_contract": by_contract,
            "by_tenure": by_tenure,
            "by_payment_method": by_payment,
            "by_internet_service": by_internet,
            "by_monthly_charges": by_charges,
            "churn_trend": churn_trend,
            "segments": segment_chart,
            "top_churn_factors": (model["global_importance"][:10] if model and model.get("global_importance") else []),
        },
        "top_high_risk_customers": [dict(r) for r in top_risk_rows],
        "active_model": {
            "version_tag": model["version_tag"],
            "display_name": model["display_name"],
            "algorithm": model["algorithm"],
            "roc_auc": model["roc_auc"],
            "explainer_type": model["explainer_type"],
            "input_schema": model.get("input_schema") or [],
        }
        if model
        else None,
        "risk_thresholds": {
            "medium": settings.RISK_THRESHOLD_MEDIUM,
            "high": settings.RISK_THRESHOLD_HIGH,
            "critical": settings.RISK_THRESHOLD_CRITICAL,
        },
        "openai_configured": settings.openai_configured,
    }


# ---------------- Customers (Profile-Scoped) ----------------
@router.get("/customers/export")
def export_customers_csv(
    risk_category: Optional[str] = None,
    contract: Optional[str] = None,
    search: Optional[str] = None,
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    ds = sqlite_repo.get_active_dataset(pid)
    if not ds:
        raise HTTPException(status_code=404, detail="No active dataset for this profile.")
    rows, _ = sqlite_repo.query_customers(
        profile_id=pid,
        dataset_id=ds["id"],
        page=1,
        page_size=10000,
        search=search,
        risk_category=risk_category,
        contract=contract,
    )
    export_rows = []
    for c in rows:
        base = {
            "customer_id": c["external_customer_id"],
            "is_synthetic": c["is_synthetic"],
            "actual_churn": c["actual_churn"],
            "predicted_churn_prob": c["predicted_churn_prob"],
            "predicted_risk_category": c["predicted_risk_category"],
        }
        extras = c.get("extra_features") or {}
        if extras:
            base.update({k: v for k, v in extras.items() if k not in base})
        else:
            base.update({
                "tenure": c["tenure"],
                "contract": c["contract"],
                "internet_service": c["internet_service"],
                "payment_method": c["payment_method"],
                "monthly_charges": c["monthly_charges"],
                "total_charges": c["total_charges"],
            })
        export_rows.append(base)
    buf = io.StringIO()
    pd.DataFrame(export_rows).to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="churnguard_profile_{pid}_customers.csv"'},
    )


@router.get("/customers")
def list_customers(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=5, le=100),
    search: Optional[str] = None,
    risk_category: Optional[str] = None,
    contract: Optional[str] = None,
    internet_service: Optional[str] = None,
    actual_churn: Optional[str] = None,
    segment_id: Optional[int] = None,
    sort_by: str = Query("predicted_churn_prob"),
    sort_dir: str = Query("desc"),
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    pid = _get_profile_id(profile_id, x_profile_id)
    ds = sqlite_repo.get_active_dataset(pid)
    if not ds:
        return {"items": [], "total": 0, "page": page, "page_size": page_size, "total_pages": 0}
    items, total = sqlite_repo.query_customers(
        profile_id=pid,
        dataset_id=ds["id"],
        page=page,
        page_size=page_size,
        search=search,
        risk_category=risk_category,
        contract=contract,
        internet_service=internet_service,
        actual_churn=actual_churn,
        segment_id=segment_id,
        sort_by=sort_by,
        sort_dir=sort_dir,
    )
    return {
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
        "dataset_is_synthetic": ds["is_synthetic"],
        "profile_id": pid,
    }


@router.get("/customers/{customer_id}")
def get_customer_detail(
    customer_id: str,
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    pid = _get_profile_id(profile_id, x_profile_id)
    customer = sqlite_repo.resolve_customer(customer_id, pid)
    if not customer:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found in active profile.")
    return customer


@router.get("/customers/{customer_id}/explanation")
def get_customer_explanation(
    customer_id: str,
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    customer = sqlite_repo.resolve_customer(customer_id, pid)
    if not customer:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found in active profile.")
    active = ensure_active_model_loaded(pid)
    if not active:
        raise HTTPException(status_code=400, detail="No trained AutoML model is active for this profile yet.")
    exp = universal_model_cache.explain_instance(pid, _customer_feature_dict(customer))
    exp["customer_id"] = customer["id"]
    exp["external_customer_id"] = customer["external_customer_id"]
    return exp


@router.post("/customers/{customer_id}/retention-advice")
def create_customer_retention_advice(
    customer_id: str,
    body: RetentionAdviceRequest = RetentionAdviceRequest(),
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    profile = sqlite_repo.get_profile(pid)
    customer = sqlite_repo.resolve_customer(customer_id, pid)
    if not customer:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found in active profile.")
    if not body.force_refresh:
        existing = sqlite_repo.get_latest_recommendation(customer["id"], pid)
        if existing:
            return {
                **existing,
                "external_customer_id": customer["external_customer_id"],
                "industry": profile["industry"],
            }

    active = ensure_active_model_loaded(pid)
    if not active:
        raise HTTPException(status_code=400, detail="No trained AutoML model is active for this profile yet.")

    feat_dict = _customer_feature_dict(customer)
    explanation = universal_model_cache.explain_instance(pid, feat_dict)
    stats = _profile_baseline_stats(pid, customer["dataset_id"])
    advice = generate_retention_advice(
        customer_data=feat_dict,
        churn_prob=explanation["churn_probability"],
        risk_category=explanation["risk_category"],
        explanation=explanation,
        industry=profile["industry"],
        profile_stats=stats,
    )
    saved = sqlite_repo.insert_recommendation(
        {
            "profile_id": pid,
            "customer_id": customer["id"],
            "model_version_tag": explanation["model_version_tag"],
            "churn_probability": explanation["churn_probability"],
            "risk_category": explanation["risk_category"],
            **advice,
        }
    )
    return {
        **saved,
        "external_customer_id": customer["external_customer_id"],
        "industry": profile["industry"],
    }


# ---------------- Dynamic Prediction & Explanation ----------------
@router.post("/predict")
def predict_single(
    payload: UniversalPredictRequest,
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    active = ensure_active_model_loaded(pid)
    if not active:
        raise HTTPException(status_code=400, detail="No active trained model for this profile. Train an AutoML model first.")
    row = _extract_predict_payload(payload)
    prob = round(float(universal_model_cache.predict_proba_batch(pid, [row])[0]), 4)
    risk = settings.classify_risk(prob)
    label = 1 if prob >= settings.RISK_THRESHOLD_HIGH else 0
    if payload.save_prediction:
        sqlite_repo.insert_prediction(
            profile_id=pid,
            external_customer_id=payload.external_customer_id,
            model_version_id=active["id"],
            model_version_tag=active["version_tag"],
            churn_probability=prob,
            predicted_label=label,
            risk_category=risk,
            source="single",
            input_payload=row,
        )
    return {
        "external_customer_id": payload.external_customer_id,
        "churn_probability": prob,
        "churn_probability_pct": round(prob * 100, 1),
        "predicted_label": label,
        "predicted_churn": (label == 1),
        "risk_category": risk,
        "model_version_tag": active["version_tag"],
        "model_algorithm": active["algorithm"],
        "thresholds": {
            "medium": settings.RISK_THRESHOLD_MEDIUM,
            "high": settings.RISK_THRESHOLD_HIGH,
            "critical": settings.RISK_THRESHOLD_CRITICAL,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.post("/predict/explanation")
def explain_ad_hoc(
    payload: UniversalPredictRequest,
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    active = ensure_active_model_loaded(pid)
    if not active:
        raise HTTPException(status_code=400, detail="No active trained model for this profile.")
    row = _extract_predict_payload(payload)
    exp = universal_model_cache.explain_instance(pid, row)
    exp["external_customer_id"] = payload.external_customer_id or "AD-HOC"
    return exp


@router.post("/predict/batch")
def predict_batch(
    payload: BatchPredictRequest,
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    active = ensure_active_model_loaded(pid)
    if not active:
        raise HTTPException(status_code=400, detail="No active trained model for this profile.")
    probs = universal_model_cache.predict_proba_batch(pid, payload.customers)
    now_iso = datetime.now(timezone.utc).isoformat()
    thresholds = {
        "medium": settings.RISK_THRESHOLD_MEDIUM,
        "high": settings.RISK_THRESHOLD_HIGH,
        "critical": settings.RISK_THRESHOLD_CRITICAL,
    }
    dist = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}
    results = []
    for d, p in zip(payload.customers, probs):
        pr = round(float(p), 4)
        risk = settings.classify_risk(pr)
        dist[risk] += 1
        label = 1 if pr >= settings.RISK_THRESHOLD_HIGH else 0
        results.append(
            {
                "external_customer_id": d.get("external_customer_id") or d.get("customer_id") or d.get("account_id"),
                "churn_probability": pr,
                "churn_probability_pct": round(pr * 100, 1),
                "predicted_label": label,
                "predicted_churn": (label == 1),
                "risk_category": risk,
                "model_version_tag": active["version_tag"],
                "model_algorithm": active["algorithm"],
                "thresholds": thresholds,
                "timestamp": now_iso,
            }
        )
    return {"count": len(results), "model_version_tag": active["version_tag"], "risk_distribution": dist, "predictions": results}


@router.post("/predict/batch-csv")
async def predict_batch_csv(
    file: UploadFile = File(...),
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
    raw = await file.read()
    if len(raw) > settings.MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.MAX_UPLOAD_SIZE_MB} MB limit.")
    active = ensure_active_model_loaded(pid)
    if not active:
        raise HTTPException(status_code=400, detail="No active trained model for this profile.")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to parse CSV: {exc}")
    if len(df) == 0:
        raise HTTPException(status_code=400, detail="CSV contains no rows.")

    df.columns = [str(c).strip() for c in df.columns]
    rows = df.to_dict(orient="records")
    probs = universal_model_cache.predict_proba_batch(pid, rows)
    dist = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}
    preds = []
    for i, (r, p) in enumerate(zip(rows, probs)):
        pr = round(float(p), 4)
        risk = settings.classify_risk(pr)
        dist[risk] += 1
        ext_id = r.get("customerID") or r.get("customer_id") or r.get("account_id") or r.get("subscriber_id") or r.get("record_id") or f"ROW-{i+1}"
        preds.append(
            {
                "external_customer_id": str(ext_id),
                "tenure": r.get("tenure") or r.get("tenure_months") or r.get("months_active"),
                "contract": r.get("Contract") or r.get("contract") or r.get("billing_cycle") or r.get("plan_tier") or "—",
                "monthly_charges": r.get("MonthlyCharges") or r.get("monthly_charges") or r.get("mrr") or r.get("monthly_fee") or r.get("monthly_value") or 0,
                "churn_probability": pr,
                "churn_probability_pct": round(pr * 100, 1),
                "risk_category": risk,
            }
        )
    preds.sort(key=lambda x: x["churn_probability"], reverse=True)
    return {"count": len(preds), "model_version_tag": active["version_tag"], "risk_distribution": dist, "predictions": preds[:500]}


# ---------------- Universal Dataset Engine ----------------
@router.get("/datasets")
def list_datasets(
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    return sqlite_repo.list_datasets(pid)


@router.get("/datasets/template")
def download_csv_template(industry: str = Query("telecom")):
    if industry == "telecom":
        content = get_csv_template_content()
    else:
        df = generate_industry_synthetic_dataset(industry, n_rows=3, seed=7)
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        content = buf.getvalue()
    return PlainTextResponse(
        content=content,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="churnguard_{industry}_template.csv"'},
    )


@router.get("/datasets/public-catalog")
def get_public_catalog():
    return PUBLIC_DATASET_CATALOG


@router.post("/datasets/download-public")
def download_public_dataset(
    catalog_key: str = Query("ibm_telco"),
    auto_train: bool = Query(True),
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    entry = next((c for c in PUBLIC_DATASET_CATALOG if c["key"] == catalog_key), None)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Catalog key '{catalog_key}' not found.")

    local_ibm = settings.RAW_DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    try:
        if catalog_key == "ibm_telco" and local_ibm.exists() and local_ibm.stat().st_size > 10_000:
            raw_df = pd.read_csv(local_ibm)
        else:
            with urllib.request.urlopen(entry["url"], timeout=20) as resp:
                raw_df = pd.read_csv(io.BytesIO(resp.read()))
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Public dataset download unavailable ({exc.__class__.__name__}). Upload a CSV file or generate a clearly labeled synthetic dataset instead.",
        )

    ds = persist_universal_dataset(
        raw_df=raw_df,
        profile_id=pid,
        name=entry["name"],
        source_type="public_download",
        filename=f"{catalog_key}.csv",
        domain=entry["industry"],
        is_synthetic=False,
        source_description=entry["description"],
        target_column=entry.get("target_column"),
        id_column=entry.get("id_column"),
        activate=True,
    )
    training_summary = None
    if auto_train and ds["has_churn_labels"]:
        training_summary = run_training_pipeline(profile_id=pid, dataset_id=ds["id"], include_xgboost=True)
    return {"dataset": ds, "training_summary": training_summary}


@router.post("/datasets/inspect")
async def inspect_uploaded_csv(
    file: UploadFile = File(...),
    target_column: Optional[str] = Form(None),
    id_column: Optional[str] = Form(None),
    timestamp_column: Optional[str] = Form(None),
):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    if len(content) > settings.MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.MAX_UPLOAD_SIZE_MB} MB limit.")
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}")
    if len(df) == 0 or len(df.columns) < 2:
        raise HTTPException(status_code=400, detail="CSV must contain at least 1 row and 2 columns.")
    return inspect_dataframe(
        df,
        target_override=target_column or None,
        id_override=id_column or None,
        timestamp_override=timestamp_column or None,
    )


@router.post("/datasets/upload", status_code=status.HTTP_201_CREATED)
async def upload_dataset_csv(
    file: UploadFile = File(...),
    name: Optional[str] = Form(None),
    domain: Optional[str] = Form(None),
    is_synthetic: bool = Form(False),
    activate: bool = Form(True),
    auto_train: bool = Form(False),
    target_column: Optional[str] = Form(None),
    id_column: Optional[str] = Form(None),
    timestamp_column: Optional[str] = Form(None),
    excluded_columns_json: Optional[str] = Form(None),
    column_mapping_json: Optional[str] = Form(None),
    profile_id: Optional[int] = Form(None),
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    profile = sqlite_repo.get_profile(pid)
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    if len(content) > settings.MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.MAX_UPLOAD_SIZE_MB} MB limit.")
    try:
        raw_df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}")
    if len(raw_df) == 0 or len(raw_df.columns) < 2:
        raise HTTPException(status_code=400, detail="CSV must contain at least 1 row and 2 columns.")

    custom_mapping = None
    if column_mapping_json and column_mapping_json.strip():
        try:
            custom_mapping = json.loads(column_mapping_json)
        except Exception:
            raise HTTPException(status_code=400, detail="column_mapping_json must be valid JSON.")

    excluded = None
    if excluded_columns_json and excluded_columns_json.strip():
        try:
            excluded = json.loads(excluded_columns_json)
        except Exception:
            raise HTTPException(status_code=400, detail="excluded_columns_json must be valid JSON.")

    eff_domain = domain or profile["industry"]
    dataset_name = (name or file.filename.rsplit(".", 1)[0]).strip()[:180]
    ds = persist_universal_dataset(
        raw_df=raw_df,
        profile_id=pid,
        name=dataset_name,
        source_type="uploaded_csv",
        filename=file.filename,
        domain=eff_domain,
        is_synthetic=is_synthetic,
        source_description=f"User-uploaded CSV dataset ({file.filename}) for profile '{profile['name']}' ({eff_domain}).",
        target_column=target_column or None,
        id_column=id_column or None,
        timestamp_column=timestamp_column or None,
        custom_mapping=custom_mapping,
        activate=activate,
    )

    training_warning = None
    if auto_train:
        try:
            run_training_pipeline(
                profile_id=pid,
                dataset_id=ds["id"],
                target_column=ds.get("target_column"),
                id_column=ds.get("id_column"),
                timestamp_column=ds.get("timestamp_column"),
                excluded_columns=excluded,
                include_xgboost=True,
            )
        except ValueError as exc:
            training_warning = str(exc)
    elif ensure_active_model_loaded(pid):
        try:
            score_dataset_customers(pid, ds["id"])
            compute_customer_segments(pid, ds["id"], n_clusters=4)
        except Exception as exc:
            training_warning = f"Dataset stored cleanly, but existing model schema differed: {exc}"

    ds_fresh = sqlite_repo.get_dataset(ds["id"], profile_id=pid) or ds
    if training_warning:
        ds_fresh["training_warning"] = training_warning
    return ds_fresh


@router.post("/datasets/generate-synthetic", status_code=status.HTTP_201_CREATED)
def generate_synthetic_dataset(
    payload: GenerateSyntheticRequest,
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    profile = sqlite_repo.get_profile(pid)
    industry = (payload.industry or profile["industry"] or "custom").lower()
    if industry not in sqlite_repo.INDUSTRIES:
        industry = "custom"

    df = generate_industry_synthetic_dataset(industry=industry, n_rows=payload.n_rows, seed=payload.seed)
    out_path = settings.SYNTHETIC_DATA_DIR / f"p{pid}_{industry}_{payload.seed}_{payload.n_rows}.csv"
    df.to_csv(out_path, index=False)

    ind_label = sqlite_repo.INDUSTRIES[industry]
    ds_name = (payload.name or f"Synthetic {ind_label} Cohort ({payload.n_rows} rows)").strip()
    ds = persist_universal_dataset(
        raw_df=df,
        profile_id=pid,
        name=ds_name,
        source_type="synthetic",
        filename=out_path.name,
        domain=industry,
        is_synthetic=True,
        source_description=(
            f"Clearly labeled synthetic {ind_label} dataset ({payload.n_rows:,} records, seed={payload.seed}). "
            "Generated for testing and demos; NOT real-world customer data."
        ),
        activate=payload.activate,
    )
    if payload.auto_train:
        run_training_pipeline(profile_id=pid, dataset_id=ds["id"], include_xgboost=True)
    elif ensure_active_model_loaded(pid):
        try:
            score_dataset_customers(pid, ds["id"])
            compute_customer_segments(pid, ds["id"], n_clusters=4)
        except Exception:
            pass
    return sqlite_repo.get_dataset(ds["id"], profile_id=pid) or ds


@router.post("/datasets/{dataset_id}/activate")
def activate_dataset(
    dataset_id: int,
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    ds = sqlite_repo.set_active_dataset(dataset_id, profile_id=pid)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found in this profile.")
    try:
        if ensure_active_model_loaded(pid):
            score_dataset_customers(pid, ds["id"])
            compute_customer_segments(pid, ds["id"], n_clusters=4)
    except Exception as exc:
        logger.warning("Re-scoring skipped after dataset switch (schema mismatch): %s", exc)
    return ds


# ---------------- AutoML Training & Model Metrics (Profile-Scoped) ----------------
@router.post("/models/train")
def train_models_endpoint(
    payload: TrainAutoMLRequest = TrainAutoMLRequest(),
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    try:
        run = run_training_pipeline(
            profile_id=pid,
            dataset_id=payload.dataset_id,
            target_column=payload.target_column,
            id_column=payload.id_column,
            timestamp_column=payload.timestamp_column,
            excluded_columns=payload.excluded_columns,
            test_size=payload.test_size,
            random_state=payload.random_state,
            include_xgboost=payload.include_xgboost,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("AutoML training failed")
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}")

    return {
        "training_run_id": run["id"],
        "profile_id": pid,
        "status": run["status"],
        "dataset_id": run["dataset_id"],
        "selected_algorithm": run["selected_algorithm"],
        "selected_version_tag": run["selected_version_tag"],
        "selection_metric": run["selection_metric"],
        "train_rows": run["train_rows"],
        "test_rows": run["test_rows"],
        "duration_seconds": run["duration_seconds"],
        "is_synthetic_data": run["is_synthetic_data"],
        "comparison_metrics": run["comparison_metrics"],
    }


@router.get("/models")
def list_models(
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    return sqlite_repo.list_models(pid)


@router.get("/models/metrics")
def get_model_metrics(
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    pid = _get_profile_id(profile_id, x_profile_id)
    return {
        "profile_id": pid,
        "active_model": sqlite_repo.get_active_model(pid),
        "latest_run": sqlite_repo.get_latest_training_run(pid),
        "history": sqlite_repo.list_training_runs(pid, limit=15),
        "xgboost_available": XGBOOST_AVAILABLE,
        "shap_available": SHAP_AVAILABLE or XGBOOST_AVAILABLE,
    }


# ---------------- Chat, Simulator, Segments & Reports (Profile-Scoped) ----------------
@router.post("/chat")
def chat_analytics(
    payload: ChatRequest,
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    return answer_analytics_question(payload.message, profile_id=pid)


@router.post("/simulator/predict")
def simulate_what_if(
    payload: UniversalSimulatorRequest,
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    active = ensure_active_model_loaded(pid)
    if not active:
        raise HTTPException(status_code=400, detail="No active trained model available for this profile.")

    if payload.customer_id is not None:
        customer = sqlite_repo.resolve_customer(str(payload.customer_id), pid)
        if not customer:
            raise HTTPException(status_code=404, detail="Customer not found in this profile.")
        base = _customer_feature_dict(customer)
    elif payload.base_profile is not None:
        base = dict(payload.base_profile)
    else:
        raise HTTPException(status_code=400, detail="Provide either customer_id or base_profile.")

    scenario = dict(base)
    applied_changes: Dict[str, Dict[str, Any]] = {}
    for k, new_val in payload.modifications.items():
        if new_val is not None:
            old_val = base.get(k)
            if str(old_val) != str(new_val):
                applied_changes[k] = {"before": old_val, "after": new_val}
            scenario[k] = new_val

    probs = universal_model_cache.predict_proba_batch(pid, [base, scenario])
    orig_p = round(float(probs[0]), 4)
    scen_p = round(float(probs[1]), 4)
    diff = round(scen_p - orig_p, 4)

    return {
        "original_probability": orig_p,
        "scenario_probability": scen_p,
        "difference": diff,
        "difference_pct_points": round(diff * 100, 1),
        "original_risk_category": settings.classify_risk(orig_p),
        "scenario_risk_category": settings.classify_risk(scen_p),
        "model_version_tag": active["version_tag"],
        "applied_changes": applied_changes,
        "disclaimer": (
            "Hypothetical model scenario only — NOT a causal guarantee. "
            "Probabilities reflect correlations learned by this profile's trained ML model."
        ),
    }


@router.get("/segments")
def get_segments(
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    ds = sqlite_repo.get_active_dataset(pid)
    if not ds:
        return []
    return sqlite_repo.list_segments(ds["id"], pid)


@router.post("/segments/recompute")
def recompute_segments(
    n_clusters: int = Query(4, ge=2, le=8),
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    ds = sqlite_repo.get_active_dataset(pid)
    if not ds:
        raise HTTPException(status_code=404, detail="No active dataset for this profile.")
    return compute_customer_segments(pid, ds["id"], n_clusters=n_clusters)


@router.get("/reports/export")
def export_executive_report(
    format: str = Query("json", pattern="^(json|csv)$"),
    profile_id: Optional[int] = None,
    x_profile_id: Optional[str] = Header(default=None),
):
    pid = _get_profile_id(profile_id, x_profile_id)
    summary = dashboard_summary(profile_id=pid)
    segments = get_segments(profile_id=pid)
    metrics = get_model_metrics(profile_id=pid)
    profile = sqlite_repo.get_profile(pid)
    safe_name = profile["name"].lower().replace(" ", "_")[:30]

    if format == "json":
        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "profile": profile,
            "summary": summary,
            "segments": segments,
            "model_metrics": metrics,
        }
        return JSONResponse(
            content=payload,
            headers={"Content-Disposition": f'attachment; filename="churnguard_report_{safe_name}.json"'},
        )

    # Flattened CSV summary report
    rows = [
        {"section": "Profile", "metric": "Name", "value": profile["name"]},
        {"section": "Profile", "metric": "Industry", "value": profile["industry_label"]},
        {"section": "Dataset", "metric": "Active Dataset", "value": summary.get("dataset", {}).get("name") if summary.get("dataset") else "None"},
        {"section": "Dataset", "metric": "Is Synthetic", "value": summary.get("dataset", {}).get("is_synthetic") if summary.get("dataset") else None},
    ]
    for k, v in (summary.get("kpis") or {}).items():
        rows.append({"section": "KPI", "metric": k, "value": v})
    for seg in segments:
        rows.append({
            "section": "Segment",
            "metric": seg["name"],
            "value": f"{seg['customer_count']} customers | pred {(seg['avg_predicted_churn_prob'] or 0)*100:.1f}%",
        })
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="churnguard_report_{safe_name}.csv"'},
    )

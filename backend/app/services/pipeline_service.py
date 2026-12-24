import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from ..core.config import settings
from ..core.logging_config import logger
from ..database import sqlite_repo
from ..ml.automl import inspect_dataframe, parse_binary_target, train_universal_automl, universal_model_cache
from .data_engineering import IBM_TELCO_FILENAME, clean_and_standardize_dataframe, generate_synthetic_telco_dataframe
from .segmentation import compute_customer_segments


def _safe_json_dict(raw: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in raw.items():
        if pd.isna(v):
            out[k] = None
        elif isinstance(v, (np.floating, float)):
            out[k] = None if (math.isnan(v) or math.isinf(v)) else round(float(v), 4)
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
        elif isinstance(v, (np.bool_, bool)):
            out[k] = bool(v)
        else:
            out[k] = str(v)
    return out


def persist_universal_dataset(
    raw_df: pd.DataFrame,
    profile_id: int,
    name: str,
    source_type: str,
    filename: Optional[str] = None,
    domain: str = "custom",
    is_synthetic: bool = False,
    source_description: Optional[str] = None,
    target_column: Optional[str] = None,
    id_column: Optional[str] = None,
    timestamp_column: Optional[str] = None,
    custom_mapping: Optional[Dict[str, str]] = None,
    activate: bool = True,
) -> Dict[str, Any]:
    """
    Universal dataset ingestion supporting ANY industry CSV without forcing telecom columns.
    Preserves the full cleaned CSV on disk for exact universal AutoML training and also maps
    canonical telecom fields when present (for backward compatibility with the IBM demo).
    """
    work = raw_df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    report = inspect_dataframe(
        work,
        target_override=target_column,
        id_override=id_column,
        timestamp_override=timestamp_column,
    )

    id_col = report["detected_id_column"]
    t_col = report["detected_target_column"]
    ts_col = report["detected_timestamp_column"]

    initial_rows = len(work)
    if id_col and id_col in work.columns:
        work[id_col] = work[id_col].astype(str).str.strip()
        work = work.drop_duplicates(subset=[id_col], keep="first").reset_index(drop=True)
    duplicates_removed = initial_rows - len(work)

    missing_total = int(work.replace(r"^\s*$", np.nan, regex=True).isna().sum().sum()) if len(work) else 0

    # Save exact cleaned CSV to processed/ for AutoML reproducibility
    safe_ts = int(time.time() * 1000)
    processed_path = settings.PROCESSED_DATA_DIR / f"p{profile_id}_{safe_ts}.csv"
    work.to_csv(processed_path, index=False)

    # Optionally extract canonical telecom fields if domain == telecom and columns match
    std_canon = None
    if domain == "telecom" and any(c.lower() in {"contract", "internetservice", "internet_service"} for c in work.columns):
        try:
            std_canon, _, _ = clean_and_standardize_dataframe(work, custom_mapping)
        except Exception:
            std_canon = None

    parsed_target = parse_binary_target(work[t_col]) if (t_col and t_col in work.columns) else None
    parsed_dates = (
        pd.to_datetime(work[ts_col], errors="coerce", format="mixed")
        if (ts_col and ts_col in work.columns)
        else None
    )

    customer_rows: List[Tuple[Any, ...]] = []
    for i in range(len(work)):
        raw_row = work.iloc[i].to_dict()
        ext_id = str(raw_row[id_col]).strip() if (id_col and id_col in raw_row and not pd.isna(raw_row[id_col])) else f"REC-{i + 1:05d}"
        churn_val = None
        if parsed_target is not None:
            tv = parsed_target.iloc[i]
            churn_val = None if pd.isna(tv) else int(tv)
        ts_val = None
        if parsed_dates is not None:
            dv = parsed_dates.iloc[i]
            ts_val = None if pd.isna(dv) else dv.strftime("%Y-%m-%d")

        if std_canon is not None and i < len(std_canon):
            cr = std_canon.iloc[i]
            customer_rows.append(
                (
                    ext_id,
                    1 if is_synthetic else 0,
                    cr.get("gender"),
                    int(cr.get("senior_citizen") or 0),
                    cr.get("partner"),
                    cr.get("dependents"),
                    float(cr.get("tenure") or 0.0),
                    cr.get("phone_service"),
                    cr.get("multiple_lines"),
                    cr.get("internet_service"),
                    cr.get("online_security"),
                    cr.get("online_backup"),
                    cr.get("device_protection"),
                    cr.get("tech_support"),
                    cr.get("streaming_tv"),
                    cr.get("streaming_movies"),
                    cr.get("contract"),
                    cr.get("paperless_billing"),
                    cr.get("payment_method"),
                    float(cr.get("monthly_charges") or 0.0),
                    float(cr.get("total_charges") or 0.0),
                    churn_val,
                    ts_val,
                    json.dumps(_safe_json_dict(raw_row)),
                )
            )
        else:
            # Universal non-telecom schema: do NOT fabricate missing telecom columns!
            # Store all real industry attributes truthfully in extra_features JSON.
            tenure_guess = None
            monthly_guess = None
            total_guess = None
            for k, v in raw_row.items():
                kl = k.lower()
                try:
                    if tenure_guess is None and kl in {"tenure", "tenure_months", "tenure_years", "months_active", "order_count"} and not pd.isna(v):
                        tenure_guess = float(v)
                    if monthly_guess is None and kl in {"mrr", "monthly_charges", "monthly_fee", "monthly_value", "avg_order_value", "balance"} and not pd.isna(v):
                        monthly_guess = float(v)
                    if total_guess is None and kl in {"total_charges", "total_spend", "ltv", "estimated_salary"} and not pd.isna(v):
                        total_guess = float(v)
                except Exception:
                    pass
            customer_rows.append(
                (
                    ext_id,
                    1 if is_synthetic else 0,
                    None, None, None, None,
                    tenure_guess,
                    None, None, None, None, None, None, None, None, None, None, None, None,
                    monthly_guess,
                    total_guess,
                    churn_val,
                    ts_val,
                    json.dumps(_safe_json_dict(raw_row)),
                )
            )

    ds = sqlite_repo.insert_dataset_and_customers(
        dataset_info={
            "profile_id": profile_id,
            "name": name,
            "filename": filename,
            "file_path": str(processed_path),
            "domain": domain,
            "source_type": source_type,
            "source_description": source_description,
            "is_synthetic": is_synthetic,
            "is_active": activate,
            "row_count": len(work),
            "column_count": report["column_count"],
            "duplicates_removed": duplicates_removed,
            "missing_values_handled": missing_total,
            "has_churn_labels": report["has_churn_labels"],
            "actual_churn_rate": report["actual_churn_rate"],
            "target_column": t_col,
            "id_column": id_col,
            "timestamp_column": ts_col,
            "has_timestamps": report["has_timestamps"],
            "column_mapping": custom_mapping or {"target_column": t_col, "id_column": id_col, "timestamp_column": ts_col},
            "validation_summary": {
                "initial_rows": initial_rows,
                "final_rows": len(work),
                "duplicates_removed": duplicates_removed,
                "missing_values_detected": missing_total,
                "has_churn_labels": report["has_churn_labels"],
                "labeled_rows": report["labeled_rows"],
                "ready_for_training": report["ready_for_training"],
                "warnings": report["warnings"],
                "actual_churn_rate": report["actual_churn_rate"],
            },
            "schema_profile": {
                "numeric_features": report["numeric_features"],
                "categorical_features": report["categorical_features"],
                "excluded_columns": report["excluded_columns"],
                "columns": report["columns"],
            },
        },
        customer_rows=customer_rows,
    )
    sqlite_repo.update_profile_schema_hint(profile_id, target_column=t_col, id_column=id_col, timestamp_column=ts_col)
    logger.info("Persisted universal dataset '%s' (profile=%d, id=%d, rows=%d, synthetic=%s)", name, profile_id, ds["id"], len(customer_rows), is_synthetic)
    return ds


def load_dataset_dataframe(dataset: Dict[str, Any]) -> pd.DataFrame:
    fp = dataset.get("file_path")
    if fp and Path(fp).exists():
        return pd.read_csv(fp)
    # Fallback for pre-upgrade IBM Telco dataset without stored file_path
    customers = sqlite_repo.get_all_customers_for_dataset(dataset["id"], profile_id=dataset["profile_id"])
    rows = []
    for c in customers:
        extras = c.get("extra_features") or {}
        if extras:
            rows.append(extras)
        else:
            row = {
                k: c.get(k)
                for k in [
                    "gender", "senior_citizen", "partner", "dependents", "tenure",
                    "phone_service", "multiple_lines", "internet_service", "online_security",
                    "online_backup", "device_protection", "tech_support", "streaming_tv",
                    "streaming_movies", "contract", "paperless_billing", "payment_method",
                    "monthly_charges", "total_charges",
                ]
            }
            row["Churn"] = "Yes" if c.get("actual_churn") == 1 else ("No" if c.get("actual_churn") == 0 else np.nan)
            row["customerID"] = c["external_customer_id"]
            rows.append(row)
    return pd.DataFrame(rows)


def ensure_active_model_loaded(profile_id: int) -> Optional[Dict[str, Any]]:
    active = sqlite_repo.get_active_model(profile_id)
    if not active:
        return None
    try:
        universal_model_cache.load(profile_id, active["version_tag"], active["artifact_path"])
        return active
    except Exception as exc:
        logger.error("Failed to load model %s for profile %d: %s", active["version_tag"], profile_id, exc)
        return None


def score_dataset_customers(profile_id: int, dataset_id: int) -> int:
    active_model = ensure_active_model_loaded(profile_id)
    if not active_model:
        return 0
    customers = sqlite_repo.get_all_customers_for_dataset(dataset_id, profile_id=profile_id)
    if not customers:
        return 0
    rows = []
    for c in customers:
        extras = c.get("extra_features") or {}
        merged = {**c, **extras}
        rows.append(merged)
    probs = universal_model_cache.predict_proba_batch(profile_id, rows)
    updates = [
        (round(float(prob), 4), settings.classify_risk(round(float(prob), 4)), int(c["id"]))
        for c, prob in zip(customers, probs)
    ]
    sqlite_repo.bulk_update_predictions(updates)
    logger.info("Scored %d customers [profile=%d, dataset=%d] with %s", len(updates), profile_id, dataset_id, active_model["version_tag"])
    return len(updates)


def run_training_pipeline(
    profile_id: int,
    dataset_id: Optional[int] = None,
    target_column: Optional[str] = None,
    id_column: Optional[str] = None,
    timestamp_column: Optional[str] = None,
    excluded_columns: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    include_xgboost: bool = True,
) -> Dict[str, Any]:
    dataset = (
        sqlite_repo.get_dataset(dataset_id, profile_id=profile_id)
        if dataset_id
        else sqlite_repo.get_active_dataset(profile_id)
    )
    if not dataset:
        raise ValueError("No dataset found for this profile. Upload a historical CSV dataset first.")

    df = load_dataset_dataframe(dataset)
    t_col = target_column or dataset.get("target_column")
    i_col = id_column or dataset.get("id_column")
    ts_col = timestamp_column or dataset.get("timestamp_column")

    run_id = sqlite_repo.create_training_run(profile_id, dataset["id"], test_size, random_state, dataset["is_synthetic"])
    try:
        output = train_universal_automl(
            df=df,
            profile_id=profile_id,
            target_column=t_col,
            id_column=i_col,
            timestamp_column=ts_col,
            excluded_columns=excluded_columns,
            test_size=test_size,
            random_state=random_state,
            include_xgboost=include_xgboost,
        )
        run = sqlite_repo.complete_training_run(run_id, profile_id, dataset["id"], output)
        universal_model_cache.clear_profile(profile_id)
        score_dataset_customers(profile_id, dataset["id"])
        compute_customer_segments(profile_id, dataset["id"], n_clusters=4)
        return run
    except Exception as exc:
        sqlite_repo.fail_training_run(run_id, str(exc))
        raise


def bootstrap_initial_data() -> Dict[str, Any]:
    t0 = time.perf_counter()
    sqlite_repo.init_schema()
    default_pid = sqlite_repo.resolve_profile_id(None)
    existing_ds = sqlite_repo.get_active_dataset(default_pid)

    if not existing_ds:
        ibm_path: Path = settings.RAW_DATA_DIR / IBM_TELCO_FILENAME
        if ibm_path.exists() and ibm_path.stat().st_size > 10_000:
            raw_df = pd.read_csv(ibm_path)
            ds = persist_universal_dataset(
                raw_df=raw_df,
                profile_id=default_pid,
                name="IBM Telco Customer Churn",
                source_type="ibm_telco_public",
                filename=IBM_TELCO_FILENAME,
                domain="telecom",
                is_synthetic=False,
                source_description="Public IBM Telco Customer Churn benchmark dataset (7,043 records).",
                target_column="Churn",
                id_column="customerID",
                activate=True,
            )
        else:
            syn_df = generate_synthetic_telco_dataframe(n_rows=2000, seed=42)
            syn_path = settings.SYNTHETIC_DATA_DIR / "synthetic_telco_fallback.csv"
            syn_df.to_csv(syn_path, index=False)
            ds = persist_universal_dataset(
                raw_df=syn_df,
                profile_id=default_pid,
                name="Synthetic Telco Fallback Dataset",
                source_type="synthetic",
                filename=syn_path.name,
                domain="telecom",
                is_synthetic=True,
                source_description="Clearly labeled synthetic fallback dataset (IBM CSV unavailable locally).",
                target_column="Churn",
                id_column="customerID",
                activate=True,
            )
    else:
        ds = existing_ds

    active_model = sqlite_repo.get_active_model(default_pid)
    if not active_model:
        run_training_pipeline(profile_id=default_pid, dataset_id=ds["id"], include_xgboost=True)
    else:
        ensure_active_model_loaded(default_pid)

    return {
        "profile_id": default_pid,
        "dataset": ds["name"],
        "is_synthetic": ds["is_synthetic"],
        "rows": ds["row_count"],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

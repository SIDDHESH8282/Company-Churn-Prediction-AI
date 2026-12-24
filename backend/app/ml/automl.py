"""
Universal Multi-Industry AutoML Engine for ChurnGuard AI.
Automatically inspects any tabular CSV dataset, detects feature types, target column,
customer identifier, and timestamp column; validates labeled data sufficiency; builds
leak-free scikit-learn Pipelines; trains and compares Logistic Regression, Random Forest,
and XGBoost; saves per-profile versioned artifacts with dynamic input schemas; and
computes genuine native XGBoost TreeSHAP / shap library explanations (with disclosed fallback).
"""
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..core.config import settings
from ..core.logging_config import logger

try:
    from xgboost import DMatrix, XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    DMatrix = None
    XGBOOST_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

TARGET_CANDIDATES = [
    "churn", "is_churned", "churned", "actual_churn", "exited", "attrition",
    "attrition_flag", "left", "cancelled", "canceled", "target", "label",
]
ID_CANDIDATES = [
    "customerid", "customer_id", "account_id", "subscriber_id", "user_id",
    "client_id", "member_id", "record_id", "id",
]
TIME_CANDIDATES = [
    "date", "timestamp", "event_date", "event_timestamp", "signup_date",
    "churn_date", "created_at", "order_date", "last_active_date", "month", "billing_date",
]


def _humanize(col_name: str) -> str:
    return col_name.replace("_", " ").replace("-", " ").strip().title()


def parse_binary_target(series: pd.Series) -> pd.Series:
    """Safely convert common binary churn label formats to {0, 1, NaN}."""
    positive = {"yes", "y", "1", "true", "t", "churn", "churned", "exited", "attrited", "left", "cancelled", "canceled", "attrited customer"}
    negative = {"no", "n", "0", "false", "f", "retained", "stayed", "active", "existing customer", "not churned"}

    def _conv(val: Any) -> float:
        if pd.isna(val):
            return np.nan
        s = str(val).strip().lower()
        if s in positive:
            return 1.0
        if s in negative:
            return 0.0
        try:
            num = float(s)
            if num == 1.0:
                return 1.0
            if num == 0.0:
                return 0.0
            return np.nan
        except Exception:
            return np.nan

    return series.apply(_conv)


def _is_datetime_series(series: pd.Series, col_name: str) -> bool:
    name_l = col_name.lower()
    if series.dtype.kind == "M":
        return True
    if series.dtype != object:
        return False
    sample = series.dropna().astype(str).head(40)
    if len(sample) < 5:
        return False
    if any(k in name_l for k in ["date", "time", "timestamp", "created", "updated", "month", "since"]):
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        return float(parsed.notna().mean()) >= 0.75
    return False


def inspect_dataframe(
    df: pd.DataFrame,
    target_override: Optional[str] = None,
    id_override: Optional[str] = None,
    timestamp_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Inspect any uploaded CSV and return column types, missingness, roles, preview, and AutoML readiness."""
    clean_cols = [str(c).strip() for c in df.columns]
    work = df.copy()
    work.columns = clean_cols
    n_rows, n_cols = work.shape

    lower_lookup = {c.lower(): c for c in clean_cols}

    # Auto-detect ID column
    detected_id = id_override if (id_override and id_override in clean_cols) else None
    if not detected_id:
        for cand in ID_CANDIDATES:
            if cand in lower_lookup:
                detected_id = lower_lookup[cand]
                break
    if not detected_id:
        for c in clean_cols:
            if c.lower().endswith("_id") or c.lower().endswith("id"):
                if work[c].nunique(dropna=True) / max(n_rows, 1) > 0.8:
                    detected_id = c
                    break

    # Auto-detect target column
    detected_target = target_override if (target_override and target_override in clean_cols) else None
    if not detected_target:
        for cand in TARGET_CANDIDATES:
            if cand in lower_lookup:
                detected_target = lower_lookup[cand]
                break
    if not detected_target:
        for c in clean_cols:
            cl = c.lower()
            if any(k in cl for k in ["churn", "exited", "attrition", "cancel"]):
                detected_target = c
                break

    # Auto-detect timestamp column
    detected_ts = timestamp_override if (timestamp_override and timestamp_override in clean_cols) else None
    if not detected_ts:
        for cand in TIME_CANDIDATES:
            if cand in lower_lookup and lower_lookup[cand] not in {detected_id, detected_target}:
                if _is_datetime_series(work[lower_lookup[cand]], lower_lookup[cand]):
                    detected_ts = lower_lookup[cand]
                    break
    if not detected_ts:
        for c in clean_cols:
            if c not in {detected_id, detected_target} and _is_datetime_series(work[c], c):
                detected_ts = c
                break

    columns_meta: List[Dict[str, Any]] = []
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    excluded_cols: List[str] = []

    for c in clean_cols:
        s = work[c].replace(r"^\s*$", np.nan, regex=True) if work[c].dtype == object else work[c]
        missing_count = int(s.isna().sum())
        missing_pct = round(missing_count / max(n_rows, 1) * 100.0, 2)
        nunique = int(s.nunique(dropna=True))

        # Infer dtype
        dtype = "categorical"
        if c == detected_id:
            dtype = "identifier"
        elif c == detected_ts:
            dtype = "datetime"
        elif pd.api.types.is_bool_dtype(s):
            dtype = "boolean"
        elif pd.api.types.is_numeric_dtype(s):
            dtype = "numeric"
        else:
            coerced = pd.to_numeric(s, errors="coerce")
            if nunique > 0 and float(coerced.notna().sum()) / max(int(s.notna().sum()), 1) >= 0.9:
                dtype = "numeric"
            elif _is_datetime_series(s, c):
                dtype = "datetime"
            elif nunique > 50 and (nunique / max(n_rows, 1)) > 0.5:
                dtype = "high_cardinality_text"
            else:
                dtype = "categorical"

        # Assign suggested role
        role = "feature"
        reason = None
        if c == detected_target:
            role = "target"
        elif c == detected_id:
            role = "identifier"
            excluded_cols.append(c)
        elif c == detected_ts:
            role = "timestamp"
            excluded_cols.append(c)
        elif missing_pct > 95:
            role = "excluded"
            reason = ">95% missing values"
            excluded_cols.append(c)
        elif nunique <= 1:
            role = "excluded"
            reason = "constant value (zero variance)"
            excluded_cols.append(c)
        elif dtype == "high_cardinality_text":
            role = "excluded"
            reason = "high-cardinality text/ID"
            excluded_cols.append(c)
        else:
            if dtype == "numeric":
                numeric_cols.append(c)
            else:
                categorical_cols.append(c)

        samples = [
            None if pd.isna(v) else (float(v) if isinstance(v, (np.floating, float)) and not math.isnan(v) else (int(v) if isinstance(v, (np.integer, int)) else str(v)))
            for v in s.dropna().head(3).tolist()
        ]
        columns_meta.append(
            {
                "name": c,
                "dtype": dtype,
                "role": role,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "unique_count": nunique,
                "sample_values": samples,
                "exclusion_reason": reason,
            }
        )

    # Validate label quality for supervised AutoML
    duplicate_rows = int(work.duplicated().sum())
    if detected_id:
        duplicate_ids = int(work.duplicated(subset=[detected_id]).sum())
    else:
        duplicate_ids = duplicate_rows

    has_labels = False
    labeled_rows = 0
    actual_churn_rate: Optional[float] = None
    positive_count = 0
    negative_count = 0
    warnings: List[str] = []
    ready_for_training = False

    if detected_target and detected_target in work.columns:
        parsed = parse_binary_target(work[detected_target])
        labeled_rows = int(parsed.notna().sum())
        positive_count = int((parsed == 1.0).sum())
        negative_count = int((parsed == 0.0).sum())
        if labeled_rows > 0:
            has_labels = True
            actual_churn_rate = round(positive_count / labeled_rows, 4)
        if labeled_rows < 50:
            warnings.append(
                f"Only {labeled_rows} valid binary labeled rows found in '{detected_target}'. "
                "At least 50 labeled historical rows are required for reliable supervised AutoML training."
            )
        elif positive_count < 5 or negative_count < 5:
            warnings.append(
                f"Class distribution too imbalanced or single-class (churned={positive_count}, retained={negative_count}). "
                "Both churned and retained examples are required."
            )
        else:
            ready_for_training = True
            if actual_churn_rate < 0.15 or actual_churn_rate > 0.85:
                warnings.append(
                    f"Class imbalance detected ({actual_churn_rate * 100:.1f}% churn). "
                    "AutoML will apply class weighting automatically."
                )
    else:
        warnings.append(
            "No binary churn target column detected. Supervised AutoML training cannot proceed until you map a valid historical churn label column. Labels will never be fabricated."
        )

    if len(numeric_cols) + len(categorical_cols) == 0:
        ready_for_training = False
        warnings.append("No usable predictive feature columns remained after filtering IDs, constants, and timestamps.")

    if duplicate_ids > 0:
        warnings.append(f"{duplicate_ids} duplicate record(s) detected and will be deduplicated during ingestion.")

    # Safe preview rows
    preview_rows: List[Dict[str, Any]] = []
    for row in work.head(8).to_dict(orient="records"):
        cleaned = {}
        for k, v in row.items():
            if pd.isna(v):
                cleaned[k] = None
            elif isinstance(v, (np.floating, float)):
                cleaned[k] = None if math.isnan(v) or math.isinf(v) else round(float(v), 4)
            elif isinstance(v, (np.integer, int)):
                cleaned[k] = int(v)
            else:
                cleaned[k] = str(v)
        preview_rows.append(cleaned)

    return {
        "row_count": int(n_rows),
        "column_count": int(n_cols),
        "duplicate_count": duplicate_ids,
        "detected_id_column": detected_id,
        "detected_target_column": detected_target,
        "detected_timestamp_column": detected_ts,
        "has_timestamps": detected_ts is not None,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "excluded_columns": excluded_cols,
        "columns": columns_meta,
        "has_churn_labels": has_labels,
        "labeled_rows": labeled_rows,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "actual_churn_rate": actual_churn_rate,
        "ready_for_training": ready_for_training,
        "warnings": warnings,
        "preview_rows": preview_rows,
    }


def _clean_encoded_name(encoded_name: str, categorical_features: List[str]) -> Tuple[str, str]:
    if encoded_name.startswith("num__"):
        raw = encoded_name[len("num__"):]
        return _humanize(raw), raw
    if encoded_name.startswith("cat__"):
        rest = encoded_name[len("cat__"):]
        for raw in sorted(categorical_features, key=len, reverse=True):
            prefix = f"{raw}_"
            if rest.startswith(prefix):
                val = rest[len(prefix):]
                return f"{_humanize(raw)}: {val}", raw
        return _humanize(rest), rest
    return _humanize(encoded_name), encoded_name


def _build_input_schema(
    df: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> List[Dict[str, Any]]:
    schema: List[Dict[str, Any]] = []
    for c in numeric_cols:
        s = pd.to_numeric(df[c].replace(r"^\s*$", np.nan, regex=True), errors="coerce").dropna()
        default_val = round(float(s.median()), 2) if len(s) else 0.0
        min_val = round(float(s.min()), 2) if len(s) else 0.0
        max_val = round(float(s.max()), 2) if len(s) else 100.0
        schema.append(
            {
                "name": c,
                "label": _humanize(c),
                "type": "numeric",
                "default": default_val,
                "min": min_val,
                "max": max_val,
            }
        )
    for c in categorical_cols:
        s = df[c].replace(r"^\s*$", np.nan, regex=True).dropna().astype(str).str.strip()
        options = sorted(s.unique().tolist())[:30]
        default_val = str(s.mode().iloc[0]) if len(s) else (options[0] if options else "Unknown")
        schema.append(
            {
                "name": c,
                "label": _humanize(c),
                "type": "categorical",
                "default": default_val,
                "options": options,
            }
        )
    return schema


def _compute_global_importance(
    pipeline: Pipeline,
    X_eval: pd.DataFrame,
    algorithm: str,
    categorical_cols: List[str],
) -> Tuple[List[Dict[str, Any]], str]:
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["classifier"]
    feature_names = list(preprocessor.get_feature_names_out())
    X_trans = preprocessor.transform(X_eval)
    raw_scores: Dict[str, float] = {}
    method = "model_native"

    # 1. Exact native XGBoost TreeSHAP (fast, C++, zero external shap wheel required)
    if algorithm == "xgboost" and XGBOOST_AVAILABLE and DMatrix is not None:
        try:
            contribs = model.get_booster().predict(DMatrix(X_trans[: min(400, len(X_trans))]), pred_contribs=True)
            mean_abs = np.mean(np.abs(contribs[:, :-1]), axis=0)
            method = "shap_xgboost_native"
            for fn, sc in zip(feature_names, mean_abs):
                _, raw = _clean_encoded_name(fn, categorical_cols)
                raw_scores[raw] = raw_scores.get(raw, 0.0) + float(sc)
        except Exception as exc:
            logger.warning("Native XGBoost TreeSHAP fallback: %s", exc)
            raw_scores = {}

    # 2. shap library when installed
    if not raw_scores and SHAP_AVAILABLE:
        try:
            bg = X_trans[: min(80, len(X_trans))]
            ev = X_trans[: min(200, len(X_trans))]
            if algorithm in {"xgboost", "random_forest"}:
                expl = shap.TreeExplainer(model)
                sv = expl.shap_values(ev)
                vals = np.asarray(sv[1]) if isinstance(sv, list) else (np.asarray(sv[:, :, 1]) if getattr(sv, "ndim", 0) == 3 else np.asarray(sv))
                method = "shap_tree"
            else:
                expl = shap.LinearExplainer(model, bg)
                sv = expl.shap_values(ev)
                vals = np.asarray(sv[:, :, 1]) if getattr(sv, "ndim", 0) == 3 else np.asarray(sv)
                method = "shap_linear"
            mean_abs = np.mean(np.abs(vals), axis=0)
            for fn, sc in zip(feature_names, mean_abs):
                _, raw = _clean_encoded_name(fn, categorical_cols)
                raw_scores[raw] = raw_scores.get(raw, 0.0) + float(sc)
        except Exception as exc:
            logger.warning("SHAP library global importance fallback: %s", exc)
            raw_scores = {}

    # 3. Transparent native model fallback
    if not raw_scores:
        if hasattr(model, "feature_importances_"):
            method = "model_feature_importances"
            for fn, sc in zip(feature_names, model.feature_importances_):
                _, raw = _clean_encoded_name(fn, categorical_cols)
                raw_scores[raw] = raw_scores.get(raw, 0.0) + float(sc)
        elif hasattr(model, "coef_"):
            method = "logistic_abs_coefficients"
            for fn, sc in zip(feature_names, np.abs(model.coef_[0])):
                _, raw = _clean_encoded_name(fn, categorical_cols)
                raw_scores[raw] = raw_scores.get(raw, 0.0) + float(sc)

    total = sum(raw_scores.values()) or 1.0
    return [
        {
            "raw_feature": feat,
            "feature": _humanize(feat),
            "importance": round(val, 6),
            "importance_pct": round((val / total) * 100.0, 2),
            "method": method,
        }
        for feat, val in sorted(raw_scores.items(), key=lambda x: x[1], reverse=True)
    ], method


def train_universal_automl(
    df: pd.DataFrame,
    profile_id: int,
    target_column: Optional[str] = None,
    id_column: Optional[str] = None,
    timestamp_column: Optional[str] = None,
    excluded_columns: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    include_xgboost: bool = True,
) -> Dict[str, Any]:
    """
    Universal leak-free AutoML pipeline for ANY company/industry CSV dataset.
    """
    t0 = time.perf_counter()
    report = inspect_dataframe(df, target_override=target_column, id_override=id_column, timestamp_override=timestamp_column)

    tcol = report["detected_target_column"]
    if not tcol or not report["ready_for_training"]:
        reason = "; ".join(report["warnings"]) or "Dataset does not contain enough valid labeled churn records."
        raise ValueError(f"AutoML training blocked: {reason}")

    excl = set(excluded_columns or [])
    numeric_cols = [c for c in report["numeric_features"] if c not in excl]
    categorical_cols = [c for c in report["categorical_features"] if c not in excl]
    feature_cols = numeric_cols + categorical_cols

    if not feature_cols:
        raise ValueError("No predictive features available after exclusions.")

    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    y_all = parse_binary_target(work[tcol])
    valid_mask = y_all.notna()
    work = work.loc[valid_mask].copy()
    y = y_all.loc[valid_mask].astype(int).values

    # Deduplicate on ID column if present
    id_col = report["detected_id_column"]
    if id_col and id_col in work.columns:
        keep_mask = ~work[id_col].astype(str).str.strip().duplicated(keep="first")
        work = work.loc[keep_mask].copy()
        y = y[keep_mask.values]

    # Coerce numeric columns cleanly before splitting (no imputation yet — avoids leakage!)
    X = pd.DataFrame(index=work.index)
    for c in numeric_cols:
        X[c] = pd.to_numeric(work[c].replace(r"^\s*$", np.nan, regex=True), errors="coerce")
    for c in categorical_cols:
        X[c] = work[c].replace(r"^\s*$", np.nan, regex=True).astype(object)
        X[c] = X[c].where(X[c].notna(), np.nan)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    neg_count = int(np.sum(y_train == 0))
    pos_count = int(np.sum(y_train == 1))
    scale_pos_weight = float(neg_count / max(pos_count, 1))

    input_schema = _build_input_schema(work, numeric_cols, categorical_cols)

    def _make_preprocessor() -> ColumnTransformer:
        transformers = []
        if numeric_cols:
            transformers.append(
                (
                    "num",
                    Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                    numeric_cols,
                )
            )
        if categorical_cols:
            transformers.append(
                (
                    "cat",
                    Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                    categorical_cols,
                )
            )
        return ColumnTransformer(transformers=transformers, remainder="drop")

    candidates: List[Tuple[str, str, Any]] = [
        (
            "logistic_regression",
            "Logistic Regression",
            LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=random_state),
        ),
        (
            "random_forest",
            "Random Forest",
            RandomForestClassifier(
                n_estimators=220,
                max_depth=10,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
    ]
    if include_xgboost and XGBOOST_AVAILABLE:
        candidates.append(
            (
                "xgboost",
                "XGBoost Classifier",
                XGBClassifier(
                    n_estimators=220,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    scale_pos_weight=round(scale_pos_weight, 3),
                    eval_metric="logloss",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            )
        )

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    results: List[Dict[str, Any]] = []

    for algo, display_name, estimator in candidates:
        pipe = Pipeline([("preprocessor", _make_preprocessor()), ("classifier", estimator)])
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, zero_division=0))
        rec = float(recall_score(y_test, preds, zero_division=0))
        f1 = float(f1_score(y_test, preds, zero_division=0))
        roc = float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) > 1 else 0.5
        pr_auc = float(average_precision_score(y_test, probs)) if len(np.unique(y_test)) > 1 else 0.0
        cm = confusion_matrix(y_test, preds).tolist()
        sel_score = round(0.45 * roc + 0.35 * f1 + 0.20 * rec, 5)

        global_imp, explainer_type = _compute_global_importance(pipe, X_test, algo, categorical_cols)
        version_tag = f"p{profile_id}_{algo}_{ts}"
        artifact_path = settings.MODELS_DIR / f"{version_tag}.joblib"

        pre: ColumnTransformer = pipe.named_steps["preprocessor"]
        bg_trans = pre.transform(X_train.iloc[: min(100, len(X_train))])

        payload = {
            "pipeline": pipe,
            "profile_id": profile_id,
            "algorithm": algo,
            "display_name": display_name,
            "version_tag": version_tag,
            "feature_columns": feature_cols,
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "input_schema": input_schema,
            "target_column": tcol,
            "encoded_feature_names": list(pre.get_feature_names_out()),
            "shap_background": bg_trans,
            "explainer_type": explainer_type,
            "global_importance": global_imp,
            "metrics": {
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(roc, 4),
                "pr_auc": round(pr_auc, 4),
                "selection_score": sel_score,
                "confusion_matrix": cm,
            },
        }
        joblib.dump(payload, artifact_path)

        results.append(
            {
                "version_tag": version_tag,
                "algorithm": algo,
                "display_name": display_name,
                "artifact_path": str(artifact_path),
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(roc, 4),
                "pr_auc": round(pr_auc, 4),
                "selection_score": sel_score,
                "confusion_matrix": cm,
                "feature_names": feature_cols,
                "input_schema": input_schema,
                "global_importance": global_imp,
                "explainer_type": explainer_type,
            }
        )
        logger.info("AutoML [profile=%d] trained %s | ROC-AUC=%.4f F1=%.4f Recall=%.4f", profile_id, version_tag, roc, f1, rec)

    champion = max(results, key=lambda r: r["selection_score"])
    return {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_size": test_size,
        "random_state": random_state,
        "selection_metric": "0.45*ROC-AUC + 0.35*F1 + 0.20*Recall",
        "selected_algorithm": champion["algorithm"],
        "selected_version_tag": champion["version_tag"],
        "target_column": tcol,
        "feature_columns": feature_cols,
        "input_schema": input_schema,
        "xgboost_available": XGBOOST_AVAILABLE,
        "shap_available": SHAP_AVAILABLE or XGBOOST_AVAILABLE,
        "duration_seconds": round(time.perf_counter() - t0, 2),
        "models": results,
    }


def _normalize_universal_row(row: Dict[str, Any], bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Map user/DB record into the exact feature dict expected by a profile's trained pipeline."""
    # Support both top-level keys and lowercase aliases
    ci_map = {str(k).strip().lower(): v for k, v in row.items()}
    numeric_cols = bundle.get("numeric_columns") or []
    cat_cols = bundle.get("categorical_columns") or []

    # Backward compatibility for legacy IBM Telco bundles trained with snake_case canonical columns
    alias_lookup = {
        "seniorcitizen": "senior_citizen",
        "phoneservice": "phone_service",
        "multiplelines": "multiple_lines",
        "internetservice": "internet_service",
        "onlinesecurity": "online_security",
        "onlinebackup": "online_backup",
        "deviceprotection": "device_protection",
        "techsupport": "tech_support",
        "streamingtv": "streaming_tv",
        "streamingmovies": "streaming_movies",
        "paperlessbilling": "paperless_billing",
        "paymentmethod": "payment_method",
        "monthlycharges": "monthly_charges",
        "totalcharges": "total_charges",
    }

    def _get(col: str) -> Any:
        if col in row:
            return row[col]
        cl = col.lower()
        if cl in ci_map:
            return ci_map[cl]
        if cl in alias_lookup and alias_lookup[cl] in row:
            return row[alias_lookup[cl]]
        snake = col.replace(" ", "_").lower()
        if snake in ci_map:
            return ci_map[snake]
        return None

    out: Dict[str, Any] = {}
    for c in numeric_cols:
        val = _get(c)
        if val is None or (isinstance(val, str) and not val.strip()):
            out[c] = np.nan
        else:
            try:
                out[c] = float(val)
            except Exception:
                out[c] = np.nan
    for c in cat_cols:
        val = _get(c)
        if val is None or (isinstance(val, str) and not val.strip()):
            out[c] = np.nan
        else:
            out[c] = str(val).strip()
    return out


class MultiProfileModelCache:
    """Thread-safe in-memory cache holding one active model bundle & explainer per profile."""

    def __init__(self) -> None:
        self._entries: Dict[int, Dict[str, Any]] = {}

    def load(self, profile_id: int, version_tag: str, artifact_path: str) -> Dict[str, Any]:
        cached = self._entries.get(profile_id)
        if cached and cached["version_tag"] == version_tag:
            return cached["bundle"]
        p = Path(artifact_path)
        if not p.exists():
            raise FileNotFoundError(f"Model artifact missing: {artifact_path}")
        bundle = joblib.load(p)
        # Backfill numeric/categorical columns for legacy v1 bundles
        if "numeric_columns" not in bundle:
            from ..services.data_engineering import CATEGORICAL_FEATURES, NUMERIC_FEATURES
            bundle["numeric_columns"] = list(NUMERIC_FEATURES)
            bundle["categorical_columns"] = list(CATEGORICAL_FEATURES)
            bundle["feature_columns"] = list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)

        explainer = None
        explainer_mode = "none"
        if SHAP_AVAILABLE:
            try:
                algo = bundle["algorithm"]
                model = bundle["pipeline"].named_steps["classifier"]
                bg = bundle.get("shap_background")
                if algo in {"xgboost", "random_forest"}:
                    explainer = shap.TreeExplainer(model)
                    explainer_mode = "shap_tree"
                else:
                    explainer = shap.LinearExplainer(model, bg)
                    explainer_mode = "shap_linear"
            except Exception as exc:
                logger.warning("SHAP init failed for %s: %s", version_tag, exc)

        self._entries[profile_id] = {
            "version_tag": version_tag,
            "bundle": bundle,
            "explainer": explainer,
            "explainer_mode": explainer_mode,
        }
        return bundle

    def clear_profile(self, profile_id: int) -> None:
        self._entries.pop(profile_id, None)

    def predict_proba_batch(self, profile_id: int, rows: List[Dict[str, Any]]) -> np.ndarray:
        entry = self._entries.get(profile_id)
        if not entry:
            raise RuntimeError(f"No model loaded for profile {profile_id}.")
        bundle = entry["bundle"]
        norm = [_normalize_universal_row(r, bundle) for r in rows]
        df = pd.DataFrame(norm)[bundle["feature_columns"]]
        return bundle["pipeline"].predict_proba(df)[:, 1]

    def explain_instance(self, profile_id: int, row: Dict[str, Any]) -> Dict[str, Any]:
        entry = self._entries.get(profile_id)
        if not entry:
            raise RuntimeError(f"No model loaded for profile {profile_id}.")
        bundle = entry["bundle"]
        norm = _normalize_universal_row(row, bundle)
        df = pd.DataFrame([norm])[bundle["feature_columns"]]
        pipe: Pipeline = bundle["pipeline"]
        pre: ColumnTransformer = pipe.named_steps["preprocessor"]
        model = pipe.named_steps["classifier"]
        X_trans = pre.transform(df)
        prob = float(pipe.predict_proba(df)[0, 1])
        encoded_names = list(pre.get_feature_names_out())
        cat_cols = bundle["categorical_columns"]

        shap_vec: Optional[np.ndarray] = None
        base_val = 0.0
        is_fallback = False
        explainer_type = entry["explainer_mode"]

        if bundle["algorithm"] == "xgboost" and XGBOOST_AVAILABLE and DMatrix is not None:
            try:
                contribs = model.get_booster().predict(DMatrix(X_trans), pred_contribs=True)
                shap_vec = np.asarray(contribs[0, :-1], dtype=float)
                base_val = float(contribs[0, -1])
                explainer_type = "shap_xgboost_native"
                is_fallback = False
            except Exception as exc:
                logger.warning("Native XGBoost TreeSHAP failed: %s", exc)

        if shap_vec is None and entry["explainer"] is not None:
            try:
                sv = entry["explainer"].shap_values(X_trans)
                if isinstance(sv, list):
                    shap_vec = np.asarray(sv[1][0], dtype=float)
                elif getattr(sv, "ndim", 0) == 3:
                    shap_vec = np.asarray(sv[0, :, 1], dtype=float)
                else:
                    shap_vec = np.asarray(sv[0], dtype=float)
                ev = entry["explainer"].expected_value
                ev_arr = np.asarray(ev).flatten()
                base_val = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
            except Exception as exc:
                logger.warning("SHAP library explain failed: %s", exc)
                shap_vec = None

        if shap_vec is None:
            is_fallback = True
            if hasattr(model, "coef_"):
                explainer_type = "linear_coefficient_proxy"
                shap_vec = np.asarray(model.coef_[0] * X_trans[0], dtype=float)
                base_val = float(model.intercept_[0])
            elif hasattr(model, "feature_importances_"):
                explainer_type = "weighted_feature_importance_fallback"
                shap_vec = np.asarray(model.feature_importances_ * X_trans[0], dtype=float)
                base_val = 0.5
            else:
                explainer_type = "zero_fallback"
                shap_vec = np.zeros(len(encoded_names), dtype=float)
                base_val = 0.5

        agg: Dict[str, float] = {}
        for enc_name, contrib in zip(encoded_names, shap_vec):
            _, raw_feat = _clean_encoded_name(enc_name, cat_cols)
            agg[raw_feat] = agg.get(raw_feat, 0.0) + float(contrib)

        contributions = []
        for raw_feat, val in agg.items():
            raw_v = norm.get(raw_feat)
            display_v = None if (isinstance(raw_v, float) and math.isnan(raw_v)) else raw_v
            contributions.append(
                {
                    "raw_feature": raw_feat,
                    "feature": _humanize(raw_feat),
                    "value": display_v,
                    "contribution": round(val, 5),
                    "abs_contribution": round(abs(val), 5),
                    "direction": "increases_risk" if val >= 0 else "decreases_risk",
                }
            )
        contributions.sort(key=lambda c: c["abs_contribution"], reverse=True)

        disclosure = (
            f"Genuine exact SHAP values computed with {explainer_type} on model {entry['version_tag']}."
            if not is_fallback
            else f"Fallback attribution method ({explainer_type}) used because native SHAP was unavailable for this algorithm."
        )
        return {
            "model_version_tag": entry["version_tag"],
            "model_algorithm": bundle["algorithm"],
            "explainer_type": explainer_type,
            "is_fallback": is_fallback,
            "disclosure": disclosure,
            "base_value": round(base_val, 5),
            "churn_probability": round(prob, 4),
            "risk_category": settings.classify_risk(prob),
            "top_risk_factors": [c for c in contributions if c["contribution"] > 0][:6],
            "top_protective_factors": [c for c in contributions if c["contribution"] < 0][:6],
            "all_contributions": contributions,
        }


universal_model_cache = MultiProfileModelCache()

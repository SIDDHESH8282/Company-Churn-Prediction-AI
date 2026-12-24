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
from ..services.data_engineering import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)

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


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _clean_encoded_feature_name(encoded_name: str) -> Tuple[str, str]:
    """Return (human_readable_label, raw_feature_name)."""
    if encoded_name.startswith("num__"):
        raw = encoded_name[len("num__"):]
        return FEATURE_LABELS.get(raw, raw), raw
    if encoded_name.startswith("cat__"):
        rest = encoded_name[len("cat__"):]
        for raw in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
            prefix = f"{raw}_"
            if rest.startswith(prefix):
                val = rest[len(prefix):]
                return f"{FEATURE_LABELS.get(raw, raw)}: {val}", raw
        return rest, rest
    return encoded_name, encoded_name


def _aggregate_global_importance(
    pipeline: Pipeline,
    X_sample: pd.DataFrame,
    algorithm: str,
) -> Tuple[List[Dict[str, Any]], str]:
    """Compute global feature importance aggregated back to canonical business features."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["classifier"]
    feature_names = list(preprocessor.get_feature_names_out())
    X_transformed = preprocessor.transform(X_sample)
    raw_scores: Dict[str, float] = {}
    method = "model_native"

    if algorithm == "xgboost" and XGBOOST_AVAILABLE and DMatrix is not None:
        try:
            eval_x = X_transformed[: min(400, len(X_transformed))]
            contribs = model.get_booster().predict(DMatrix(eval_x), pred_contribs=True)
            # Last column is bias/expected value
            mean_abs = np.mean(np.abs(contribs[:, :-1]), axis=0)
            method = "shap_xgboost_native"
            for fname, score in zip(feature_names, mean_abs):
                _, raw = _clean_encoded_feature_name(fname)
                raw_scores[raw] = raw_scores.get(raw, 0.0) + float(score)
        except Exception as exc:
            logger.warning("Native XGBoost TreeSHAP global fallback: %s", exc)
            raw_scores = {}

    if not raw_scores and SHAP_AVAILABLE:
        try:
            bg = X_transformed[: min(80, len(X_transformed))]
            eval_x = X_transformed[: min(200, len(X_transformed))]
            if algorithm in {"xgboost", "random_forest"}:
                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(eval_x)
                if isinstance(shap_vals, list):
                    vals = np.asarray(shap_vals[1])
                elif getattr(shap_vals, "ndim", 0) == 3:
                    vals = np.asarray(shap_vals[:, :, 1])
                else:
                    vals = np.asarray(shap_vals)
                mean_abs = np.mean(np.abs(vals), axis=0)
                method = "shap_tree"
            else:
                explainer = shap.LinearExplainer(model, bg)
                shap_vals = explainer.shap_values(eval_x)
                vals = np.asarray(shap_vals)
                if vals.ndim == 3:
                    vals = vals[:, :, 1]
                mean_abs = np.mean(np.abs(vals), axis=0)
                method = "shap_linear"

            for fname, score in zip(feature_names, mean_abs):
                _, raw = _clean_encoded_feature_name(fname)
                raw_scores[raw] = raw_scores.get(raw, 0.0) + float(score)
        except Exception as exc:
            logger.warning("SHAP global importance fallback for %s: %s", algorithm, exc)
            raw_scores = {}

    if not raw_scores:
        if hasattr(model, "feature_importances_"):
            method = "model_feature_importances"
            for fname, score in zip(feature_names, model.feature_importances_):
                _, raw = _clean_encoded_feature_name(fname)
                raw_scores[raw] = raw_scores.get(raw, 0.0) + float(score)
        elif hasattr(model, "coef_"):
            method = "logistic_abs_coefficients"
            coefs = np.abs(model.coef_[0])
            for fname, score in zip(feature_names, coefs):
                _, raw = _clean_encoded_feature_name(fname)
                raw_scores[raw] = raw_scores.get(raw, 0.0) + float(score)

    total = sum(raw_scores.values()) or 1.0
    result = [
        {
            "raw_feature": feat,
            "feature": FEATURE_LABELS.get(feat, feat),
            "importance": round(val, 6),
            "importance_pct": round((val / total) * 100.0, 2),
            "method": method,
        }
        for feat, val in sorted(raw_scores.items(), key=lambda x: x[1], reverse=True)
    ]
    return result, method


def train_and_compare_models(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    include_xgboost: bool = True,
) -> Dict[str, Any]:
    """
    Leak-free stratified split -> fit preprocessing inside Pipeline -> train & compare
    Logistic Regression, Random Forest, and XGBoost (if available).
    Selects the champion model using a composite score emphasizing ROC-AUC, F1, and Recall.
    """
    t0 = time.perf_counter()
    labeled = df[df[TARGET_COLUMN].notna()].copy()
    if len(labeled) < 60:
        raise ValueError("At least 60 labeled customer records are required to train models.")

    X = labeled[FEATURE_COLUMNS].copy()
    y = labeled[TARGET_COLUMN].astype(int).values

    if len(np.unique(y)) < 2:
        raise ValueError("Dataset must contain both churned (1) and retained (0) classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    neg_count = int(np.sum(y_train == 0))
    pos_count = int(np.sum(y_train == 1))
    scale_pos_weight = float(neg_count / max(pos_count, 1))

    candidates: List[Tuple[str, str, Any]] = [
        (
            "logistic_regression",
            "Logistic Regression",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                C=0.5,
                random_state=random_state,
            ),
        ),
        (
            "random_forest",
            "Random Forest",
            RandomForestClassifier(
                n_estimators=220,
                max_depth=10,
                min_samples_leaf=4,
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

    timestamp_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    results: List[Dict[str, Any]] = []

    for algo, display_name, estimator in candidates:
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        probs = pipeline.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, zero_division=0))
        rec = float(recall_score(y_test, preds, zero_division=0))
        f1 = float(f1_score(y_test, preds, zero_division=0))
        roc = float(roc_auc_score(y_test, probs))
        pr_auc = float(average_precision_score(y_test, probs))
        cm = confusion_matrix(y_test, preds).tolist()

        # Selection score prioritizes churn detection (ROC-AUC + F1 + Recall)
        selection_score = round(0.45 * roc + 0.35 * f1 + 0.20 * rec, 5)

        global_imp, explainer_type = _aggregate_global_importance(pipeline, X_test, algo)
        version_tag = f"{algo}_{timestamp_tag}"
        artifact_path = settings.MODELS_DIR / f"{version_tag}.joblib"

        # Save background sample for SHAP LinearExplainer compatibility
        preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
        bg_transformed = preprocessor.transform(X_train.iloc[: min(100, len(X_train))])

        payload = {
            "pipeline": pipeline,
            "algorithm": algo,
            "display_name": display_name,
            "version_tag": version_tag,
            "feature_columns": FEATURE_COLUMNS,
            "encoded_feature_names": list(preprocessor.get_feature_names_out()),
            "shap_background": bg_transformed,
            "explainer_type": explainer_type,
            "global_importance": global_imp,
            "metrics": {
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(roc, 4),
                "pr_auc": round(pr_auc, 4),
                "selection_score": selection_score,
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
                "selection_score": selection_score,
                "confusion_matrix": cm,
                "feature_names": FEATURE_COLUMNS,
                "global_importance": global_imp,
                "explainer_type": explainer_type,
            }
        )
        logger.info(
            "Trained %s | ROC-AUC=%.4f | F1=%.4f | Recall=%.4f | Acc=%.4f",
            version_tag, roc, f1, rec, acc,
        )

    champion = max(results, key=lambda r: r["selection_score"])
    duration = round(time.perf_counter() - t0, 2)

    return {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_size": test_size,
        "random_state": random_state,
        "selection_metric": "0.45*ROC-AUC + 0.35*F1 + 0.20*Recall",
        "selected_algorithm": champion["algorithm"],
        "selected_version_tag": champion["version_tag"],
        "xgboost_available": XGBOOST_AVAILABLE,
        "shap_available": SHAP_AVAILABLE,
        "duration_seconds": duration,
        "models": results,
    }


def _normalize_row_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {}
    tenure = data.get("tenure")
    monthly = data.get("monthly_charges")
    total = data.get("total_charges")

    tenure_val = float(tenure) if tenure is not None else 12.0
    monthly_val = float(monthly) if monthly is not None else 70.0
    total_val = float(total) if total is not None else round(tenure_val * monthly_val, 2)

    row["tenure"] = tenure_val
    row["monthly_charges"] = monthly_val
    row["total_charges"] = total_val
    row["senior_citizen"] = int(data.get("senior_citizen") or 0)

    for col in CATEGORICAL_FEATURES:
        val = data.get(col)
        row[col] = str(val).strip() if val is not None and str(val).strip() != "" else "Unknown"
    return row


class ModelRegistryCache:
    """In-memory cache for the active model bundle and SHAP explainer."""

    def __init__(self) -> None:
        self.version_tag: Optional[str] = None
        self.bundle: Optional[Dict[str, Any]] = None
        self.explainer: Any = None
        self.explainer_mode: str = "none"

    def load(self, version_tag: str, artifact_path: str) -> Dict[str, Any]:
        if self.version_tag == version_tag and self.bundle is not None:
            return self.bundle
        path = Path(artifact_path)
        if not path.exists():
            raise FileNotFoundError(f"Model artifact not found at {artifact_path}")
        bundle = joblib.load(path)
        self.bundle = bundle
        self.version_tag = version_tag
        self.explainer = None
        self.explainer_mode = "none"
        self._init_explainer()
        return bundle

    def clear(self) -> None:
        self.version_tag = None
        self.bundle = None
        self.explainer = None
        self.explainer_mode = "none"

    def _init_explainer(self) -> None:
        if self.bundle is None or not SHAP_AVAILABLE:
            return
        algo = self.bundle["algorithm"]
        pipeline: Pipeline = self.bundle["pipeline"]
        model = pipeline.named_steps["classifier"]
        bg = self.bundle.get("shap_background")
        try:
            if algo in {"xgboost", "random_forest"}:
                self.explainer = shap.TreeExplainer(model)
                self.explainer_mode = "shap_tree"
            else:
                self.explainer = shap.LinearExplainer(model, bg)
                self.explainer_mode = "shap_linear"
        except Exception as exc:
            logger.warning("Failed to initialize SHAP explainer for %s: %s", algo, exc)
            self.explainer = None
            self.explainer_mode = "fallback"

    def predict_proba_batch(self, rows: List[Dict[str, Any]]) -> np.ndarray:
        if self.bundle is None:
            raise RuntimeError("No active model loaded.")
        normalized = [_normalize_row_dict(r) for r in rows]
        df = pd.DataFrame(normalized)[FEATURE_COLUMNS]
        pipeline: Pipeline = self.bundle["pipeline"]
        return pipeline.predict_proba(df)[:, 1]

    def explain_instance(self, row_dict: Dict[str, Any]) -> Dict[str, Any]:
        if self.bundle is None:
            raise RuntimeError("No active model loaded.")
        normalized = _normalize_row_dict(row_dict)
        df = pd.DataFrame([normalized])[FEATURE_COLUMNS]
        pipeline: Pipeline = self.bundle["pipeline"]
        preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["classifier"]
        X_trans = preprocessor.transform(df)
        prob = float(pipeline.predict_proba(df)[0, 1])
        encoded_names = list(preprocessor.get_feature_names_out())

        is_fallback = False
        explainer_type = self.explainer_mode
        base_value = 0.0
        shap_vector: Optional[np.ndarray] = None

        if self.bundle["algorithm"] == "xgboost" and XGBOOST_AVAILABLE and DMatrix is not None:
            try:
                contribs = model.get_booster().predict(DMatrix(X_trans), pred_contribs=True)
                shap_vector = np.asarray(contribs[0, :-1], dtype=float)
                base_value = float(contribs[0, -1])
                explainer_type = "shap_xgboost_native"
                is_fallback = False
            except Exception as exc:
                logger.warning("Native XGBoost TreeSHAP failed: %s", exc)
                shap_vector = None

        if shap_vector is None and self.explainer is not None:
            try:
                raw_shap = self.explainer.shap_values(X_trans)
                if isinstance(raw_shap, list):
                    shap_vector = np.asarray(raw_shap[1][0], dtype=float)
                elif getattr(raw_shap, "ndim", 0) == 3:
                    shap_vector = np.asarray(raw_shap[0, :, 1], dtype=float)
                else:
                    shap_vector = np.asarray(raw_shap[0], dtype=float)

                ev = self.explainer.expected_value
                if isinstance(ev, (list, np.ndarray)):
                    ev_arr = np.asarray(ev).flatten()
                    base_value = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
                else:
                    base_value = float(ev)
            except Exception as exc:
                logger.warning("Instance SHAP failed, using disclosed fallback: %s", exc)
                shap_vector = None

        if shap_vector is None:
            is_fallback = True
            explainer_type = "linear_coefficient_proxy"
            if hasattr(model, "coef_"):
                shap_vector = np.asarray(model.coef_[0] * X_trans[0], dtype=float)
                base_value = float(model.intercept_[0])
            elif hasattr(model, "feature_importances_"):
                explainer_type = "weighted_feature_importance_fallback"
                shap_vector = np.asarray(model.feature_importances_ * X_trans[0], dtype=float)
                base_value = 0.5
            else:
                shap_vector = np.zeros(len(encoded_names), dtype=float)
                base_value = 0.5

        # Aggregate one-hot encoded contributions back to original business features
        agg: Dict[str, float] = {}
        for enc_name, contrib in zip(encoded_names, shap_vector):
            _, raw_feat = _clean_encoded_feature_name(enc_name)
            agg[raw_feat] = agg.get(raw_feat, 0.0) + float(contrib)

        contributions: List[Dict[str, Any]] = []
        for raw_feat, val in agg.items():
            contributions.append(
                {
                    "raw_feature": raw_feat,
                    "feature": FEATURE_LABELS.get(raw_feat, raw_feat),
                    "value": normalized.get(raw_feat),
                    "contribution": round(val, 5),
                    "abs_contribution": round(abs(val), 5),
                    "direction": "increases_risk" if val >= 0 else "decreases_risk",
                }
            )
        contributions.sort(key=lambda c: c["abs_contribution"], reverse=True)

        top_risk = [c for c in contributions if c["contribution"] > 0][:6]
        top_protective = [c for c in contributions if c["contribution"] < 0][:6]

        disclosure = (
            f"Genuine SHAP values computed with {explainer_type} on model {self.version_tag}."
            if not is_fallback
            else f"Fallback explanation method ({explainer_type}) used because native SHAP was unavailable."
        )

        return {
            "model_version_tag": self.version_tag,
            "model_algorithm": self.bundle["algorithm"],
            "explainer_type": explainer_type,
            "is_fallback": is_fallback,
            "disclosure": disclosure,
            "base_value": round(base_value, 5),
            "churn_probability": round(prob, 4),
            "risk_category": settings.classify_risk(prob),
            "top_risk_factors": top_risk,
            "top_protective_factors": top_protective,
            "all_contributions": contributions,
        }


model_cache = ModelRegistryCache()

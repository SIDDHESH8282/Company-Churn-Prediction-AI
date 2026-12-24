import io
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

# Canonical schema columns used by the telecom churn ML pipeline
NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges", "senior_citizen"]
CATEGORICAL_FEATURES = [
    "gender",
    "partner",
    "dependents",
    "phone_service",
    "multiple_lines",
    "internet_service",
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
    "contract",
    "paperless_billing",
    "payment_method",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "actual_churn"

IBM_TELCO_FILENAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# Friendly mapping from raw IBM CSV column names (and common SaaS/banking/ecommerce variants)
DEFAULT_COLUMN_ALIASES: Dict[str, List[str]] = {
    "external_customer_id": ["customerID", "customer_id", "id", "account_id", "user_id", "client_id"],
    "gender": ["gender", "sex"],
    "senior_citizen": ["SeniorCitizen", "senior_citizen", "is_senior"],
    "partner": ["Partner", "partner", "has_partner"],
    "dependents": ["Dependents", "dependents", "has_dependents"],
    "tenure": ["tenure", "tenure_months", "months_active", "account_age_months"],
    "phone_service": ["PhoneService", "phone_service"],
    "multiple_lines": ["MultipleLines", "multiple_lines"],
    "internet_service": ["InternetService", "internet_service", "plan_tier", "product_tier"],
    "online_security": ["OnlineSecurity", "online_security", "security_addon"],
    "online_backup": ["OnlineBackup", "online_backup", "backup_addon"],
    "device_protection": ["DeviceProtection", "device_protection"],
    "tech_support": ["TechSupport", "tech_support", "priority_support"],
    "streaming_tv": ["StreamingTV", "streaming_tv"],
    "streaming_movies": ["StreamingMovies", "streaming_movies"],
    "contract": ["Contract", "contract", "contract_type", "billing_cycle", "subscription_type"],
    "paperless_billing": ["PaperlessBilling", "paperless_billing", "autopay_paperless"],
    "payment_method": ["PaymentMethod", "payment_method", "payment_type"],
    "monthly_charges": ["MonthlyCharges", "monthly_charges", "mrr", "monthly_fee", "monthly_spend"],
    "total_charges": ["TotalCharges", "total_charges", "lifetime_value", "ltv", "total_spend"],
    "actual_churn": ["Churn", "churn", "actual_churn", "is_churned", "exited", "attrition"],
}

FEATURE_LABELS: Dict[str, str] = {
    "tenure": "Tenure (months)",
    "monthly_charges": "Monthly Charges ($)",
    "total_charges": "Total Charges ($)",
    "senior_citizen": "Senior Citizen",
    "gender": "Gender",
    "partner": "Partner",
    "dependents": "Dependents",
    "phone_service": "Phone Service",
    "multiple_lines": "Multiple Lines",
    "internet_service": "Internet Service",
    "online_security": "Online Security",
    "online_backup": "Online Backup",
    "device_protection": "Device Protection",
    "tech_support": "Tech Support",
    "streaming_tv": "Streaming TV",
    "streaming_movies": "Streaming Movies",
    "contract": "Contract Type",
    "paperless_billing": "Paperless Billing",
    "payment_method": "Payment Method",
}


def auto_detect_column_mapping(columns: List[str]) -> Dict[str, str]:
    """Return mapping: canonical_name -> source_column_name."""
    lower_map = {c.strip().lower(): c for c in columns}
    mapping: Dict[str, str] = {}
    for canonical, aliases in DEFAULT_COLUMN_ALIASES.items():
        for alias in aliases:
            if alias.lower() in lower_map:
                mapping[canonical] = lower_map[alias.lower()]
                break
    return mapping


def parse_churn_label(series: pd.Series) -> pd.Series:
    def _conv(val: Any) -> Optional[int]:
        if pd.isna(val):
            return np.nan
        s = str(val).strip().lower()
        if s in {"yes", "1", "true", "churned", "exited", "left", "y"}:
            return 1
        if s in {"no", "0", "false", "retained", "stayed", "active", "n"}:
            return 0
        try:
            n = int(float(s))
            return 1 if n == 1 else (0 if n == 0 else np.nan)
        except Exception:
            return np.nan

    return series.apply(_conv)


def clean_and_standardize_dataframe(
    raw_df: pd.DataFrame,
    custom_mapping: Optional[Dict[str, str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, str]]:
    """
    Validate, clean, deduplicate, handle missing values, and map any CSV into the
    canonical ChurnGuard schema while retaining extra domain columns.
    """
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    initial_rows = len(df)
    initial_cols = len(df.columns)

    detected = auto_detect_column_mapping(list(df.columns))
    if custom_mapping:
        # custom_mapping: canonical -> source_column
        for canonical, src_col in custom_mapping.items():
            if src_col and src_col in df.columns:
                detected[canonical] = src_col

    if "external_customer_id" not in detected:
        df["__generated_id"] = [f"CUST-{i + 1:05d}" for i in range(len(df))]
        detected["external_customer_id"] = "__generated_id"

    # Check if customer ID duplicates exist
    id_col = detected["external_customer_id"]
    df[id_col] = df[id_col].astype(str).str.strip()
    df = df.drop_duplicates(subset=[id_col], keep="first").reset_index(drop=True)
    duplicates_removed = initial_rows - len(df)

    std = pd.DataFrame(index=df.index)
    std["external_customer_id"] = df[id_col].astype(str).str.strip()

    missing_handled = 0

    # Numeric columns
    for col in NUMERIC_FEATURES:
        src = detected.get(col)
        if src and src in df.columns:
            numeric_series = pd.to_numeric(
                df[src].replace(r"^\s*$", np.nan, regex=True), errors="coerce"
            )
            n_missing = int(numeric_series.isna().sum())
            if n_missing > 0:
                if col == "total_charges" and "tenure" in detected and "monthly_charges" in detected:
                    t_vals = pd.to_numeric(df[detected["tenure"]], errors="coerce").fillna(0)
                    m_vals = pd.to_numeric(df[detected["monthly_charges"]], errors="coerce").fillna(0)
                    est = t_vals * m_vals
                    numeric_series = numeric_series.fillna(est)
                else:
                    fill_val = float(numeric_series.median()) if numeric_series.notna().any() else 0.0
                    numeric_series = numeric_series.fillna(fill_val)
                missing_handled += n_missing
            if col == "senior_citizen":
                std[col] = numeric_series.round().clip(0, 1).astype(int)
            else:
                std[col] = numeric_series.clip(lower=0).astype(float)
        else:
            default_val = 0 if col == "senior_citizen" else (12.0 if col == "tenure" else 0.0)
            std[col] = default_val

    # If total_charges was absent and we have tenure & monthly_charges, compute it
    if "total_charges" not in detected:
        std["total_charges"] = (std["tenure"] * std["monthly_charges"]).round(2)

    # Categorical columns
    for col in CATEGORICAL_FEATURES:
        src = detected.get(col)
        if src and src in df.columns:
            cat_series = df[src].replace(r"^\s*$", np.nan, regex=True)
            n_missing = int(cat_series.isna().sum())
            if n_missing > 0:
                mode_vals = cat_series.mode()
                fill = str(mode_vals.iloc[0]) if len(mode_vals) > 0 else "Unknown"
                cat_series = cat_series.fillna(fill)
                missing_handled += n_missing
            std[col] = cat_series.astype(str).str.strip()
        else:
            std[col] = "Unknown"

    # Actual churn label (optional for unlabeled scoring uploads)
    has_labels = False
    actual_churn_rate: Optional[float] = None
    if TARGET_COLUMN in detected and detected[TARGET_COLUMN] in df.columns:
        parsed_target = parse_churn_label(df[detected[TARGET_COLUMN]])
        if parsed_target.notna().any():
            std[TARGET_COLUMN] = parsed_target
            has_labels = True
            valid = parsed_target.dropna()
            actual_churn_rate = round(float(valid.mean()), 4) if len(valid) > 0 else None
        else:
            std[TARGET_COLUMN] = np.nan
    else:
        std[TARGET_COLUMN] = np.nan

    # Store unmapped extra columns as JSON-friendly dict per row
    mapped_src_cols = set(detected.values())
    extra_cols = [c for c in df.columns if c not in mapped_src_cols and not c.startswith("__")]
    if extra_cols:
        extras: List[Dict[str, Any]] = []
        for row in df[extra_cols].to_dict(orient="records"):
            cleaned_row = {}
            for k, v in row.items():
                if pd.isna(v):
                    cleaned_row[k] = None
                elif isinstance(v, (np.floating, float)):
                    cleaned_row[k] = None if math.isnan(v) or math.isinf(v) else float(v)
                elif isinstance(v, (np.integer, int)):
                    cleaned_row[k] = int(v)
                else:
                    cleaned_row[k] = str(v)
            extras.append(cleaned_row)
        std["__extra_features"] = extras
    else:
        std["__extra_features"] = [None] * len(std)

    validation_summary = {
        "initial_rows": int(initial_rows),
        "final_rows": int(len(std)),
        "initial_columns": int(initial_cols),
        "mapped_canonical_columns": len(
            [k for k in detected.keys() if k != "external_customer_id" or detected[k] != "__generated_id"]
        ),
        "duplicates_removed": int(duplicates_removed),
        "missing_values_handled": int(missing_handled),
        "has_churn_labels": has_labels,
        "actual_churn_rate": actual_churn_rate,
        "extra_columns_preserved": extra_cols[:25],
    }
    clean_mapping = {k: v for k, v in detected.items() if v != "__generated_id"}
    return std, validation_summary, clean_mapping


def generate_synthetic_telco_dataframe(n_rows: int = 1500, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic clearly-labeled synthetic telecom customer churn dataset.
    Used as a fallback if the public IBM dataset is unavailable or when a user requests synthetic data.
    """
    rng = np.random.default_rng(seed)

    genders = rng.choice(["Female", "Male"], size=n_rows)
    senior = rng.choice([0, 1], size=n_rows, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_rows, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n_rows, p=[0.30, 0.70])

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_rows,
        p=[0.55, 0.21, 0.24],
    )
    tenure = np.zeros(n_rows, dtype=int)
    for i in range(n_rows):
        if contract[i] == "Month-to-month":
            tenure[i] = int(np.clip(rng.exponential(16), 1, 72))
        elif contract[i] == "One year":
            tenure[i] = int(rng.integers(6, 73))
        else:
            tenure[i] = int(rng.integers(18, 73))

    phone_service = rng.choice(["Yes", "No"], size=n_rows, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], size=n_rows, p=[0.46, 0.54]),
    )
    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=n_rows,
        p=[0.44, 0.34, 0.22],
    )

    def _addon(p_yes: float) -> np.ndarray:
        return np.where(
            internet_service == "No",
            "No internet service",
            rng.choice(["Yes", "No"], size=n_rows, p=[p_yes, 1 - p_yes]),
        )

    online_security = _addon(0.36)
    online_backup = _addon(0.44)
    device_protection = _addon(0.44)
    tech_support = _addon(0.37)
    streaming_tv = _addon(0.49)
    streaming_movies = _addon(0.49)

    paperless_billing = rng.choice(["Yes", "No"], size=n_rows, p=[0.59, 0.41])
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        size=n_rows,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    monthly_charges = np.full(n_rows, 20.0)
    monthly_charges += (internet_service == "DSL") * rng.uniform(22, 34, n_rows)
    monthly_charges += (internet_service == "Fiber optic") * rng.uniform(50, 62, n_rows)
    monthly_charges += (multiple_lines == "Yes") * rng.uniform(4, 9, n_rows)
    for addon_arr in [online_security, online_backup, device_protection, tech_support]:
        monthly_charges += (addon_arr == "Yes") * rng.uniform(4, 7, n_rows)
    for addon_arr in [streaming_tv, streaming_movies]:
        monthly_charges += (addon_arr == "Yes") * rng.uniform(8, 12, n_rows)
    monthly_charges += rng.normal(0, 2.2, n_rows)
    monthly_charges = np.round(np.clip(monthly_charges, 18.25, 118.75), 2)
    total_charges = np.round(np.clip(monthly_charges * tenure + rng.normal(0, 25, n_rows), 0, None), 2)

    # Log-odds model to create realistic correlations
    logit = -1.75
    logit += (contract == "Month-to-month") * 1.45
    logit += (contract == "Two year") * -1.35
    logit += (contract == "One year") * -0.55
    logit += (internet_service == "Fiber optic") * 0.65
    logit += (internet_service == "No") * -0.85
    logit += (payment_method == "Electronic check") * 0.45
    logit += (online_security == "No") * 0.35
    logit += (tech_support == "No") * 0.32
    logit += (senior == 1) * 0.25
    logit += (paperless_billing == "Yes") * 0.20
    logit += (partner == "No") * 0.12
    logit += -0.036 * tenure
    logit += 0.011 * (monthly_charges - 60.0)
    logit += rng.normal(0, 0.35, n_rows)

    probs = 1.0 / (1.0 + np.exp(-logit))
    churn = np.where(rng.uniform(0, 1, size=n_rows) < probs, "Yes", "No")

    return pd.DataFrame(
        {
            "customerID": [f"SYN-{i + 1:05d}" for i in range(n_rows)],
            "gender": genders,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": churn,
        }
    )


def get_csv_template_content() -> str:
    sample_rows = pd.DataFrame(
        [
            {
                "customerID": "SAMPLE-0001",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 6,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 85.50,
                "TotalCharges": 513.00,
                "Churn": "Yes",
            },
            {
                "customerID": "SAMPLE-0002",
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 48,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 64.25,
                "TotalCharges": 3084.00,
                "Churn": "No",
            },
        ]
    )
    buf = io.StringIO()
    sample_rows.to_csv(buf, index=False)
    return buf.getvalue()

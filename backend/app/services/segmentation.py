from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from ..database import sqlite_repo


def _describe_cluster(
    cluster_idx: int,
    size: int,
    avg_pred: float,
    top_stats: List[Tuple[str, float, float]],
    dominant_cat: str,
) -> Tuple[str, str]:
    risk_lbl = "High-Risk" if avg_pred >= 0.55 else ("Moderate-Risk" if avg_pred >= 0.30 else "Stable")
    if top_stats:
        lead_name, lead_val, lead_overall = top_stats[0]
        rel = "High" if lead_val >= lead_overall * 1.15 else ("Low" if lead_val <= lead_overall * 0.85 else "Core")
        name = f"{risk_lbl} · {rel} {lead_name.replace('_', ' ').title()}"
        stat_str = ", ".join(f"{n.replace('_', ' ').title()} avg {v:,.1f}" for n, v, _ in top_stats[:3])
    else:
        name = f"{risk_lbl} Cluster {cluster_idx + 1}"
        stat_str = f"{size:,} records"

    desc = (
        f"Segment of {size:,} customers ({stat_str}). "
        + (f"Most common profile tag: {dominant_cat}. " if dominant_cat and dominant_cat != "Unknown" else "")
        + f"Average predicted churn probability is {avg_pred * 100:.1f}%."
    )
    return name, desc


def compute_customer_segments(profile_id: int, dataset_id: int, n_clusters: int = 4) -> List[Dict[str, Any]]:
    """Run industry-agnostic K-Means clustering scoped strictly to a profile's active dataset."""
    customers = sqlite_repo.get_all_customers_for_dataset(dataset_id, profile_id=profile_id)
    if len(customers) < 12:
        return []

    k = min(n_clusters, max(2, len(customers) // 10))
    # Build numeric matrix dynamically from canonical columns or extra_features
    records = []
    for c in customers:
        row: Dict[str, Any] = {
            "__id": int(c["id"]),
            "__actual": c.get("actual_churn"),
            "__pred": c.get("predicted_churn_prob"),
            "__contract": c.get("contract") or "Unknown",
            "__internet": c.get("internet_service") or "Unknown",
        }
        extras = c.get("extra_features") or {}
        if extras and (c.get("tenure") is None or c.get("monthly_charges") is None):
            # Non-telecom universal dataset: pull real numeric features from extra_features
            for ek, ev in extras.items():
                if isinstance(ev, (int, float)) and not isinstance(ev, bool):
                    row[ek] = float(ev)
            # Pick a dominant categorical display label
            for ek, ev in extras.items():
                if isinstance(ev, str) and ev and row["__contract"] == "Unknown":
                    row["__contract"] = f"{ek.replace('_', ' ').title()}: {ev}"
                    break
        else:
            tenure = float(c.get("tenure") or 0.0)
            monthly = float(c.get("monthly_charges") or 0.0)
            total = float(c.get("total_charges") or (tenure * monthly))
            contract_ord = {"Month-to-month": 0.0, "One year": 1.0, "Two year": 2.0}.get(c.get("contract") or "", 0.0)
            row["tenure"] = tenure
            row["monthly_charges"] = monthly
            row["total_charges"] = total
            row["contract_ord"] = contract_ord
        records.append(row)

    df = pd.DataFrame(records)
    num_cols = [
        col for col in df.columns
        if not col.startswith("__") and pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique(dropna=True) > 1
    ][:6]

    if not num_cols:
        return []

    raw_mat = df[num_cols].values.astype(float)
    raw_mat = SimpleImputer(strategy="median").fit_transform(raw_mat)
    scaled = StandardScaler().fit_transform(raw_mat)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["__cluster"] = km.fit_predict(scaled)

    overall_means = {col: float(np.nanmean(df[col])) for col in num_cols}
    # Pick best display columns for avg_tenure / avg_monthly_charges cards
    tenure_col = next((c for c in num_cols if "tenure" in c.lower() or "months" in c.lower() or "age" in c.lower() or "order" in c.lower()), num_cols[0])
    spend_col = next((c for c in num_cols if any(k in c.lower() for k in ["charge", "mrr", "fee", "spend", "value", "balance", "salary"])), num_cols[-1])

    segment_defs: List[Dict[str, Any]] = []
    for cluster_idx in sorted(df["__cluster"].unique()):
        sub = df[df["__cluster"] == cluster_idx]
        valid_actual = sub["__actual"].dropna()
        actual_rate = float(valid_actual.mean()) if len(valid_actual) > 0 else None
        valid_pred = sub["__pred"].dropna()
        avg_pred = float(valid_pred.mean()) if len(valid_pred) > 0 else 0.0
        dom_contract = str(sub["__contract"].mode().iloc[0]) if not sub["__contract"].mode().empty else "Unknown"
        dom_internet = str(sub["__internet"].mode().iloc[0]) if not sub["__internet"].mode().empty else "Unknown"

        top_stats = [
            (col, round(float(sub[col].mean()), 2), overall_means[col])
            for col in num_cols
            if col != "contract_ord"
        ]
        # Order stats by relative deviation from overall mean for informative segment names
        top_stats.sort(key=lambda t: abs(t[1] - t[2]) / (abs(t[2]) + 1e-6), reverse=True)

        name, desc = _describe_cluster(int(cluster_idx), len(sub), avg_pred, top_stats, dom_contract)

        summary_metrics = {
            col: round(float(sub[col].mean()), 2)
            for col in num_cols
            if col != "contract_ord"
        }
        segment_defs.append(
            {
                "cluster_index": int(cluster_idx),
                "name": name,
                "description": desc,
                "customer_count": int(len(sub)),
                "avg_tenure": round(float(sub[tenure_col].mean()), 1),
                "avg_monthly_charges": round(float(sub[spend_col].mean()), 2),
                "actual_churn_rate": round(actual_rate, 4) if actual_rate is not None else None,
                "avg_predicted_churn_prob": round(avg_pred, 4) if len(valid_pred) > 0 else None,
                "dominant_contract": dom_contract,
                "dominant_internet": dom_internet,
                "summary_metrics": summary_metrics,
            }
        )

    assignments = [(int(row["__cluster"]), int(row["__id"])) for _, row in df[["__cluster", "__id"]].iterrows()]
    return sqlite_repo.replace_segments(profile_id, dataset_id, segment_defs, assignments)

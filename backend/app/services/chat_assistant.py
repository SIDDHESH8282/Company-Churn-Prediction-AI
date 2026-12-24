from typing import Any, Dict, Optional
from ..database import sqlite_repo

FOLLOWUP_SUGGESTIONS = [
    "How many customers are at high or critical risk?",
    "What is the overall actual churn rate?",
    "Which customers have the highest predicted churn?",
    "What are the most important churn factors?",
    "Which customer segments need attention?",
    "How is the active ML model performing?",
]


def answer_analytics_question(message: str, profile_id: Optional[int] = None) -> Dict[str, Any]:
    """
    Safe, read-only analytical assistant strictly scoped to a single company/product profile.
    Uses parameterized SQLite queries only—never executes user-supplied SQL.
    """
    pid = sqlite_repo.resolve_profile_id(profile_id)
    profile = sqlite_repo.get_profile(pid)
    q = message.lower().strip()
    ds = sqlite_repo.get_active_dataset(pid)
    if not ds:
        return {
            "answer": f"No active dataset is loaded for profile **{profile['name']}** yet. Upload a CSV or generate a synthetic dataset in Dataset Management.",
            "intent": "no_data",
            "data_points": {},
            "suggested_followups": FOLLOWUP_SUGGESTIONS[:3],
            "source_note": f"Profile: {profile['name']} ({profile['industry_label']}).",
        }

    ds_id = ds["id"]
    model = sqlite_repo.get_active_model(pid)
    with sqlite_repo.get_conn() as conn:
        total_customers = conn.execute(
            "SELECT COUNT(*) FROM customers WHERE profile_id = ? AND dataset_id = ?", (pid, ds_id)
        ).fetchone()[0]

    prov = "synthetic dataset" if ds["is_synthetic"] else f"dataset '{ds['name']}'"
    source_note = f"[{profile['name']} · {profile['industry_label']}] Computed live from {prov} ({total_customers:,} records)" + (
        f" and model {model['version_tag']}." if model else "."
    )

    if any(k in q for k in ["which customers", "top customers", "highest predicted", "riskiest", "most likely to leave"]):
        with sqlite_repo.get_conn() as conn:
            rows = conn.execute(
                """
                SELECT id, external_customer_id, predicted_churn_prob, predicted_risk_category, contract, tenure, monthly_charges
                FROM customers
                WHERE profile_id = ? AND dataset_id = ? AND predicted_churn_prob IS NOT NULL
                ORDER BY predicted_churn_prob DESC LIMIT 8
                """,
                (pid, ds_id),
            ).fetchall()
        if not rows:
            return {
                "answer": "No predictions are available yet for this profile. Train an AutoML model first in Dataset Management.",
                "intent": "top_risk_customers",
                "data_points": {},
                "suggested_followups": FOLLOWUP_SUGGESTIONS[:3],
                "source_note": source_note,
            }
        items = [
            f"- **{r['external_customer_id']}**: {r['predicted_churn_prob'] * 100:.1f}% ({r['predicted_risk_category']})"
            for r in rows
        ]
        return {
            "answer": "Customers with the **highest predicted churn probability** (model-estimated):\n\n" + "\n".join(items),
            "intent": "top_risk_customers",
            "data_points": {"customers": [dict(r) for r in rows]},
            "suggested_followups": ["How many customers are at high or critical risk?", "What are the most important churn factors?"],
            "source_note": source_note,
        }

    if any(k in q for k in ["high risk", "critical", "at risk", "how many customers"]):
        with sqlite_repo.get_conn() as conn:
            rows = conn.execute(
                """
                SELECT predicted_risk_category, COUNT(*) AS cnt
                FROM customers
                WHERE profile_id = ? AND dataset_id = ? AND predicted_risk_category IS NOT NULL
                GROUP BY predicted_risk_category
                """,
                (pid, ds_id),
            ).fetchall()
        counts = {r["predicted_risk_category"]: int(r["cnt"]) for r in rows}
        high, crit = counts.get("High", 0), counts.get("Critical", 0)
        med, low = counts.get("Medium", 0), counts.get("Low", 0)
        combined = high + crit
        pct = (combined / total_customers * 100) if total_customers else 0.0
        return {
            "answer": (
                f"Predicted churn risk breakdown for **{profile['name']}**:\n\n"
                f"- **Critical risk (75%–100%)**: {crit:,}\n"
                f"- **High risk (50%–74%)**: {high:,}\n"
                f"- **Combined High + Critical**: **{combined:,} ({pct:.1f}%)**\n"
                f"- **Medium risk (30%–49%)**: {med:,}\n"
                f"- **Low risk (0%–29%)**: {low:,}\n\n"
                "*Forward-looking model predictions, distinct from historical churn labels.*"
            ),
            "intent": "risk_counts",
            "data_points": {"Critical": crit, "High": high, "Medium": med, "Low": low, "total": total_customers},
            "suggested_followups": ["Which customers have the highest predicted churn?", "Which customer segments need attention?"],
            "source_note": source_note,
        }

    if "contract" in q:
        with sqlite_repo.get_conn() as conn:
            rows = conn.execute(
                """
                SELECT contract, COUNT(*) AS cnt, AVG(actual_churn) AS act, AVG(predicted_churn_prob) AS pred
                FROM customers WHERE profile_id = ? AND dataset_id = ? AND contract IS NOT NULL
                GROUP BY contract
                """,
                (pid, ds_id),
            ).fetchall()
        if not rows:
            return {
                "answer": f"The active dataset for **{profile['name']}** does not have a mapped `contract` column. Try asking about *top churn factors*, *high-risk customers*, or *segments*.",
                "intent": "contract_churn",
                "data_points": {},
                "suggested_followups": ["What are the most important churn factors?", "Which customer segments need attention?"],
                "source_note": source_note,
            }
        lines = []
        for r in rows:
            act_s = f"{r['act'] * 100:.1f}%" if r["act"] is not None else "N/A"
            pred_s = f"{r['pred'] * 100:.1f}%" if r["pred"] is not None else "N/A"
            lines.append(f"- **{r['contract']}** ({int(r['cnt']):,}): Actual **{act_s}** | Avg predicted **{pred_s}**")
        return {
            "answer": "Churn breakdown by **contract type**:\n\n" + "\n".join(lines),
            "intent": "contract_churn",
            "data_points": {"contracts": [dict(r) for r in rows]},
            "suggested_followups": ["What are the most important churn factors?", "Which customer segments need attention?"],
            "source_note": source_note,
        }

    if any(k in q for k in ["factor", "important", "feature", "why", "driver", "shap"]):
        if not model or not model.get("global_importance"):
            return {
                "answer": f"No trained model is active for **{profile['name']}** yet. Upload labeled data and run AutoML training.",
                "intent": "top_factors",
                "data_points": {},
                "suggested_followups": FOLLOWUP_SUGGESTIONS[:3],
                "source_note": source_note,
            }
        top_feats = model["global_importance"][:6]
        lines = [
            f"{i + 1}. **{f['feature']}** — {f.get('importance_pct', 0):.1f}% relative share (`{f.get('method', 'model')}`)"
            for i, f in enumerate(top_feats)
        ]
        return {
            "answer": f"Top global churn drivers for **{profile['name']}** ({model['display_name']}):\n\n" + "\n".join(lines),
            "intent": "top_factors",
            "data_points": {"top_features": top_feats},
            "suggested_followups": ["Which customers have the highest predicted churn?", "How is the active ML model performing?"],
            "source_note": source_note,
        }

    if "segment" in q or "cluster" in q:
        segs = sqlite_repo.list_segments(ds_id, pid)
        if not segs:
            return {
                "answer": "No customer segments computed yet for this profile.",
                "intent": "segments",
                "data_points": {},
                "suggested_followups": FOLLOWUP_SUGGESTIONS[:3],
                "source_note": source_note,
            }
        lines = [
            f"- **{s['name']}** ({s['customer_count']:,}): Avg predicted **{(s['avg_predicted_churn_prob'] or 0) * 100:.1f}%**"
            + (f", Actual **{s['actual_churn_rate'] * 100:.1f}%**" if s["actual_churn_rate"] is not None else "")
            for s in segs
        ]
        return {
            "answer": f"Customer segments for **{profile['name']}** (highest predicted risk first):\n\n" + "\n".join(lines),
            "intent": "segments",
            "data_points": {"segment_count": len(segs)},
            "suggested_followups": ["Which customers have the highest predicted churn?", "How many customers are at high or critical risk?"],
            "source_note": source_note,
        }

    if any(k in q for k in ["model", "auc", "accuracy", "f1", "recall", "precision", "metric"]):
        if not model:
            return {
                "answer": f"No active AutoML model is trained for **{profile['name']}** yet.",
                "intent": "model_metrics",
                "data_points": {},
                "suggested_followups": FOLLOWUP_SUGGESTIONS[:3],
                "source_note": source_note,
            }
        return {
            "answer": (
                f"Active champion model for **{profile['name']}**: **{model['display_name']}** (`{model['version_tag']}`)\n\n"
                f"- **ROC-AUC**: {model['roc_auc']:.4f}\n"
                f"- **F1-Score**: {model['f1_score']:.4f}\n"
                f"- **Recall**: {model['recall']:.4f}\n"
                f"- **Precision**: {model['precision']:.4f}\n"
                f"- **Accuracy**: {model['accuracy']:.4f}"
            ),
            "intent": "model_metrics",
            "data_points": {"roc_auc": model["roc_auc"], "f1_score": model["f1_score"], "recall": model["recall"]},
            "suggested_followups": ["What are the most important churn factors?", "What is the overall actual churn rate?"],
            "source_note": source_note,
        }

    with sqlite_repo.get_conn() as conn:
        row = conn.execute(
            """
            SELECT COUNT(actual_churn) AS labeled_cnt,
                   SUM(CASE WHEN actual_churn = 1 THEN 1 ELSE 0 END) AS churned_cnt,
                   AVG(predicted_churn_prob) AS avg_pred
            FROM customers WHERE profile_id = ? AND dataset_id = ?
            """,
            (pid, ds_id),
        ).fetchone()
    labeled = int(row["labeled_cnt"] or 0)
    churned = int(row["churned_cnt"] or 0)
    act_str = f"{(churned / labeled * 100):.2f}%" if labeled else "N/A (unlabeled dataset)"
    pred_str = f"{(row['avg_pred'] * 100):.2f}%" if row["avg_pred"] is not None else "N/A"
    return {
        "answer": (
            f"Summary for **{profile['name']}** ({profile['industry_label']}, dataset **{ds['name']}**"
            + (" — **SYNTHETIC**" if ds["is_synthetic"] else "")
            + f", {total_customers:,} customers):\n\n"
            f"- **Historical actual churn rate**: **{act_str}** ({churned:,} of {labeled:,} labeled)\n"
            f"- **Average predicted churn probability**: **{pred_str}**"
        ),
        "intent": "overall_summary",
        "data_points": {"total_customers": total_customers, "labeled_count": labeled, "actual_churn_count": churned},
        "suggested_followups": FOLLOWUP_SUGGESTIONS[:4],
        "source_note": source_note,
    }

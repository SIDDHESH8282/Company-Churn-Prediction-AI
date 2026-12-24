import json
from typing import Any, Dict, List, Optional
from ..core.config import settings
from ..core.logging_config import logger

try:
    from openai import OpenAI
    OPENAI_SDK_AVAILABLE = True
except Exception:
    OPENAI_SDK_AVAILABLE = False

ADVISOR_DISCLAIMER = (
    "Recommendations are advisory only and do not guarantee churn prevention. "
    "Churn probability is calculated exclusively by the ML model; do not automatically grant discounts without approval."
)

INDUSTRY_PLAYBOOKS: Dict[str, List[str]] = {
    "telecom": [
        "Schedule a plan right-sizing call to check voice/data usage and explain longer-term contract predictability (no automatic discount applied).",
        "Promote reliability add-ons such as Tech Support or Online Security when missing on high-spend fiber accounts.",
        "Offer smooth onboarding to automated bank transfer or credit card autopay to reduce payment-channel friction.",
    ],
    "ecommerce": [
        "Trigger a personalized re-engagement sequence highlighting recently browsed categories or reorder reminders without automatic markdowns.",
        "Review return/refund reasons and proactively contact the buyer to resolve sizing, fulfillment, or product-quality friction.",
        "Invite repeat buyers into the relevant loyalty tier benefits overview to encourage ongoing engagement.",
    ],
    "saas": [
        "Assign a Customer Success Manager to run an adoption workshop targeting under-utilized features and inactive seats.",
        "Audit open support tickets and onboarding milestones to resolve blockers before the next renewal cycle.",
        "Discuss annual billing stability and executive value reviews (no unauthorized discount promises).",
    ],
    "banking": [
        "Arrange a relationship manager check-in to review product fit, fee transparency, and digital banking activation.",
        "Verify whether the customer faces friction with multi-product servicing or account balance thresholds.",
        "Offer personalized financial literacy or product-consolidation guidance aligned with regulatory guidelines.",
    ],
    "streaming": [
        "Deliver personalized content recommendations based on viewing preferences to re-ignite weekly engagement.",
        "Investigate recent playback/buffering complaints and confirm device app updates or network troubleshooting.",
        "Review tier suitability (e.g., Basic/Standard/Premium) so the subscriber feels their monthly fee matches usage.",
    ],
    "custom": [
        "Reach out proactively to uncover primary dissatisfaction drivers and align service tier with actual usage.",
        "Prioritize resolution of open support requests and capture structured feedback in the CRM.",
        "Schedule a value check-in before the next renewal or repurchase window (no automatic discount applied).",
    ],
}


def _build_deterministic_advice(
    customer_data: Dict[str, Any],
    churn_prob: float,
    risk_category: str,
    explanation: Dict[str, Any],
    industry: str = "telecom",
    profile_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cid = customer_data.get("external_customer_id", "Customer")
    pct = round(churn_prob * 100, 1)
    ind_key = industry if industry in INDUSTRY_PLAYBOOKS else "custom"
    ind_label = ind_key.replace("_", " ").title()

    top_risks = explanation.get("top_risk_factors", [])[:3]
    top_prot = explanation.get("top_protective_factors", [])[:2]

    risk_names = [f"{r['feature']} ({r['value']})" for r in top_risks]
    prot_names = [f"{p['feature']} ({p['value']})" for p in top_prot]

    baseline_note = ""
    if profile_stats and profile_stats.get("actual_churn_rate") is not None:
        baseline_note = f" (workspace baseline historical churn: {profile_stats['actual_churn_rate']}%)"

    risk_summary = (
        f"[{ind_label}] Customer {cid} is classified as {risk_category} Risk with a model-predicted churn "
        f"probability of {pct}%{baseline_note}."
    )

    if risk_names:
        explanation_text = f"The primary feature attributions pushing churn risk higher are {', '.join(risk_names)}."
    else:
        explanation_text = "No single dominant upward risk factor stood out above the model baseline."

    if prot_names:
        explanation_text += f" Factors currently reducing predicted risk include {', '.join(prot_names)}."

    recs: List[str] = list(INDUSTRY_PLAYBOOKS[ind_key])
    # Add targeted attribute-specific suggestion when relevant
    if top_risks:
        lead = top_risks[0]
        recs.insert(
            0,
            f"Address top risk driver '{lead['feature']}' (current value: {lead['value']}) during direct outreach to diagnose root cause.",
        )

    follow_ups = [
        "Log customer sentiment and churn driver feedback in the CRM within 24 hours."
        if risk_category in {"Critical", "High"}
        else "Schedule a standard account check-in during the next review cycle.",
        "Monitor key engagement and support metrics over the next 30 days.",
        "Re-run prediction scoring after any approved account or plan change.",
    ]

    msg = (
        f"Hi there,\n\n"
        f"We're reaching out from our {ind_label} Customer Success team regarding account {cid}. "
        f"We want to ensure you're getting strong value from your current experience and address any questions "
        f"or friction points. Would you be open to a brief 10-minute check-in this week to review your account "
        f"options?\n\n"
        f"Best regards,\nCustomer Success Team"
    )

    return {
        "generation_mode": "deterministic_fallback",
        "llm_model": None,
        "risk_summary": risk_summary,
        "risk_factors_explanation": explanation_text,
        "recommendations": recs[:5],
        "suggested_message": msg,
        "follow_up_actions": follow_ups,
        "disclaimer": (
            f"{ADVISOR_DISCLAIMER} Note: Generated via industry-specific deterministic playbook fallback "
            "because OPENAI_API_KEY is not configured."
        ),
    }


def generate_retention_advice(
    customer_data: Dict[str, Any],
    churn_prob: float,
    risk_category: str,
    explanation: Dict[str, Any],
    industry: str = "telecom",
    profile_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not (settings.openai_configured and OPENAI_SDK_AVAILABLE):
        return _build_deterministic_advice(customer_data, churn_prob, risk_category, explanation, industry, profile_stats)

    try:
        client = OpenAI(api_key=settings.OPENAI_API_KEY, timeout=settings.OPENAI_TIMEOUT_SECONDS)

        top_risks = [
            {"feature": r["feature"], "value": r["value"], "attribution": r["contribution"]}
            for r in explanation.get("top_risk_factors", [])[:5]
        ]
        top_prot = [
            {"feature": p["feature"], "value": p["value"], "attribution": p["contribution"]}
            for p in explanation.get("top_protective_factors", [])[:4]
        ]

        safe_profile = {
            k: v for k, v in customer_data.items() if k not in {"extra_features", "id", "dataset_id", "profile_id"}
        }
        context_payload = {
            "industry": industry,
            "customer_id": customer_data.get("external_customer_id"),
            "predicted_churn_probability_pct": round(churn_prob * 100, 1),
            "risk_category": risk_category,
            "model_version": explanation.get("model_version_tag"),
            "explainer_type": explanation.get("explainer_type"),
            "dataset_baseline_stats": profile_stats or {},
            "customer_attributes": safe_profile,
            "factors_increasing_risk": top_risks,
            "factors_decreasing_risk": top_prot,
        }

        system_prompt = (
            f"You are ChurnGuard AI, an enterprise customer retention advisor specializing in the {industry} industry. "
            "Strictly ground every statement in the provided ML prediction, feature attributions, dataset baseline stats, and customer attributes. "
            "Rules: "
            "1. Never invent, alter, or recalculate churn probabilities or metrics. "
            "2. Never guarantee that any recommendation prevents churn. "
            "3. Never automatically grant or promise unauthorized discounts. "
            "4. Respond strictly as valid JSON with keys: "
            "risk_summary (string), risk_factors_explanation (string), recommendations (array of 3-5 concise industry-specific strings), "
            "suggested_message (string), follow_up_actions (array of 3 concise strings)."
        )

        resp = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            temperature=0.3,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(context_payload, default=str)},
            ],
        )
        parsed = json.loads(resp.choices[0].message.content or "{}")
        return {
            "generation_mode": "openai",
            "llm_model": settings.OPENAI_MODEL,
            "risk_summary": str(parsed.get("risk_summary", "")).strip() or "Summary unavailable.",
            "risk_factors_explanation": str(parsed.get("risk_factors_explanation", "")).strip(),
            "recommendations": [str(r) for r in parsed.get("recommendations", [])][:5] or ["Schedule a proactive account review."],
            "suggested_message": str(parsed.get("suggested_message", "")).strip(),
            "follow_up_actions": [str(a) for a in parsed.get("follow_up_actions", [])][:4] or ["Log outreach outcome in CRM."],
            "disclaimer": ADVISOR_DISCLAIMER,
        }
    except Exception as exc:
        logger.warning("OpenAI call failed, using deterministic fallback: %s", exc.__class__.__name__)
        fallback = _build_deterministic_advice(customer_data, churn_prob, risk_category, explanation, industry, profile_stats)
        fallback["disclaimer"] = (
            f"{ADVISOR_DISCLAIMER} Note: Generated via deterministic fallback because OpenAI failed ({exc.__class__.__name__})."
        )
        return fallback

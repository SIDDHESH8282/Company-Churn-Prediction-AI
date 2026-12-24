"""
Industry-specific synthetic dataset generators (clearly labeled synthetic, NEVER real data)
and public benchmark dataset catalog. Supports:
- telecom
- ecommerce
- saas
- banking
- streaming
- custom
"""
from datetime import datetime, timedelta
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from .data_engineering import generate_synthetic_telco_dataframe

PUBLIC_DATASET_CATALOG: List[Dict[str, Any]] = [
    {
        "key": "ibm_telco",
        "industry": "telecom",
        "name": "IBM Telco Customer Churn",
        "rows_approx": 7043,
        "url": "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
        "description": "Public telecommunications benchmark dataset (~7,043 records, binary Churn label).",
        "target_column": "Churn",
        "id_column": "customerID",
    },
]


def _make_monthly_dates(rng: np.random.Generator, n_rows: int, months_back: int = 12) -> List[str]:
    base = datetime(2025, 12, 1)
    offsets = rng.integers(0, months_back, size=n_rows)
    days = rng.integers(1, 28, size=n_rows)
    return [(base - timedelta(days=int(m) * 30 + int(d))).strftime("%Y-%m-%d") for m, d in zip(offsets, days)]


def generate_industry_synthetic_dataset(industry: str, n_rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    ind = industry.lower().strip()
    rng = np.random.default_rng(seed)

    if ind == "telecom":
        return generate_synthetic_telco_dataframe(n_rows=n_rows, seed=seed)

    if ind == "ecommerce":
        order_count = np.clip(rng.poisson(7, n_rows) + 1, 1, 50)
        days_since_last_order = np.clip(rng.exponential(38, n_rows).round().astype(int), 1, 365)
        avg_order_value = np.round(np.clip(rng.lognormal(4.1, 0.45, n_rows), 15, 650), 2)
        total_spend = np.round(order_count * avg_order_value, 2)
        return_rate = np.round(np.clip(rng.beta(1.5, 8.5, n_rows), 0, 0.8), 3)
        support_tickets = np.clip(rng.poisson(1.2, n_rows), 0, 12)
        discount_usage_pct = np.round(np.clip(rng.uniform(0, 85, n_rows), 0, 100), 1)
        loyalty_tier = rng.choice(["Bronze", "Silver", "Gold", "Platinum"], n_rows, p=[0.42, 0.30, 0.19, 0.09])
        preferred_device = rng.choice(["Mobile App", "Desktop Web", "Mobile Web"], n_rows, p=[0.48, 0.34, 0.18])
        email_opt_in = rng.choice(["Yes", "No"], n_rows, p=[0.62, 0.38])
        dates = _make_monthly_dates(rng, n_rows, 12)

        logit = -1.6 + 0.025 * days_since_last_order - 0.16 * order_count + 2.4 * return_rate + 0.32 * support_tickets
        logit += (loyalty_tier == "Bronze") * 0.55 + (loyalty_tier == "Platinum") * -0.95
        logit += (email_opt_in == "No") * 0.35 + (preferred_device == "Mobile Web") * 0.22
        logit += rng.normal(0, 0.35, n_rows)
        churn = np.where(rng.uniform(0, 1, n_rows) < 1 / (1 + np.exp(-logit)), "Yes", "No")

        return pd.DataFrame({
            "customer_id": [f"ECOM-SYN-{i+1:05d}" for i in range(n_rows)],
            "event_date": dates,
            "order_count": order_count,
            "days_since_last_order": days_since_last_order,
            "avg_order_value": avg_order_value,
            "total_spend": total_spend,
            "return_rate": return_rate,
            "support_tickets": support_tickets,
            "discount_usage_pct": discount_usage_pct,
            "loyalty_tier": loyalty_tier,
            "preferred_device": preferred_device,
            "email_opt_in": email_opt_in,
            "churn": churn,
        })

    if ind == "saas":
        tenure_months = np.clip(rng.integers(1, 49, n_rows), 1, 60)
        plan_tier = rng.choice(["Starter", "Growth", "Business", "Enterprise"], n_rows, p=[0.40, 0.32, 0.19, 0.09])
        billing_cycle = rng.choice(["Monthly", "Annual"], n_rows, p=[0.58, 0.42])
        mrr_map = {"Starter": 49, "Growth": 149, "Business": 399, "Enterprise": 999}
        mrr = np.round([mrr_map[p] * rng.uniform(0.85, 1.35) for p in plan_tier], 2)
        seats_used = np.clip([rng.integers(1, 6 if p == "Starter" else (20 if p == "Growth" else 60)) for p in plan_tier], 1, 100)
        login_freq = np.round(np.clip(rng.gamma(3.2, 2.2, n_rows), 0.2, 35), 1)
        feature_adoption_pct = np.round(np.clip(rng.beta(2.5, 2.2, n_rows) * 100, 5, 100), 1)
        nps_score = np.clip(rng.normal(6.6, 2.4, n_rows).round().astype(int), 0, 10)
        support_tickets_90d = np.clip(rng.poisson(1.8, n_rows), 0, 15)
        onboarding_completed = rng.choice(["Yes", "No"], n_rows, p=[0.74, 0.26])
        dates = _make_monthly_dates(rng, n_rows, 12)

        logit = 2.6 + (billing_cycle == "Monthly") * 1.15 + (onboarding_completed == "No") * 0.9
        logit += -0.04 * feature_adoption_pct - 0.18 * login_freq - 0.24 * nps_score + 0.36 * support_tickets_90d
        logit += (plan_tier == "Enterprise") * -0.65 - 0.03 * tenure_months + rng.normal(0, 0.35, n_rows)
        churn = np.where(rng.uniform(0, 1, n_rows) < 1 / (1 + np.exp(-logit)), "Yes", "No")

        return pd.DataFrame({
            "account_id": [f"SAAS-SYN-{i+1:05d}" for i in range(n_rows)],
            "event_date": dates,
            "tenure_months": tenure_months,
            "mrr": mrr,
            "seats_used": seats_used,
            "login_frequency_weekly": login_freq,
            "feature_adoption_pct": feature_adoption_pct,
            "nps_score": nps_score,
            "support_tickets_90d": support_tickets_90d,
            "plan_tier": plan_tier,
            "billing_cycle": billing_cycle,
            "onboarding_completed": onboarding_completed,
            "churn": churn,
        })

    if ind == "banking":
        credit_score = np.clip(rng.normal(655, 92, n_rows).round().astype(int), 350, 850)
        age = np.clip(rng.normal(39, 11, n_rows).round().astype(int), 18, 82)
        tenure_years = rng.integers(0, 11, n_rows)
        balance = np.round(np.where(rng.uniform(0, 1, n_rows) < 0.32, 0.0, np.clip(rng.normal(92000, 42000, n_rows), 1000, 260000)), 2)
        num_products = rng.choice([1, 2, 3, 4], n_rows, p=[0.48, 0.42, 0.07, 0.03])
        has_credit_card = rng.choice(["Yes", "No"], n_rows, p=[0.71, 0.29])
        is_active_member = rng.choice(["Yes", "No"], n_rows, p=[0.52, 0.48])
        estimated_salary = np.round(np.clip(rng.uniform(18000, 195000, n_rows), 15000, 250000), 2)
        geography = rng.choice(["North", "South", "East", "West"], n_rows, p=[0.30, 0.25, 0.25, 0.20])
        account_segment = rng.choice(["Retail", "Affluent", "Priority"], n_rows, p=[0.62, 0.27, 0.11])
        dates = _make_monthly_dates(rng, n_rows, 12)

        logit = -2.2 + 0.055 * (age - 36) + (is_active_member == "No") * 0.95 + (num_products >= 3) * 1.15
        logit += (num_products == 2) * -0.75 + (balance > 0) * 0.35 - 0.002 * (credit_score - 650)
        logit += (account_segment == "Priority") * -0.55 + rng.normal(0, 0.38, n_rows)
        exited = np.where(rng.uniform(0, 1, n_rows) < 1 / (1 + np.exp(-logit)), 1, 0)

        return pd.DataFrame({
            "customer_id": [f"BANK-SYN-{i+1:05d}" for i in range(n_rows)],
            "event_date": dates,
            "credit_score": credit_score,
            "age": age,
            "tenure_years": tenure_years,
            "balance": balance,
            "num_products": num_products,
            "has_credit_card": has_credit_card,
            "is_active_member": is_active_member,
            "estimated_salary": estimated_salary,
            "geography": geography,
            "account_segment": account_segment,
            "exited": exited,
        })

    if ind == "streaming":
        tenure_months = rng.integers(1, 61, n_rows)
        plan_tier = rng.choice(["Basic Ads", "Standard HD", "Premium 4K"], n_rows, p=[0.36, 0.42, 0.22])
        fee_map = {"Basic Ads": 7.99, "Standard HD": 15.49, "Premium 4K": 22.99}
        monthly_fee = np.array([fee_map[p] for p in plan_tier])
        watch_hours_weekly = np.round(np.clip(rng.gamma(2.5, 4.0, n_rows), 0.2, 48), 1)
        profiles_count = rng.choice([1, 2, 3, 4], n_rows, p=[0.35, 0.33, 0.19, 0.13])
        days_since_last_stream = np.clip(rng.exponential(11, n_rows).round().astype(int), 0, 90)
        buffering_complaints = np.clip(rng.poisson(0.7, n_rows), 0, 8)
        billing_cycle = rng.choice(["Monthly", "Annual"], n_rows, p=[0.72, 0.28])
        payment_method = rng.choice(["Credit Card", "Debit Card", "Digital Wallet", "Prepaid"], n_rows, p=[0.42, 0.25, 0.21, 0.12])
        device_type = rng.choice(["Smart TV", "Mobile", "Laptop", "Console"], n_rows, p=[0.40, 0.32, 0.18, 0.10])
        dates = _make_monthly_dates(rng, n_rows, 12)

        logit = -1.65 + 0.065 * days_since_last_stream - 0.11 * watch_hours_weekly + 0.42 * buffering_complaints
        logit += (billing_cycle == "Monthly") * 0.85 + (payment_method == "Prepaid") * 0.55
        logit += (plan_tier == "Premium 4K") * 0.28 - 0.025 * tenure_months - 0.2 * profiles_count
        logit += rng.normal(0, 0.35, n_rows)
        churn = np.where(rng.uniform(0, 1, n_rows) < 1 / (1 + np.exp(-logit)), "Yes", "No")

        return pd.DataFrame({
            "subscriber_id": [f"STRM-SYN-{i+1:05d}" for i in range(n_rows)],
            "event_date": dates,
            "tenure_months": tenure_months,
            "monthly_fee": monthly_fee,
            "watch_hours_weekly": watch_hours_weekly,
            "profiles_count": profiles_count,
            "days_since_last_stream": days_since_last_stream,
            "buffering_complaints": buffering_complaints,
            "plan_tier": plan_tier,
            "billing_cycle": billing_cycle,
            "payment_method": payment_method,
            "device_type": device_type,
            "churn": churn,
        })

    # Custom generic industry schema
    months_active = rng.integers(1, 49, n_rows)
    monthly_value = np.round(np.clip(rng.uniform(20, 450, n_rows), 10, 1000), 2)
    usage_score = np.round(np.clip(rng.beta(2.4, 2.0, n_rows) * 100, 1, 100), 1)
    tickets_opened = np.clip(rng.poisson(1.5, n_rows), 0, 12)
    satisfaction_score = np.clip(rng.normal(7.0, 2.1, n_rows).round().astype(int), 1, 10)
    tier = rng.choice(["Basic", "Standard", "Pro"], n_rows, p=[0.45, 0.35, 0.20])
    region = rng.choice(["North", "South", "East", "West"], n_rows)
    channel = rng.choice(["Direct", "Partner", "Web"], n_rows, p=[0.35, 0.25, 0.40])
    dates = _make_monthly_dates(rng, n_rows, 12)

    logit = 1.65 - 0.03 * usage_score - 0.25 * satisfaction_score + 0.35 * tickets_opened
    logit += (tier == "Basic") * 0.45 - 0.025 * months_active + rng.normal(0, 0.35, n_rows)
    churn = np.where(rng.uniform(0, 1, n_rows) < 1 / (1 + np.exp(-logit)), "Yes", "No")

    return pd.DataFrame({
        "record_id": [f"CUST-SYN-{i+1:05d}" for i in range(n_rows)],
        "event_date": dates,
        "months_active": months_active,
        "monthly_value": monthly_value,
        "usage_score": usage_score,
        "tickets_opened": tickets_opened,
        "satisfaction_score": satisfaction_score,
        "tier": tier,
        "region": region,
        "channel": channel,
        "churn": churn,
    })

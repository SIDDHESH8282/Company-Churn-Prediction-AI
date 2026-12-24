# 🛡️ ChurnGuard AI — Multi-Industry AutoML Customer Churn Prediction & Retention Platform

> **Bring any company's historical customer dataset. ChurnGuard AI automatically inspects it, cleans it, trains and compares multiple ML models, explains every prediction with SHAP, segments customers, simulates retention scenarios, answers business questions safely, and generates grounded retention strategies — no pre-trained model required.**

[![React](https://img.shields.io/badge/Frontend-React_18_+_TypeScript_+_Vite-61DAFB?logo=react&logoColor=white)](https://react.dev/)
[![Tailwind CSS](https://img.shields.io/badge/Styling-Tailwind_CSS-38B2AC?logo=tailwind-css&logoColor=white)](https://tailwindcss.com/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI_+_Python_3.10-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn_+_XGBoost-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP_/_Native_TreeSHAP-6366F1)](https://github.com/shap/shap)
[![OpenAI](https://img.shields.io/badge/GenAI-OpenAI_+_Deterministic_Fallback-412991?logo=openai&logoColor=white)](https://openai.com/)
[![Docker](https://img.shields.io/badge/Deployment-Docker_Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

---

## 📌 Table of Contents

1. [Executive Overview & Why ChurnGuard AI](#1-executive-overview--why-churnguard-ai)
2. [Built for ANY Company & ANY Industry](#2-built-for-any-company--any-industry)
3. [What We Built & How We Did It (Architecture)](#3-what-we-built--how-we-did-it-architecture)
4. [Deep Dive: The AI & Machine Learning Prospect](#4-deep-dive-the-ai--machine-learning-prospect)
5. [Real-World Benchmark Results (IBM Telco Dataset)](#5-real-world-benchmark-results-ibm-telco-dataset)
6. [Complete Section-by-Section Walkthrough with Screenshots](#6-complete-section-by-section-walkthrough-with-screenshots)
   - [6.1 Executive Overview Dashboard (Dark & Light Themes)](#61-executive-overview-dashboard)
   - [6.2 Customer Explorer](#62-customer-explorer)
   - [6.3 Customer Profile, SHAP Explainability & Retention Brief](#63-customer-profile-shap-explainability--retention-brief)
   - [6.4 Live Churn Prediction Engine (Single & Batch CSV)](#64-live-churn-prediction-engine)
   - [6.5 AI Retention Advisor](#65-ai-retention-advisor)
   - [6.6 K-Means Customer Segmentation](#66-k-means-customer-segmentation)
   - [6.7 Behavioral Analytics & Safe AI Assistant Chatbot](#67-behavioral-analytics--safe-ai-assistant-chatbot)
   - [6.8 What-If Scenario Simulator](#68-what-if-scenario-simulator)
   - [6.9 AutoML Model Performance & Versioning](#69-automl-model-performance--versioning)
   - [6.10 Universal Dataset Management & AutoML Wizard](#610-universal-dataset-management--automl-wizard)
   - [6.11 Multi-Industry Isolated Company Profile Switcher](#611-multi-industry-isolated-company-profile-switcher)
7. [Full Capabilities Matrix](#7-full-capabilities-matrix)
8. [REST API Reference](#8-rest-api-reference)
9. [Security, Data Isolation & Responsible AI](#9-security-data-isolation--responsible-ai)
10. [Automated Testing & Verification](#10-automated-testing--verification)
11. [Run Locally & Docker Deployment](#11-run-locally--docker-deployment)
12. [Project Structure](#12-project-structure)

---

## 1. Executive Overview & Why ChurnGuard AI

Acquiring a new customer is typically **5×–7× more expensive** than retaining an existing one. Yet most businesses struggle with two major bottlenecks:

1. **Reactive analytics instead of proactive intelligence** — dashboards only tell you *who already left*, not *who is about to leave next month* or *why*.
2. **High ML engineering barrier** — small and mid-size companies rarely have dedicated data science teams to clean datasets, handle class imbalance, prevent data leakage, compare algorithms, compute SHAP explanations, and turn probabilities into actionable outreach.

**ChurnGuard AI solves both problems in one unified platform.** It combines:
- A **Universal Multi-Industry AutoML Engine** (upload any historical customer CSV → ChurnGuard handles everything automatically)
- **Leak-free model training, validation & versioning** (Logistic Regression, Random Forest, XGBoost)
- **Explainable AI** (genuine SHAP / native XGBoost TreeSHAP attributions + transparent fallback disclosures)
- **Grounded Generative AI** (industry-specific retention recommendations & outreach drafts via OpenAI API with a deterministic rule-based fallback)
- **Interactive decision tools** (K-Means segmentation, What-If scenario simulator, safe read-only natural-language analytics assistant)
- **Strict multi-tenant company/product profile isolation**

In this repository, the public **IBM Telco Customer Churn dataset (7,043 real customer records)** is pre-loaded as the default demonstration workspace — **not as a limitation**. Any company can create its own isolated profile, upload its own dataset, and immediately unlock the exact same intelligence pipeline.

---

## 2. Built for ANY Company & ANY Industry

ChurnGuard AI is **NOT a telecom-only dashboard**. It is architected from the ground up as a **plug-and-play churn intelligence platform for any subscription, retail, financial, or B2B business**.

> **All a company needs to bring is its historical customer CSV.** Our AutoML engine automatically detects the schema, cleans the data, validates churn labels, trains the best model, saves it strictly under that company's isolated profile, and dynamically adapts the Prediction forms, What-If Simulator, Customer Profiles, Segmentation, Analytics, and AI Retention Advisor to match that industry.

| Supported Industry | Example Business Features (Auto-Detected) | Example Target Label | Tailored AI Retention Playbooks |
|---|---|---|---|
| **Telecommunications** | `tenure`, `Contract`, `MonthlyCharges`, `InternetService`, `TechSupport`, `PaymentMethod` | `Churn` (`Yes`/`No`) | Plan right-sizing, contract commitment incentives, reliability add-ons, autopay onboarding |
| **SaaS / B2B Software** | `mrr`, `seats_used`, `login_frequency_weekly`, `feature_adoption_pct`, `nps_score`, `billing_cycle` | `churn` | Feature adoption workshops, onboarding audits, CSM renewal outreach, annual stability review |
| **E-commerce / Retail** | `order_count`, `days_since_last_order`, `avg_order_value`, `return_rate`, `loyalty_tier`, `support_tickets` | `churn` | Personalized reorder nudges, return/fulfillment friction outreach, loyalty tier education |
| **Banking & Finance** | `credit_score`, `balance`, `num_products`, `is_active_member`, `estimated_salary`, `account_segment` | `exited` (`0`/`1`) | Relationship manager reviews, fee transparency check-ins, digital activation guidance |
| **Subscription & Streaming** | `watch_hours_weekly`, `days_since_last_stream`, `buffering_complaints`, `plan_tier`, `device_type` | `churn` | Personalized content curation, playback/QoS troubleshooting, tier fit reviews |
| **Custom Industry** | *Any numeric/categorical/boolean columns from your CSV* | *Any binary column* | Generic proactive outreach, top-SHAP-driver diagnosis, support ticket prioritization |

### How Profile Isolation Works
Each company or product line gets its own **Profile Workspace** (`profiles` table). Every database table — `datasets`, `customers`, `customer_segments`, `training_runs`, `model_versions`, `predictions`, and `retention_recommendations` — is strictly scoped by `profile_id` (passed via `X-Profile-Id` header or query parameter). Unrelated industries are **never mixed**, and attempting to access another profile's customer record returns HTTP `404`.

---

## 3. What We Built & How We Did It (Architecture)

We engineered ChurnGuard AI as a clean, maintainable, production-ready full-stack platform with zero unnecessary infrastructure bloat:

```mermaid
flowchart LR
    U[Company / Analyst] --> FE["React 18 + TypeScript + Vite<br/>Tailwind CSS + Recharts (10 Pages)"]
    FE -->|REST API + X-Profile-Id| API["FastAPI Backend<br/>Pydantic Validation & Routing"]

    subgraph Engine["ChurnGuard Core Engine"]
        INS["Universal CSV Inspector<br/>Types · Missingness · ID/Target/Time"]
        AML["Leak-Free AutoML Pipeline<br/>LogReg · Random Forest · XGBoost"]
        SHAP["Explainable AI<br/>Native TreeSHAP / SHAP / Proxy"]
        SEG["K-Means Segmentation<br/>Industry-Agnostic Clustering"]
        CHAT["Safe Analytics Assistant<br/>Parameterized Read-Only SQL"]
        LLM["AI Retention Advisor<br/>OpenAI JSON + Rule Fallback"]
    end

    API --> INS
    INS --> AML
    AML --> SHAP
    AML --> ART[("artifacts/models/<br/>Versioned .joblib Pipelines")]
    API --> SEG
    API --> CHAT
    API --> LLM
    SHAP --> LLM
    API --> DB[("SQLite (WAL Mode)<br/>7 Isolated Tables")]
    LLM -.->|When OPENAI_API_KEY set| OAI["OpenAI API<br/>(gpt-4o-mini)"]
```

### Technology Stack
- **Frontend**: React 18, TypeScript, Vite 6, Tailwind CSS 3, Recharts, Lucide React, React Router 7
- **Backend**: Python 3.10, FastAPI, Uvicorn, Pydantic v2
- **Database**: SQLite (WAL mode, foreign keys enabled, parameterized queries) with matching SQLAlchemy ORM models (`backend/app/models/db_models.py`) ready for PostgreSQL migration
- **Machine Learning**: Pandas, NumPy, Scikit-learn (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `KMeans`, `LogisticRegression`, `RandomForestClassifier`), XGBoost 3.1
- **Explainable AI**: Native XGBoost C++ exact TreeSHAP (`pred_contribs=True`), `shap` library (`TreeExplainer` / `LinearExplainer`), plus transparently disclosed coefficient/importance fallback
- **Generative AI**: OpenAI API structured JSON outputs (`response_format={"type": "json_object"}`) + deterministic industry-specific playbook fallback
- **Deployment**: Dockerfiles, Nginx reverse proxy, `docker-compose.yml`, `.env.example`

### How We Built It (Step-by-Step Engineering Decisions)
1. **Real Benchmark Grounding**: Ingested the public IBM Telco Customer Churn CSV (`7,043 rows × 21 cols`, `26.54% churn`), automatically handling the 11 blank `TotalCharges` rows via domain-aware imputation (`tenure × MonthlyCharges`) with zero manual intervention.
2. **Leak-Free ML Pipelines**: Every preprocessing step (`SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`) is encapsulated *inside* the `scikit-learn` `Pipeline` and fitted **strictly on the training fold** after a stratified `80/20` train/test split — completely preventing data leakage.
3. **Multi-Industry Upgrade Without Rewriting**: Built a non-destructive SQLite migration introducing `profiles` and adding `profile_id` across all tables so the original IBM Telco Demo workspace stayed 100% intact while unlocking unlimited isolated industry profiles.
4. **Schema-Driven Dynamic UI**: Saved each trained model's `input_schema` (column names, types, min/max, category options, defaults) right inside the `.joblib` artifact and database. That allows the **Churn Prediction** and **What-If Simulator** pages to automatically render SaaS fields for a SaaS company, Banking fields for a Bank, and Telecom fields for a Telco — with **zero hardcoded forms**.
5. **Graceful Reliability & Honesty**: Every external dependency (OpenAI API, public dataset download, `shap` wheel, timestamp trends) fails gracefully and transparently discloses its exact mode — the platform never fakes an LLM response, never invents churn labels, and never draws a fabricated time-series chart when real timestamps are absent.

---

## 4. Deep Dive: The AI & Machine Learning Prospect

ChurnGuard AI treats AI as an **end-to-end grounded intelligence stack** rather than a single black-box classifier or an ungrounded chatbot wrapper. Every layer has a strict, verifiable responsibility:

### 4.1 Automated Machine Learning (AutoML) — *No Data Science Team Needed*
When any company uploads a CSV, ChurnGuard automatically performs:
- **Semantic Schema Inspection**: Classifies every column as `numeric`, `categorical`, `boolean`, `datetime`, `identifier`, or `high_cardinality_text`; measures missingness % and uniqueness; flags constant or `>95%` missing columns for exclusion.
- **Role Auto-Detection & Human-in-the-Loop Override**: Automatically identifies probable customer ID (`customerID`, `account_id`, `subscriber_id`, etc.), binary churn target (`Churn`, `exited`, `attrition`, `canceled`, etc.), and event timestamp columns — while letting analysts override any role before training.
- **Supervised Readiness Gate**: Validates that at least `50` binary-labeled historical rows with both classes (`churned` and `retained`) exist. If labels are missing or collapsed to one class, **training is explicitly blocked** rather than fabricating labels.
- **Class Imbalance Mitigation**: Real churn datasets are almost always skewed (e.g., 15%–27% churn). ChurnGuard automatically applies `class_weight="balanced"` (Logistic Regression), `class_weight="balanced_subsample"` (Random Forest), and `scale_pos_weight = neg / pos` (XGBoost).
- **Multi-Algorithm Comparison & Champion Selection**:
  Instead of chasing misleading raw accuracy (a dumb model predicting "no churn" achieves 73.5% accuracy on IBM Telco while catching **zero** churners!), ChurnGuard evaluates **Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC, and full Confusion Matrix**, and selects the champion model using a churn-sensitive composite validation score:

  $$\text{Selection Score} = 0.45 \times \text{ROC-AUC} + 0.35 \times \text{F1} + 0.20 \times \text{Recall}$$

- **Actionable Risk Tiers** (configurable via `.env`):
  - 🟢 **Low Risk**: `0% – 29%`
  - 🟡 **Medium Risk**: `30% – 49%`
  - 🟠 **High Risk**: `50% – 74%`
  - 🔴 **Critical Risk**: `75% – 100%`

### 4.2 Explainable AI (XAI) — *Turning Probabilities Into Trust*
A business team will never act on "87% churn risk" without knowing **why**. ChurnGuard delivers both **local (per-customer)** and **global (dataset-wide)** explanations:
- **Exact Native TreeSHAP (XGBoost)**: Calls XGBoost's C++ exact Shapley additive explanation engine (`pred_contribs=True`) directly — producing true game-theoretic feature attributions with zero approximation (`explainer_type: shap_xgboost_native`, `is_fallback: false`).
- **SHAP Library Integration**: Supports `shap.TreeExplainer` and `shap.LinearExplainer` automatically when the `shap` package is installed.
- **Transparent Fallback Disclosure**: When a linear champion model runs without the external `shap` wheel installed, ChurnGuard uses standardized additive log-odds contributions (`linear_coefficient_proxy`) and displays an explicit yellow disclosure banner in the UI and API response.
- **Human-Readable Aggregation**: One-hot encoded dummy columns (e.g., `Contract_Month-to-month`, `Contract_Two year`) are cleanly aggregated back into intuitive business concepts (`Contract Type`) so non-technical executives can immediately read upward risk drivers (red) vs. protective factors (green).

*Sample native XGBoost TreeSHAP global drivers discovered on the IBM Telco dataset:*
1. **Contract Type** — `25.66%` relative impact
2. **Tenure (months)** — `14.12%`
3. **Monthly Charges ($)** — `7.70%`
4. **Online Security** — `7.49%`
5. **Payment Method** — `7.25%`

### 4.3 Grounded Generative AI — *From Prediction to Retention Action*
ChurnGuard uses a **strict separation of concerns** (critical for enterprise AI engineering):
- **ML Model** → calculates the *exact* churn probability (the LLM **never** invents or alters probabilities).
- **SHAP / Attribution Layer** → identifies *which* customer features drive risk up or down.
- **Generative AI (OpenAI `gpt-4o-mini` Structured JSON)** → translates grounded context (industry + actual customer profile + ML probability + SHAP drivers + workspace baseline churn rate) into:
  - Executive Risk Summary
  - Plain-English Explanation of Risk Factors
  - 3–5 Industry-Specific Retention Recommendations
  - Ready-to-Send Personalized Customer Outreach Message
  - Actionable CRM Follow-Up Checklist
- **Built-in Responsible AI Guardrails**:
  - Never guarantees that any recommendation prevents churn.
  - Never automatically grants or promises unauthorized discounts.
  - When `OPENAI_API_KEY` is unset (or unreachable), switches transparently to a **deterministic industry-specific playbook fallback** and explicitly labels `generation_mode: deterministic_fallback` so users always know the source of the output.

### 4.4 Safe Natural-Language Analytics Assistant (Text-to-Insights)
Unlike reckless "LLM executes raw SQL" demos that risk SQL injection or hallucinated KPIs, ChurnGuard's **Analytics Assistant** maps natural-language business questions to **predefined, parameterized, read-only SQLite aggregations** strictly scoped to the active company profile. It can answer:
- *"How many customers are at high or critical risk?"*
- *"What is the overall actual churn rate?"*
- *"Which contract type has the highest churn?"*
- *"Which customers have the highest predicted churn?"*
- *"What are the most important churn factors?"*
- *"Which customer segments need attention?"*
- *"How is the active ML model performing?"*

And it **always** distinguishes historical ground-truth churn from forward-looking predicted churn!

### 4.5 Unsupervised ML — Industry-Agnostic K-Means Segmentation
Combines supervised churn prediction with unsupervised **K-Means clustering** (`StandardScaler` + `SimpleImputer` + dynamic numeric feature selection). Every cluster automatically receives a descriptive persona name, size, average tenure/activity, average spend/value, actual churn rate (when labels exist), and average predicted churn probability — letting retention teams design **cohort-level campaigns** instead of only one-to-one calls.

### 4.6 Interactive What-If Scenario Simulation
Analysts can adjust any supported feature (e.g., move a customer from *Month-to-month* to *Two year*, adjust pricing, add support services, or change SaaS adoption/NPS) and run the counterfactual profile through the **exact live trained ML pipeline**. It shows **Original Probability vs. Scenario Probability vs. Delta**, explicitly labeled as a *hypothetical statistical correlation scenario, not a causal guarantee*.

### 4.7 Real-World Enterprise AI Expansion Roadmap
Because ChurnGuard separates data ingestion, model pipelines, explainability, and LLM advising cleanly, it can naturally extend to:
- **PostgreSQL + async Celery/RQ workers** for millions of customer rows
- **Automated drift monitoring** (PSI / feature distribution shift & scheduled retraining)
- **CRM & marketing automation webhooks** (HubSpot, Salesforce, Slack alerts for Critical-risk accounts)
- **Multi-user RBAC & SSO** per company workspace

---

## 5. Real-World Benchmark Results (IBM Telco Dataset)

Trained via `python scripts/bootstrap.py` on the real **IBM Telco Customer Churn** dataset (`7,043` records, stratified `80/20` split → `5,634` train / `1,409` held-out test, `26.54%` actual churn, `11` missing `TotalCharges` handled automatically) in **2.58 seconds**:

| Model Algorithm | ROC-AUC | F1-Score | Recall (Churners) | Precision | Accuracy | Selection Status |
|---|---:|---:|---:|---:|---:|---|
| **Logistic Regression** *(balanced)* | **0.8454** | **0.6350** | **0.8048** | 0.5244 | 0.7544 | 🏆 **Active Champion** |
| XGBoost Classifier *(scale_pos_weight)* | 0.8437 | 0.6173 | 0.7460 | — | 0.7544 | Trained & Versioned |
| Random Forest *(balanced_subsample)* | 0.8388 | 0.6221 | 0.7086 | — | **0.7715** | Trained & Versioned |

**Why Logistic Regression won over Random Forest even though Random Forest had higher raw accuracy (77.15% vs 75.44%):**
Because missing a churning customer is far costlier than calling a loyal one! Logistic Regression caught **80.48% of actual churners** (`TP = 301`, `FN = 73` on the 1,409-row test set) and achieved the highest **ROC-AUC (0.8454)** and **F1-score (0.6350)**.

**Live Scored Portfolio Distribution (7,043 IBM Telco Customers):**
- 🟢 **Low Risk (0–29%)**: `2,973` customers
- 🟡 **Medium Risk (30–49%)**: `1,165` customers
- 🟠 **High Risk (50–74%)**: `1,506` customers
- 🔴 **Critical Risk (75–100%)**: `1,399` customers

---

## 6. Complete Section-by-Section Walkthrough with Screenshots

> All screenshots below were captured live directly from the running **ChurnGuard AI** application connected to the real **IBM Telco Customer Churn** dataset (`7,043` records).

### 6.1 Executive Overview Dashboard

![Executive Overview Dashboard - Dark Theme](docs/screenshots/01_overview_dashboard.png)

**What this section shows & does:**
- **Real-time KPI Grid**: Total customers (`7,043`), historical actual churn rate (`26.54%` — `1,869` churned vs `5,174` retained), High-Risk (`1,506`), Critical-Risk (`1,399`), Average Monthly Charges (`$64.76`), and active Champion Model ROC-AUC (`0.8454`, F1 `0.635`, Recall `0.805`).
- **Honest Time-Series Notice**: Notice the info banner explaining that *IBM Telco has no timestamp column*, so ChurnGuard **refuses to fabricate a fake trend chart**. When a company uploads a CSV with real dates (like our timestamped SaaS/E-commerce/Banking datasets), a genuine monthly actual-vs-predicted line chart renders automatically here!
- **Interactive Analytics Grid**: Actual Historical Churn Donut, Predicted Risk Distribution Bar Chart, Churn Rate by Contract Type (Actual vs. Predicted), Churn Rate by Tenure Band, Top Global Churn Drivers, Highest-Risk Customer Watchlist (clickable straight into SHAP profiles), and K-Means Segment Risk Preview.
- **One-Click Executive Reports**: Export the active profile's complete summary as **CSV** or **JSON** directly from the top bar.

**Light Theme Support:**
![Executive Overview Dashboard - Light Theme](docs/screenshots/12_overview_light_theme.png)
Smooth, persistent Dark & Light enterprise themes inspired by Linear, Stripe, and Vercel.

---

### 6.2 Customer Explorer

![Customer Explorer](docs/screenshots/02_customer_explorer.png)

**What this section shows & does:**
- Paginated, server-side searchable, filterable, and sortable table across all `7,043` real customers (or any uploaded company dataset).
- Filter by **Risk Tier** (`Critical`, `High`, `Medium`, `Low`), **Contract Type**, or **Internet Service**; sort by **Predicted Risk**, **Monthly Charges**, **Tenure**, or **Customer ID**.
- Side-by-side comparison of **Historical Actual Outcome** vs. **Predicted Churn Probability Badge**.
- **CSV Export** respects active filters so retention teams can export only their Critical-risk list for outreach campaigns.

---

### 6.3 Customer Profile, SHAP Explainability & Retention Brief

![Customer Profile with SHAP Explanations and Retention Plan](docs/screenshots/03_customer_profile_shap.png)

**What this section shows & does (Real IBM Customer `5178-LMXOP`):**
- **93.1% Predicted Churn Probability (Critical Risk)** — and the historical ground-truth label confirms this customer **actually churned!**
- **Feature Attribution Chart**: Clearly visualizes upward risk drivers in **red** (`Tenure = 1 mo` `+1.759`, `Contract = Month-to-month` `+0.618`, `Internet Service = Fiber optic` `+0.415`, `Payment Method = Electronic check` `+0.228`, `Tech Support = No` `+0.217`, `Online Security = No` `+0.207`) vs. protective factors in **green** (`Total Charges` `-0.707`, `Phone Service = Yes` `-0.181`, `Monthly Charges` `-0.108`).
- **Transparent Explainer Disclosure**: Explicitly shows `linear_coefficient_proxy` fallback status when native `shap` wheel isn't used (whereas XGBoost models display exact `shap_xgboost_native`).
- **Grounded Retention Strategy & Outreach Draft**: One-click generation of an executive risk summary, prioritized recommendations, CRM follow-up checklist, and copyable personalized customer outreach email — with non-guarantee and no-auto-discount guardrails.
- **Full Account Attributes Grid**: Dynamically displays canonical telecom attributes or any custom industry's raw `extra_features`.

---

### 6.4 Live Churn Prediction Engine

![Churn Prediction Engine](docs/screenshots/04_churn_prediction.png)

**What this section shows & does:**
- **Single Record Scoring**: Schema-driven input form automatically built from the active profile's trained model `input_schema`. Enter a new prospect or customer (e.g., *4 mo tenure, Month-to-month, Fiber optic, Electronic check, $85.50/mo*) and instantly receive the **actual model probability (`84.6% · Critical`)** plus a live **feature contribution chart**.
- **Batch CSV Scoring Tab**: Upload any compatible CSV file to score hundreds or thousands of new records in bulk without altering your active training dataset, complete with downloadable industry CSV templates and risk-tier distribution summary.
- When you switch to a **SaaS**, **E-commerce**, **Banking**, or **Custom** profile, this entire form **automatically morphs** to show that company's exact features (e.g., `mrr`, `nps_score`, `seats_used` for SaaS).

---

### 6.5 AI Retention Advisor

![AI Retention Advisor](docs/screenshots/05_ai_retention_advisor.png)

**What this section shows & does:**
- Dedicated operational workspace showing the **Top 25 Prioritized At-Risk Customer Queue** ordered by predicted churn probability.
- Clicking any account loads (or regenerates) its tailored retention brief grounded strictly in ML probability, SHAP attributions, industry playbook, and workspace baseline churn rate.
- Includes one-click **Copy Draft** for outreach messages, **View SHAP Profile** deep link, and clear **Mode Badge** (`OpenAI gpt-4o-mini` vs `Deterministic Rule-Based Fallback`).

---

### 6.6 K-Means Customer Segmentation

![K-Means Customer Segmentation](docs/screenshots/06_customer_segmentation.png)

**What this section shows & does:**
- Runs **industry-agnostic K-Means clustering** (configurable `2` to `6` clusters via the **Re-run K-Means** control) and persists cluster assignments back to SQLite.
- On the real IBM Telco dataset, K-Means discovered 4 distinct, business-meaningful personas:
  - **At-Risk Early-Stage Premium-Spend** (`2,469` customers) — `18.6 mo` avg tenure, `$80.97/mo`, **47.8% actual churn / 67.5% predicted**
  - **Early-Stage Budget Subscribers** (`1,579` customers) — `10.0 mo` avg tenure, `$33.49/mo`, **27.6% actual churn / 45.7% predicted**
  - **Long-Tenure Premium-Spend Cohort** (`1,769` customers) — `61.1 mo` avg tenure, `$92.78/mo`, **12.7% actual churn / 25.1% predicted**
  - **Loyal Value-Tier Advocates** (`1,226` customers) — `47.4 mo` avg tenure, `$31.96/mo`, **2.5% actual churn / 5.8% predicted**
- Paired bar chart validates **Actual vs. Predicted Churn Rate** across every cluster.

---

### 6.7 Behavioral Analytics & Safe AI Assistant Chatbot

![Behavioral Analytics and Safe AI Assistant Chatbot](docs/screenshots/07_analytics_and_chat.png)

**What this section shows & does:**
- **Left Panel — AI Customer Analytics Assistant**: Natural-language Q&A backed exclusively by safe, parameterized, read-only SQLite aggregations (never arbitrary user SQL). Shows live exact answer for *"How many customers are at high or critical risk?"* (`1,399 Critical + 1,506 High = 2,905 / 41.2%`) with clickable follow-up chips and exact dataset provenance footer.
- **Right Panel — Deep Behavioral Breakdowns**: Churn Rate by **Internet Service** (showing *Fiber optic* accounts carry substantially higher churn than *DSL* or *No internet*) and Churn Rate by **Monthly Charges Band** (revealing price-sensitivity tiers from `$18–$36` up to `$90–$119`).

---

### 6.8 What-If Scenario Simulator

![What-If Scenario Simulator](docs/screenshots/08_what_if_simulator.png)

**What this section shows & does:**
- Select any customer baseline (here real customer `5178-LMXOP`, **93.1% Critical Risk**) and interactively simulate retention interventions — switching Contract Type from **Month-to-month → Two year** alone drops the model-estimated churn probability from **93.1% → 77.1% (`-16.0 pts`)**.
- Runs both profiles through the **exact live trained ML pipeline** and tracks every applied change.
- Explicitly displays the Responsible AI warning banner: *"Hypothetical model scenarios only — NOT causal guarantees."*
- Automatically adapts inputs to match **any company's** active AutoML model schema.

---

### 6.9 AutoML Model Performance & Versioning

![AutoML Model Performance and Versioning](docs/screenshots/09_model_performance.png)

**What this section shows & does:**
- Displays the active **Champion Model** (`Logistic Regression`, `logistic_regression_20261224_144508`), selection criterion (`0.45*ROC-AUC + 0.35*F1 + 0.20*Recall`), and all 5 key metrics (**ROC-AUC 0.8454**, **F1 0.6350**, **Recall 0.8048**, **Precision 0.5244**, **Accuracy 0.7544**).
- **Algorithm Validation Comparison Chart**: Side-by-side ROC-AUC, F1, Recall, and Precision across Logistic Regression, Random Forest, and XGBoost on the `1,409` held-out test records.
- **Confusion Matrix (Active Model)**: Exact counts (`TN = 762`, `FP = 273`, `FN = 73`, `TP = 301`) proving the model captures **301 of 374** actual churners (`80.5%` recall)!
- **Global Feature Importance Chart**: Top aggregated churn drivers ranked by relative impact share.
- One-click **Retrain All Models** button creates new versioned `.joblib` artifacts without losing historical runs.

---

### 6.10 Universal Dataset Management & AutoML Wizard

![Universal Dataset Management and AutoML Wizard](docs/screenshots/10_datasets_automl.png)

**What this section shows & does:**
- **Bring Your Own CSV**: Any company uploads its historical CSV file (up to 20 MB). ChurnGuard immediately calls `POST /api/datasets/inspect` to auto-detect column types, missing %, duplicates, probable **Churn Target**, **Customer ID**, and **Timestamp** columns, shows an interactive column-exclusion & role-mapping table, and validates whether enough labeled rows exist before training.
- **One-Click Industry Synthetic Demo**: Generate clearly labeled synthetic datasets (with real monthly timestamps for trend charts!) for **Telecommunications, E-commerce, SaaS, Banking & Finance, Subscription & Streaming, or Custom Industry** and automatically run AutoML training in seconds.
- **Industry CSV Templates**: Download ready-to-fill CSV templates matched to each industry schema.
- **Dataset Provenance Registry**: Clearly tags every dataset as **Real Data** vs **Synthetic**, shows target/ID mapping, row counts, churn rates, and allows one-click switching within the active profile.

---

### 6.11 Multi-Industry Isolated Company Profile Switcher

![Multi-Industry Company Profile Creation Modal](docs/screenshots/11_multi_industry_profile_modal.png)

**What this section shows & does:**
- Create unlimited isolated **Company / Product Profiles** (e.g., *Acme SaaS Cloud*, *ShopFlow Retail*, *Nova Bank Retail*, *StreamBox Plus*) directly from the sidebar or header.
- Each profile maintains **completely separate** datasets, preprocessing configs, trained AutoML models, customer lists, predictions, segments, retention briefs, and downloadable reports — making ChurnGuard AI ideal both for **SaaS multi-tenant deployment** and for **agencies/enterprises monitoring multiple products**.

---

## 7. Full Capabilities Matrix

| Capability | Status | Details |
|---|:---:|---|
| Multi-industry isolated profiles (6 industries) | ✅ | Telecom, E-commerce, SaaS, Banking, Streaming, Custom |
| Real IBM Telco benchmark pre-loaded (7,043 rows) | ✅ | 26.54% actual churn, 11 blank `TotalCharges` cleaned |
| Universal CSV auto-inspection & role mapping | ✅ | Types, missing %, ID/target/timestamp detection, preview |
| Strict supervised label quality validation | ✅ | Blocks training on unlabeled/single-class CSVs; never invents labels |
| Leak-free AutoML (LogReg, Random Forest, XGBoost) | ✅ | Stratified split, `Pipeline` preprocessing, class weighting |
| Composite churn-focused champion selection | ✅ | `0.45*ROC-AUC + 0.35*F1 + 0.20*Recall` |
| Versioned per-profile `.joblib` artifacts | ✅ | Includes dynamic `input_schema` for UI adaptation |
| Genuine SHAP / native XGBoost TreeSHAP | ✅ | `pred_contribs=True` + `shap` support + disclosed fallback |
| Grounded Generative AI Retention Advisor | ✅ | OpenAI structured JSON + deterministic industry fallback |
| Safe read-only Analytics Assistant chatbot | ✅ | Parameterized ORM/SQL queries only; zero raw user SQL |
| Industry-agnostic K-Means segmentation | ✅ | Configurable 2–6 clusters with auto-generated personas |
| Dynamic What-If scenario simulator | ✅ | Live counterfactual scoring with non-causal disclaimer |
| Genuine timestamp-only churn trend charts | ✅ | Rendered ONLY when real date/timestamp column exists |
| Single & Batch CSV scoring | ✅ | Schema-driven form + bulk CSV scoring endpoint |
| Downloadable Executive Reports & CSV Exports | ✅ | `GET /api/reports/export?format=csv|json` + filtered customer CSV |
| Dark & Light enterprise UI themes | ✅ | Responsive sidebar, 10 pages, loading/empty/error states |
| Docker & Docker Compose deployment config | ✅ | Multi-stage frontend build + Nginx proxy + FastAPI container |

---

## 8. REST API Reference

Interactive Swagger docs are automatically available at `http://localhost:8000/docs`. All profile-scoped routes accept `?profile_id=<id>` or header `X-Profile-Id: <id>` (defaulting to the default IBM Telco Demo profile for backward compatibility).

| Category | Method & Endpoint | Description |
|---|---|---|
| **Health** | `GET /api/health` | Status, active profile, dataset, model, XGBoost/SHAP/OpenAI flags |
| **Profiles** | `GET /api/profiles` · `POST /api/profiles` · `DELETE /api/profiles/{id}` | Manage isolated company/product workspaces |
| **Dashboard** | `GET /api/dashboard/summary` | Live KPIs, risk tiers, distributions, drivers, genuine trends |
| **Customers** | `GET /api/customers` · `GET /api/customers/{id}` · `GET /api/customers/export` | Search, filter, sort, paginate, inspect & export CSV |
| **Explainability** | `GET /api/customers/{id}/explanation` | Local SHAP / attribution breakdown with disclosure |
| **Retention AI** | `POST /api/customers/{id}/retention-advice` | Grounded OpenAI or deterministic industry retention plan |
| **Prediction** | `POST /api/predict` · `POST /api/predict/explanation` · `POST /api/predict/batch` · `POST /api/predict/batch-csv` | Single, explained, JSON batch, and CSV batch scoring |
| **Simulator** | `POST /api/simulator/predict` | Hypothetical what-if counterfactual prediction |
| **Analytics Chat** | `POST /api/chat` | Safe read-only natural-language business insights |
| **Segmentation** | `GET /api/segments` · `POST /api/segments/recompute` | K-Means clusters & recomputation |
| **AutoML** | `POST /api/models/train` · `GET /api/models` · `GET /api/models/metrics` | Train, compare, version & inspect models + confusion matrices |
| **Datasets** | `POST /api/datasets/inspect` · `POST /api/datasets/upload` · `GET /api/datasets` · `POST /api/datasets/{id}/activate` · `POST /api/datasets/generate-synthetic` · `GET /api/datasets/template` · `GET /api/datasets/public-catalog` · `POST /api/datasets/download-public` | Universal CSV inspection, ingestion, templates & synthetic cohorts |
| **Reports** | `GET /api/reports/export?format=csv\|json` | Downloadable executive report per profile |

---

## 9. Security, Data Isolation & Responsible AI

- **No Hardcoded Secrets**: `.env` is excluded via `.gitignore`; `.env.example` documents all variables.
- **Strict Multi-Profile Isolation**: All SQL queries filter explicitly by `profile_id`; cross-profile reads return `404`.
- **Upload Hardening**: File extension validation (`.csv` only), `MAX_UPLOAD_SIZE_MB=20` cap, safe parsing, empty/malformed CSV rejection.
- **Zero SQL Injection / Arbitrary SQL**: Both the repository and Analytics Assistant use parameterized SQLite queries exclusively.
- **Responsible AI Guardrails**:
  - Probabilities come strictly from validated ML models — never from an LLM.
  - Synthetic datasets are unmistakably labeled `is_synthetic=True` and badged **Synthetic Data** in the UI.
  - Unlabeled CSVs cannot trigger fake supervised training.
  - Fallback explainers and fallback retention advice are explicitly disclosed.
  - What-If results are clearly labeled as hypothetical correlations, not causal guarantees.
  - Retention recommendations never guarantee churn prevention or auto-grant unauthorized discounts.

---

## 10. Automated Testing & Verification

Two automated test suites are included and verified passing (`14 / 14`):

```powershell
# Regression suite (10/10 passed — IBM Telco Demo compatibility)
python backend/tests/test_api.py

# Multi-Industry AutoML & Isolation suite (4/4 passed)
python backend/tests/test_automl_and_isolation.py
```

Verified behaviors:
- Default IBM Telco profile preserved (`7,043` rows, `ROC-AUC = 0.8454`, `has_churn_trend = False`)
- Unlabeled CSV cleanly blocked from supervised AutoML training
- Isolated **SaaS** profile: synthetic generation (24.8% churn), 3-model AutoML, genuine timestamp trend chart (`has_churn_trend = True`), dynamic schema (`mrr`, `nps_score`), cross-profile `404` isolation, SaaS-tailored retention advice, and CSV/JSON executive report exports
- Isolated **Banking** profile: automatic detection of non-standard `exited` target label + 3-model AutoML comparison
- Frontend production build verified: `tsc -b && vite build` (`2,019` modules transformed cleanly)

---

## 11. Run Locally & Docker Deployment

### Local Development

```powershell
# 1. Clone repository
git clone https://github.com/SIDDHESH8282/Company-Churn-Prediction-AI.git
cd Company-Churn-Prediction-AI

# 2. Configure environment (optional — add OPENAI_API_KEY for live GPT advice)
Copy-Item .env.example .env

# 3. Install Python dependencies & bootstrap IBM Telco benchmark
pip install -r backend/requirements.txt
python scripts/bootstrap.py

# 4. Start FastAPI Backend (Terminal 1)
python -m uvicorn app.main:app --app-dir backend --reload --port 8000

# 5. Start React Frontend (Terminal 2)
cd frontend
npm install
npm run dev
```
- **Dashboard**: http://127.0.0.1:5173
- **API Docs**: http://127.0.0.1:8000/docs

### Docker Compose Deployment

```bash
docker compose up --build
```
- **Frontend (Nginx)**: http://localhost:3000
- **Backend API**: http://localhost:8000/api/health

> *Note*: If `sqlalchemy`, `shap`, or `openai` cannot be downloaded in an offline/restricted environment, the app runs out-of-the-box using its built-in parameterized `sqlite3` repository, native XGBoost TreeSHAP / disclosed linear proxy fallback, and deterministic industry-specific retention advisor fallback.

---

## 12. Project Structure

```text
Company-Churn-Prediction-AI/
├── backend/
│   ├── app/
│   │   ├── api/routes.py                  # Profile-isolated FastAPI REST API
│   │   ├── ai/retention_advisor.py        # Industry-aware OpenAI JSON + rule fallback
│   │   ├── core/config.py                 # Env settings & configurable risk thresholds
│   │   ├── core/logging_config.py         # Structured logging
│   │   ├── database/
│   │   │   ├── sqlite_repo.py             # Parameterized SQLite repo + migration
│   │   │   └── session.py                 # SQLAlchemy engine (PostgreSQL-ready)
│   │   ├── ml/
│   │   │   ├── automl.py                  # Universal CSV inspector, AutoML & TreeSHAP
│   │   │   └── engine.py                  # Original telecom ML engine (preserved)
│   │   ├── models/db_models.py            # SQLAlchemy ORM schema documentation
│   │   ├── schemas/api_schemas.py         # Pydantic v2 schemas
│   │   ├── services/
│   │   │   ├── chat_assistant.py          # Safe read-only analytics assistant
│   │   │   ├── data_engineering.py        # Validation, aliases & IBM Telco helpers
│   │   │   ├── industry_datasets.py       # 6-industry synthetic generators & catalog
│   │   │   ├── pipeline_service.py        # Ingestion, AutoML training & bootstrap
│   │   │   └── segmentation.py            # Industry-agnostic K-Means clustering
│   │   └── main.py                        # FastAPI app factory & lifespan bootstrap
│   ├── tests/
│   │   ├── test_api.py                    # 10 regression API tests
│   │   └── test_automl_and_isolation.py   # 4 multi-industry AutoML & isolation tests
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/UI.tsx              # Reusable KPI cards, badges, markdown, states
│   │   ├── context/ProfileContext.tsx     # Global company/product profile switcher state
│   │   ├── layouts/DashboardLayout.tsx    # Sidebar, profile modal, theme toggle
│   │   ├── pages/                         # All 10 enterprise dashboard pages
│   │   ├── services/api.ts                # Typed API client with X-Profile-Id header
│   │   └── types/index.ts                 # Full TypeScript interfaces
│   ├── Dockerfile
│   ├── nginx.conf
│   └── package.json
├── data/
│   └── raw/WA_Fn-UseC_-Telco-Customer-Churn.csv  # Real IBM Telco benchmark (7,043 rows)
├── docs/screenshots/                      # All 12 live application screenshots
├── scripts/
│   ├── bootstrap.py                       # Standalone DB & model bootstrap CLI
│   └── capture_screenshots.py             # Automated headless Chrome CDP screenshot script
├── docker-compose.yml
├── .env.example
├── .gitignore
├── DEVELOPMENT_PROGRESS.md
└── README.md
```

---

## 📄 Dataset Attribution & License

- **IBM Telco Customer Churn Dataset**: Public sample benchmark dataset sourced from IBM (`IBM/telco-customer-churn-on-icp4d`), included strictly for educational and demonstration purposes.
- **Synthetic Datasets**: Generated programmatically per industry for testing and demos; never presented as real customer data.
- Built by **Siddhesh** — [SIDDHESH8282/Company-Churn-Prediction-AI](https://github.com/SIDDHESH8282/Company-Churn-Prediction-AI)

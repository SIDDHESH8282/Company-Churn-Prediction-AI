# ChurnGuard AI — Development Progress

## Execution Log

- [x] **Step 1: Environment Inspection & Scaffolding**
  - Python 3.10.0, Node v24.11.1, npm 11.6.2 verified
  - Preinstalled: FastAPI, Uvicorn, Pydantic, Pandas, NumPy, Scikit-learn, XGBoost 3.1.1, Joblib, SciPy
  - Project directory structure created
- [x] **Step 2: Real Dataset & Frontend Dependencies**
  - Downloaded real **IBM Telco Customer Churn** dataset (`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`, 7,043 rows × 21 cols, 26.54% churn)
  - Installed React + Vite + TypeScript + Tailwind CSS + Recharts + Lucide React (0 vulnerabilities)
  - Built zero-dependency parameterized `sqlite3` persistence repository (`backend/app/database/sqlite_repo.py`) matching the SQLAlchemy schema (`backend/app/models/db_models.py`) after PyPI CDN TLS timeouts prevented downloading `sqlalchemy`/`shap`/`openai`/`pytest`
- [x] **Step 3: Backend Architecture, Database & ML Engine**
  - 7 persistent SQLite tables with foreign keys & WAL mode
  - Data engineering pipeline: CSV validation, alias auto-detection, custom JSON mapping, deduplication, missing-value handling (11 missing `TotalCharges` fixed), synthetic cohort generator, downloadable CSV template
  - Leak-free ML engine: Logistic Regression, Random Forest, XGBoost trained & compared; champion selected via `0.45*ROC-AUC + 0.35*F1 + 0.20*Recall`
  - Native XGBoost exact TreeSHAP (`pred_contribs=True`) + disclosed fallback for linear/RF models when `shap` wheel is absent
  - Generative AI Retention Advisor: OpenAI structured JSON + transparent deterministic rule-based fallback
  - Safe read-only Analytics Assistant chatbot (parameterized SQL only)
  - K-Means customer segmentation & What-If simulator
- [x] **Step 4: Bootstrap Ingestion & ML Training (2.58s)**
  - Ingested 7,043 real IBM Telco records (`actual_churn_rate`: 26.54%)
  - Logistic Regression: ROC-AUC=0.8454, F1=0.6350, Recall=0.8048, Acc=0.7544 (**Active Champion**)
  - Random Forest: ROC-AUC=0.8388, F1=0.6221, Recall=0.7086, Acc=0.7715
  - XGBoost Classifier: ROC-AUC=0.8437, F1=0.6173, Recall=0.7460, Acc=0.7544
  - Scored all 7,043 customers & generated 4 K-Means segments
- [x] **Step 5: Enterprise React SaaS Frontend (10 Pages)**
  - Built all 10 pages with Light/Dark theme, Recharts charts, responsive sidebar, loading/empty/error states
  - Production build verified (`tsc -b && vite build` passed in 6.37s)
- [x] **Step 6: Automated Testing**
  - `python backend/tests/test_api.py`: **10/10 tests passed in 1.042s**
  - Fixed `page_size` validation bug in test script (`page_size=5` instead of `1`)
  - Cleaned up temporary test datasets from SQLite
- [x] **Step 7: Docker Configuration & Documentation**
  - Created `backend/Dockerfile`, `frontend/Dockerfile`, `frontend/nginx.conf`, `docker-compose.yml`, `.env.example`, `.gitignore`, `README.md`
  - Docker CLI not installed locally, so container build was not executed locally

## Multi-Industry AutoML Upgrade (Completed)

- [x] **Multi-Industry Company/Product Profiles (`profiles` table + safe non-destructive migration)**
  - Supports Telecommunications, E-commerce, SaaS, Banking and Finance, Subscription and Streaming, and Custom Industry
  - Default **IBM Telco Demo** profile (`id=1`, 7,043 rows) preserved intact with zero data loss
  - Strict `profile_id` / `X-Profile-Id` isolation across datasets, customers, segments, training runs, models, predictions, recommendations, analytics, and downloadable reports
- [x] **Universal AutoML Engine (`backend/app/ml/automl.py`)**
  - Automatic CSV inspection (`POST /api/datasets/inspect`): types, missingness, duplicates, auto-detected ID/target/timestamp columns, 8-row preview, and supervised label readiness checks
  - Blocks training cleanly when historical binary churn labels are missing or insufficient (never fabricates labels)
  - Trains Logistic Regression, Random Forest, and XGBoost on ANY industry CSV schema using leak-free stratified splits & `Pipeline` preprocessing with class imbalance weighting
  - Saves versioned per-profile `.joblib` artifacts with dynamic `input_schema`
  - Computes native XGBoost exact TreeSHAP (`pred_contribs=True`) or `shap` library when installed, with disclosed fallback (`linear_coefficient_proxy` / `weighted_feature_importance_fallback`)
- [x] **Industry-Specific Synthetic Generators & Public Catalog (`backend/app/services/industry_datasets.py`)**
  - Realistic synthetic cohorts with genuine timestamps for all 6 industries (clearly labeled `is_synthetic=True`)
  - Verified churn rates: Telecom 33.8%, E-commerce 32.5%, SaaS 24.8%, Banking 20.5%, Streaming 15.1%, Custom 18.0%
  - Public dataset catalog download endpoint (`GET /api/datasets/public-catalog`, `POST /api/datasets/download-public`) with graceful offline error handling
- [x] **Industry-Aware Retention Advisor & Executive Reports**
  - Tailored playbooks per industry + OpenAI structured JSON support grounded strictly in ML probability, SHAP attributions, and profile baseline stats
  - Downloadable executive reports (`GET /api/reports/export?format=csv|json`)
  - Genuine timestamp-based churn trends shown ONLY when real timestamps exist (`has_churn_trend=False` for IBM Telco)
- [x] **Upgraded React Frontend**
  - Sidebar Company/Product Profile Switcher + Create Isolated Profile modal (`ProfileContext.tsx`, `DashboardLayout.tsx`)
  - Universal Dataset Preview & AutoML Wizard (`DatasetsPage.tsx`)
  - Schema-driven dynamic forms in `PredictPage.tsx` and `SimulatorPage.tsx`
  - Dynamic attributes display in `CustomerProfilePage.tsx`
  - Genuine churn trend chart + CSV/JSON report export buttons in `OverviewPage.tsx`
  - Production build verified (`tsc -b && vite build` passed, 2,019 modules in 9.04s)
- [x] **Verification**
  - `python backend/tests/test_api.py`: **10/10 passed**
  - `python backend/tests/test_automl_and_isolation.py`: **4/4 passed** (default IBM profile preserved, unlabeled CSV blocked, SaaS full AutoML + dynamic predict + genuine trend + strict 404 cross-profile isolation + reports, Banking `exited` auto-detection + 3-model AutoML)
  - Live servers running outside sandbox: `http://127.0.0.1:5173` and `http://127.0.0.1:8000`

"""
Parameterized SQLite repository backing all ChurnGuard AI tables with strict
company/product profile isolation. Uses Python stdlib sqlite3 with WAL mode
and foreign keys. Includes safe non-destructive migration for existing DBs.
"""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from ..core.config import settings

DB_PATH: Path = settings.DATA_DIR / "churnguard.db"

INDUSTRIES = {
    "telecom": "Telecommunications",
    "ecommerce": "E-commerce",
    "saas": "SaaS",
    "banking": "Banking and Finance",
    "streaming": "Subscription and Streaming",
    "custom": "Custom Industry",
}


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_conn() -> sqlite3.Connection:
    settings.ensure_directories()
    db_file = DB_PATH
    url = settings.DATABASE_URL
    if url.startswith("sqlite:///"):
        raw_path = url[len("sqlite:///"):]
        if raw_path and raw_path != ":memory:":
            db_file = Path(raw_path)
            db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_file), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _add_column_if_missing(conn: sqlite3.Connection, table: str, col_def: str) -> None:
    col_name = col_def.split()[0]
    if col_name not in _table_columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_def}")


def init_schema() -> None:
    conn = get_conn()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                industry TEXT NOT NULL DEFAULT 'telecom',
                description TEXT,
                target_column TEXT,
                id_column TEXT,
                timestamp_column TEXT,
                is_default INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER REFERENCES profiles(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                filename TEXT,
                file_path TEXT,
                domain TEXT NOT NULL DEFAULT 'telecom',
                source_type TEXT NOT NULL,
                source_description TEXT,
                is_synthetic INTEGER NOT NULL DEFAULT 0,
                is_active INTEGER NOT NULL DEFAULT 0,
                row_count INTEGER NOT NULL DEFAULT 0,
                column_count INTEGER NOT NULL DEFAULT 0,
                duplicates_removed INTEGER NOT NULL DEFAULT 0,
                missing_values_handled INTEGER NOT NULL DEFAULT 0,
                has_churn_labels INTEGER NOT NULL DEFAULT 1,
                actual_churn_rate REAL,
                target_column TEXT,
                id_column TEXT,
                timestamp_column TEXT,
                has_timestamps INTEGER NOT NULL DEFAULT 0,
                column_mapping TEXT,
                validation_summary TEXT,
                schema_profile TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS customer_segments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER REFERENCES profiles(id) ON DELETE CASCADE,
                dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
                cluster_index INTEGER NOT NULL,
                name TEXT NOT NULL,
                description TEXT NOT NULL,
                customer_count INTEGER NOT NULL DEFAULT 0,
                avg_tenure REAL NOT NULL DEFAULT 0.0,
                avg_monthly_charges REAL NOT NULL DEFAULT 0.0,
                actual_churn_rate REAL,
                avg_predicted_churn_prob REAL,
                dominant_contract TEXT,
                dominant_internet TEXT,
                summary_metrics TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS customers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER REFERENCES profiles(id) ON DELETE CASCADE,
                dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
                external_customer_id TEXT NOT NULL,
                is_synthetic INTEGER NOT NULL DEFAULT 0,
                gender TEXT,
                senior_citizen INTEGER,
                partner TEXT,
                dependents TEXT,
                tenure REAL,
                phone_service TEXT,
                multiple_lines TEXT,
                internet_service TEXT,
                online_security TEXT,
                online_backup TEXT,
                device_protection TEXT,
                tech_support TEXT,
                streaming_tv TEXT,
                streaming_movies TEXT,
                contract TEXT,
                paperless_billing TEXT,
                payment_method TEXT,
                monthly_charges REAL,
                total_charges REAL,
                actual_churn INTEGER,
                event_timestamp TEXT,
                predicted_churn_prob REAL,
                predicted_risk_category TEXT,
                segment_id INTEGER REFERENCES customer_segments(id) ON DELETE SET NULL,
                extra_features TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(dataset_id, external_customer_id)
            );

            CREATE TABLE IF NOT EXISTS training_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER REFERENCES profiles(id) ON DELETE CASCADE,
                dataset_id INTEGER REFERENCES datasets(id) ON DELETE SET NULL,
                status TEXT NOT NULL DEFAULT 'completed',
                selection_metric TEXT NOT NULL DEFAULT '0.45*ROC-AUC + 0.35*F1 + 0.20*Recall',
                selected_algorithm TEXT,
                selected_version_tag TEXT,
                train_rows INTEGER NOT NULL DEFAULT 0,
                test_rows INTEGER NOT NULL DEFAULT 0,
                test_size REAL NOT NULL DEFAULT 0.2,
                random_state INTEGER NOT NULL DEFAULT 42,
                is_synthetic_data INTEGER NOT NULL DEFAULT 0,
                comparison_metrics TEXT,
                error_message TEXT,
                duration_seconds REAL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER REFERENCES profiles(id) ON DELETE CASCADE,
                version_tag TEXT UNIQUE NOT NULL,
                algorithm TEXT NOT NULL,
                display_name TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 0,
                artifact_path TEXT NOT NULL,
                training_run_id INTEGER REFERENCES training_runs(id) ON DELETE SET NULL,
                dataset_id INTEGER REFERENCES datasets(id) ON DELETE SET NULL,
                accuracy REAL NOT NULL,
                precision REAL NOT NULL,
                recall REAL NOT NULL,
                f1_score REAL NOT NULL,
                roc_auc REAL NOT NULL,
                pr_auc REAL,
                confusion_matrix TEXT NOT NULL,
                classification_threshold REAL NOT NULL DEFAULT 0.5,
                feature_names TEXT,
                input_schema TEXT,
                global_importance TEXT,
                explainer_type TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER REFERENCES profiles(id) ON DELETE CASCADE,
                customer_id INTEGER REFERENCES customers(id) ON DELETE CASCADE,
                external_customer_id TEXT,
                model_version_id INTEGER REFERENCES model_versions(id) ON DELETE SET NULL,
                model_version_tag TEXT NOT NULL,
                churn_probability REAL NOT NULL,
                predicted_label INTEGER NOT NULL,
                risk_category TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'single',
                input_payload TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS retention_recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER REFERENCES profiles(id) ON DELETE CASCADE,
                customer_id INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
                model_version_tag TEXT,
                churn_probability REAL NOT NULL,
                risk_category TEXT NOT NULL,
                generation_mode TEXT NOT NULL,
                llm_model TEXT,
                risk_summary TEXT NOT NULL,
                risk_factors_explanation TEXT NOT NULL,
                recommendations TEXT NOT NULL,
                suggested_message TEXT NOT NULL,
                follow_up_actions TEXT NOT NULL,
                disclaimer TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

        # Safe non-destructive migrations for pre-upgrade DBs
        _add_column_if_missing(conn, "datasets", "profile_id INTEGER REFERENCES profiles(id) ON DELETE CASCADE")
        _add_column_if_missing(conn, "datasets", "file_path TEXT")
        _add_column_if_missing(conn, "datasets", "target_column TEXT")
        _add_column_if_missing(conn, "datasets", "id_column TEXT")
        _add_column_if_missing(conn, "datasets", "timestamp_column TEXT")
        _add_column_if_missing(conn, "datasets", "has_timestamps INTEGER NOT NULL DEFAULT 0")
        _add_column_if_missing(conn, "datasets", "schema_profile TEXT")

        _add_column_if_missing(conn, "customer_segments", "profile_id INTEGER REFERENCES profiles(id) ON DELETE CASCADE")
        _add_column_if_missing(conn, "customer_segments", "summary_metrics TEXT")

        _add_column_if_missing(conn, "customers", "profile_id INTEGER REFERENCES profiles(id) ON DELETE CASCADE")
        _add_column_if_missing(conn, "customers", "event_timestamp TEXT")

        _add_column_if_missing(conn, "training_runs", "profile_id INTEGER REFERENCES profiles(id) ON DELETE CASCADE")
        _add_column_if_missing(conn, "model_versions", "profile_id INTEGER REFERENCES profiles(id) ON DELETE CASCADE")
        _add_column_if_missing(conn, "model_versions", "input_schema TEXT")
        _add_column_if_missing(conn, "predictions", "profile_id INTEGER REFERENCES profiles(id) ON DELETE CASCADE")
        _add_column_if_missing(conn, "retention_recommendations", "profile_id INTEGER REFERENCES profiles(id) ON DELETE CASCADE")

        # Indexes
        conn.executescript(
            """
            CREATE INDEX IF NOT EXISTS ix_customers_ds_prob ON customers(dataset_id, predicted_churn_prob DESC);
            CREATE INDEX IF NOT EXISTS ix_customers_ds_risk ON customers(dataset_id, predicted_risk_category);
            CREATE INDEX IF NOT EXISTS ix_customers_ds_contract ON customers(dataset_id, contract);
            CREATE INDEX IF NOT EXISTS ix_customers_prof_ds ON customers(profile_id, dataset_id);
            CREATE INDEX IF NOT EXISTS ix_datasets_profile ON datasets(profile_id, is_active);
            CREATE INDEX IF NOT EXISTS ix_models_profile ON model_versions(profile_id, is_active);
            """
        )

        # Ensure default profile exists and backfill orphan rows from pre-upgrade DB
        default_prof = conn.execute("SELECT id FROM profiles ORDER BY is_default DESC, id ASC LIMIT 1").fetchone()
        if not default_prof:
            cur = conn.execute(
                """
                INSERT INTO profiles (name, industry, description, target_column, id_column, is_default, created_at)
                VALUES (?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    "IBM Telco Demo",
                    "telecom",
                    "Default demonstration workspace using the public IBM Telco Customer Churn benchmark dataset (7,043 records).",
                    "Churn",
                    "customerID",
                    utcnow_iso(),
                ),
            )
            default_id = int(cur.lastrowid)
        else:
            default_id = int(default_prof["id"])

        for tbl in [
            "datasets",
            "customer_segments",
            "customers",
            "training_runs",
            "model_versions",
            "predictions",
            "retention_recommendations",
        ]:
            conn.execute(f"UPDATE {tbl} SET profile_id = ? WHERE profile_id IS NULL", (default_id,))

        conn.execute(
            "UPDATE datasets SET target_column = 'Churn', id_column = 'customerID' WHERE source_type = 'ibm_telco_public' AND target_column IS NULL"
        )
        conn.commit()
    finally:
        conn.close()


def _parse_json(val: Any) -> Any:
    if val is None or not isinstance(val, str):
        return val
    try:
        return json.loads(val)
    except Exception:
        return None


def _row_to_profile(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["is_default"] = bool(d["is_default"])
    d["industry_label"] = INDUSTRIES.get(d["industry"], "Custom Industry")
    return d


def _row_to_dataset(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["is_synthetic"] = bool(d["is_synthetic"])
    d["is_active"] = bool(d["is_active"])
    d["has_churn_labels"] = bool(d["has_churn_labels"])
    d["has_timestamps"] = bool(d.get("has_timestamps", 0))
    d["column_mapping"] = _parse_json(d.get("column_mapping"))
    d["validation_summary"] = _parse_json(d.get("validation_summary"))
    d["schema_profile"] = _parse_json(d.get("schema_profile"))
    return d


def _row_to_customer(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["is_synthetic"] = bool(d["is_synthetic"])
    d["extra_features"] = _parse_json(d.get("extra_features")) or {}
    return d


def _row_to_model(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["is_active"] = bool(d["is_active"])
    d["confusion_matrix"] = _parse_json(d.get("confusion_matrix")) or [[0, 0], [0, 0]]
    d["feature_names"] = _parse_json(d.get("feature_names")) or []
    d["input_schema"] = _parse_json(d.get("input_schema")) or []
    d["global_importance"] = _parse_json(d.get("global_importance")) or []
    return d


def _row_to_run(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["is_synthetic_data"] = bool(d["is_synthetic_data"])
    d["comparison_metrics"] = _parse_json(d.get("comparison_metrics")) or []
    return d


def _row_to_recommendation(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["recommendations"] = _parse_json(d.get("recommendations")) or []
    d["follow_up_actions"] = _parse_json(d.get("follow_up_actions")) or []
    return d


def _row_to_segment(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["summary_metrics"] = _parse_json(d.get("summary_metrics")) or {}
    return d


# -------- Profile Operations --------
def list_profiles() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT p.*,
                   (SELECT COUNT(*) FROM datasets d WHERE d.profile_id = p.id) AS dataset_count,
                   (SELECT COUNT(*) FROM model_versions m WHERE m.profile_id = p.id) AS model_count,
                   (SELECT d2.row_count FROM datasets d2 WHERE d2.profile_id = p.id AND d2.is_active = 1 LIMIT 1) AS active_customer_count,
                   (SELECT m2.roc_auc FROM model_versions m2 WHERE m2.profile_id = p.id AND m2.is_active = 1 LIMIT 1) AS active_roc_auc
            FROM profiles p
            ORDER BY p.is_default DESC, p.id ASC
            """
        ).fetchall()
        return [_row_to_profile(r) for r in rows]


def get_profile(profile_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        if profile_id is not None:
            row = conn.execute("SELECT * FROM profiles WHERE id = ?", (int(profile_id),)).fetchone()
        else:
            row = conn.execute("SELECT * FROM profiles ORDER BY is_default DESC, id ASC LIMIT 1").fetchone()
        return _row_to_profile(row) if row else None


def resolve_profile_id(profile_id: Optional[int] = None) -> int:
    if profile_id is not None:
        p = get_profile(profile_id)
        if not p:
            raise KeyError(f"Profile {profile_id} not found.")
        return int(p["id"])
    p = get_profile(None)
    if not p:
        init_schema()
        p = get_profile(None)
    return int(p["id"])


def create_profile(
    name: str,
    industry: str,
    description: Optional[str] = None,
    target_column: Optional[str] = None,
    id_column: Optional[str] = None,
    timestamp_column: Optional[str] = None,
) -> Dict[str, Any]:
    ind = industry if industry in INDUSTRIES else "custom"
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO profiles (name, industry, description, target_column, id_column, timestamp_column, is_default, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (name.strip(), ind, (description or "").strip() or None, target_column, id_column, timestamp_column, utcnow_iso()),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM profiles WHERE id = ?", (cur.lastrowid,)).fetchone()
        return _row_to_profile(row)


def update_profile_schema_hint(
    profile_id: int,
    target_column: Optional[str] = None,
    id_column: Optional[str] = None,
    timestamp_column: Optional[str] = None,
) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE profiles SET target_column = COALESCE(?, target_column), id_column = COALESCE(?, id_column), timestamp_column = COALESCE(?, timestamp_column) WHERE id = ?",
            (target_column, id_column, timestamp_column, profile_id),
        )
        conn.commit()


def delete_profile(profile_id: int) -> bool:
    with get_conn() as conn:
        row = conn.execute("SELECT is_default FROM profiles WHERE id = ?", (profile_id,)).fetchone()
        if not row:
            return False
        if row["is_default"]:
            raise ValueError("Cannot delete the default demonstration profile.")
        conn.execute("DELETE FROM profiles WHERE id = ?", (profile_id,))
        conn.commit()
        return True


# -------- Dataset Operations (Profile-Scoped) --------
def get_active_dataset(profile_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
    pid = resolve_profile_id(profile_id)
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM datasets WHERE profile_id = ? AND is_active = 1 ORDER BY id DESC LIMIT 1",
            (pid,),
        ).fetchone()
        if not row:
            row = conn.execute(
                "SELECT * FROM datasets WHERE profile_id = ? ORDER BY id DESC LIMIT 1",
                (pid,),
            ).fetchone()
        return _row_to_dataset(row) if row else None


def list_datasets(profile_id: Optional[int] = None) -> List[Dict[str, Any]]:
    pid = resolve_profile_id(profile_id)
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM datasets WHERE profile_id = ? ORDER BY is_active DESC, id DESC",
            (pid,),
        ).fetchall()
        return [_row_to_dataset(r) for r in rows]


def get_dataset(dataset_id: int, profile_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        if profile_id is not None:
            row = conn.execute(
                "SELECT * FROM datasets WHERE id = ? AND profile_id = ?",
                (dataset_id, profile_id),
            ).fetchone()
        else:
            row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        return _row_to_dataset(row) if row else None


def set_active_dataset(dataset_id: int, profile_id: int) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM datasets WHERE id = ? AND profile_id = ?",
            (dataset_id, profile_id),
        ).fetchone()
        if not existing:
            return None
        conn.execute("UPDATE datasets SET is_active = 0 WHERE profile_id = ?", (profile_id,))
        conn.execute("UPDATE datasets SET is_active = 1 WHERE id = ? AND profile_id = ?", (dataset_id, profile_id))
        conn.commit()
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        return _row_to_dataset(row) if row else None


def insert_dataset_and_customers(
    dataset_info: Dict[str, Any],
    customer_rows: List[Tuple[Any, ...]],
) -> Dict[str, Any]:
    pid = int(dataset_info["profile_id"])
    with get_conn() as conn:
        if dataset_info.get("is_active"):
            conn.execute("UPDATE datasets SET is_active = 0 WHERE profile_id = ?", (pid,))
        cur = conn.execute(
            """
            INSERT INTO datasets (
                profile_id, name, filename, file_path, domain, source_type, source_description,
                is_synthetic, is_active, row_count, column_count,
                duplicates_removed, missing_values_handled, has_churn_labels,
                actual_churn_rate, target_column, id_column, timestamp_column,
                has_timestamps, column_mapping, validation_summary, schema_profile, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid,
                dataset_info["name"],
                dataset_info.get("filename"),
                dataset_info.get("file_path"),
                dataset_info.get("domain", "custom"),
                dataset_info["source_type"],
                dataset_info.get("source_description"),
                1 if dataset_info.get("is_synthetic") else 0,
                1 if dataset_info.get("is_active") else 0,
                dataset_info["row_count"],
                dataset_info["column_count"],
                dataset_info["duplicates_removed"],
                dataset_info["missing_values_handled"],
                1 if dataset_info["has_churn_labels"] else 0,
                dataset_info.get("actual_churn_rate"),
                dataset_info.get("target_column"),
                dataset_info.get("id_column"),
                dataset_info.get("timestamp_column"),
                1 if dataset_info.get("has_timestamps") else 0,
                json.dumps(dataset_info.get("column_mapping") or {}),
                json.dumps(dataset_info.get("validation_summary") or {}),
                json.dumps(dataset_info.get("schema_profile") or {}),
                utcnow_iso(),
            ),
        )
        ds_id = int(cur.lastrowid)
        now = utcnow_iso()
        conn.executemany(
            """
            INSERT INTO customers (
                profile_id, dataset_id, external_customer_id, is_synthetic,
                gender, senior_citizen, partner, dependents, tenure,
                phone_service, multiple_lines, internet_service,
                online_security, online_backup, device_protection, tech_support,
                streaming_tv, streaming_movies, contract, paperless_billing,
                payment_method, monthly_charges, total_charges, actual_churn,
                event_timestamp, extra_features, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [(pid, ds_id, *r, now) for r in customer_rows],
        )
        conn.commit()
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (ds_id,)).fetchone()
        return _row_to_dataset(row)


def update_dataset_file_path(dataset_id: int, file_path: str) -> None:
    with get_conn() as conn:
        conn.execute("UPDATE datasets SET file_path = ? WHERE id = ?", (file_path, dataset_id))
        conn.commit()


# -------- Customer Operations (Profile-Scoped) --------
def get_all_customers_for_dataset(dataset_id: int, profile_id: Optional[int] = None) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        if profile_id is not None:
            rows = conn.execute(
                "SELECT * FROM customers WHERE dataset_id = ? AND profile_id = ?",
                (dataset_id, profile_id),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM customers WHERE dataset_id = ?", (dataset_id,)).fetchall()
        return [_row_to_customer(r) for r in rows]


def bulk_update_predictions(updates: List[Tuple[float, str, int]]) -> None:
    with get_conn() as conn:
        conn.executemany(
            "UPDATE customers SET predicted_churn_prob = ?, predicted_risk_category = ? WHERE id = ?",
            updates,
        )
        conn.commit()


def query_customers(
    profile_id: int,
    dataset_id: int,
    page: int = 1,
    page_size: int = 20,
    search: Optional[str] = None,
    risk_category: Optional[str] = None,
    contract: Optional[str] = None,
    internet_service: Optional[str] = None,
    actual_churn: Optional[str] = None,
    segment_id: Optional[int] = None,
    sort_by: str = "predicted_churn_prob",
    sort_dir: str = "desc",
) -> Tuple[List[Dict[str, Any]], int]:
    clauses = ["c.profile_id = ?", "c.dataset_id = ?"]
    params: List[Any] = [profile_id, dataset_id]

    if search and search.strip():
        pat = f"%{search.strip()}%"
        clauses.append(
            "(c.external_customer_id LIKE ? OR COALESCE(c.contract,'') LIKE ? OR COALESCE(c.payment_method,'') LIKE ? OR COALESCE(c.internet_service,'') LIKE ? OR COALESCE(c.extra_features,'') LIKE ?)"
        )
        params.extend([pat, pat, pat, pat, pat])
    if risk_category and risk_category != "All":
        clauses.append("c.predicted_risk_category = ?")
        params.append(risk_category)
    if contract and contract != "All":
        clauses.append("c.contract = ?")
        params.append(contract)
    if internet_service and internet_service != "All":
        clauses.append("c.internet_service = ?")
        params.append(internet_service)
    if actual_churn in {"0", "1"}:
        clauses.append("c.actual_churn = ?")
        params.append(int(actual_churn))
    if segment_id is not None:
        clauses.append("c.segment_id = ?")
        params.append(int(segment_id))

    where_sql = " AND ".join(clauses)
    allowed_sort = {
        "predicted_churn_prob": "c.predicted_churn_prob",
        "monthly_charges": "c.monthly_charges",
        "total_charges": "c.total_charges",
        "tenure": "c.tenure",
        "external_customer_id": "c.external_customer_id",
        "contract": "c.contract",
    }
    order_col = allowed_sort.get(sort_by, "c.predicted_churn_prob")
    direction = "ASC" if sort_dir.lower() == "asc" else "DESC"

    with get_conn() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM customers c WHERE {where_sql}", params).fetchone()[0]
        offset = (page - 1) * page_size
        rows = conn.execute(
            f"""
            SELECT c.*, s.name AS segment_name
            FROM customers c
            LEFT JOIN customer_segments s ON c.segment_id = s.id
            WHERE {where_sql}
            ORDER BY {order_col} {direction}
            LIMIT ? OFFSET ?
            """,
            [*params, page_size, offset],
        ).fetchall()
        items = []
        for r in rows:
            d = _row_to_customer(r)
            d["segment_name"] = r["segment_name"]
            items.append(d)
        return items, int(total)


def resolve_customer(identifier: str, profile_id: int) -> Optional[Dict[str, Any]]:
    active = get_active_dataset(profile_id)
    with get_conn() as conn:
        row = None
        if identifier.isdigit():
            row = conn.execute(
                """
                SELECT c.*, s.name AS segment_name
                FROM customers c LEFT JOIN customer_segments s ON c.segment_id = s.id
                WHERE c.id = ? AND c.profile_id = ?
                """,
                (int(identifier), profile_id),
            ).fetchone()
        if not row and active:
            row = conn.execute(
                """
                SELECT c.*, s.name AS segment_name
                FROM customers c LEFT JOIN customer_segments s ON c.segment_id = s.id
                WHERE c.profile_id = ? AND c.dataset_id = ? AND c.external_customer_id = ?
                """,
                (profile_id, active["id"], identifier),
            ).fetchone()
        if not row:
            row = conn.execute(
                """
                SELECT c.*, s.name AS segment_name
                FROM customers c LEFT JOIN customer_segments s ON c.segment_id = s.id
                WHERE c.profile_id = ? AND c.external_customer_id = ? LIMIT 1
                """,
                (profile_id, identifier),
            ).fetchone()
        if not row:
            return None
        d = _row_to_customer(row)
        d["segment_name"] = row["segment_name"]
        return d


# -------- Model & Training Run Operations (Profile-Scoped) --------
def get_active_model(profile_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
    pid = resolve_profile_id(profile_id)
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM model_versions WHERE profile_id = ? AND is_active = 1 ORDER BY id DESC LIMIT 1",
            (pid,),
        ).fetchone()
        return _row_to_model(row) if row else None


def list_models(profile_id: Optional[int] = None) -> List[Dict[str, Any]]:
    pid = resolve_profile_id(profile_id)
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM model_versions WHERE profile_id = ? ORDER BY is_active DESC, id DESC",
            (pid,),
        ).fetchall()
        return [_row_to_model(r) for r in rows]


def get_latest_training_run(profile_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
    pid = resolve_profile_id(profile_id)
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM training_runs WHERE profile_id = ? AND status = 'completed' ORDER BY id DESC LIMIT 1",
            (pid,),
        ).fetchone()
        return _row_to_run(row) if row else None


def list_training_runs(profile_id: Optional[int] = None, limit: int = 10) -> List[Dict[str, Any]]:
    pid = resolve_profile_id(profile_id)
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM training_runs WHERE profile_id = ? ORDER BY id DESC LIMIT ?",
            (pid, limit),
        ).fetchall()
        return [_row_to_run(r) for r in rows]


def create_training_run(
    profile_id: int,
    dataset_id: int,
    test_size: float,
    random_state: int,
    is_synthetic: bool,
) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO training_runs (profile_id, dataset_id, status, test_size, random_state, is_synthetic_data, created_at)
            VALUES (?, ?, 'running', ?, ?, ?, ?)
            """,
            (profile_id, dataset_id, test_size, random_state, 1 if is_synthetic else 0, utcnow_iso()),
        )
        conn.commit()
        return int(cur.lastrowid)


def complete_training_run(
    run_id: int,
    profile_id: int,
    dataset_id: int,
    output: Dict[str, Any],
) -> Dict[str, Any]:
    with get_conn() as conn:
        conn.execute("UPDATE model_versions SET is_active = 0 WHERE profile_id = ?", (profile_id,))
        now = utcnow_iso()
        for m in output["models"]:
            conn.execute(
                """
                INSERT INTO model_versions (
                    profile_id, version_tag, algorithm, display_name, is_active, artifact_path,
                    training_run_id, dataset_id, accuracy, precision, recall, f1_score,
                    roc_auc, pr_auc, confusion_matrix, feature_names, input_schema,
                    global_importance, explainer_type, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile_id,
                    m["version_tag"],
                    m["algorithm"],
                    m["display_name"],
                    1 if m["version_tag"] == output["selected_version_tag"] else 0,
                    m["artifact_path"],
                    run_id,
                    dataset_id,
                    m["accuracy"],
                    m["precision"],
                    m["recall"],
                    m["f1_score"],
                    m["roc_auc"],
                    m["pr_auc"],
                    json.dumps(m["confusion_matrix"]),
                    json.dumps(m["feature_names"]),
                    json.dumps(m.get("input_schema") or []),
                    json.dumps(m["global_importance"]),
                    m["explainer_type"],
                    now,
                ),
            )
        comp = [
            {
                "version_tag": m["version_tag"],
                "algorithm": m["algorithm"],
                "display_name": m["display_name"],
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1_score": m["f1_score"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "selection_score": m["selection_score"],
                "confusion_matrix": m["confusion_matrix"],
                "explainer_type": m["explainer_type"],
            }
            for m in output["models"]
        ]
        conn.execute(
            """
            UPDATE training_runs
            SET status = 'completed', selection_metric = ?, selected_algorithm = ?,
                selected_version_tag = ?, train_rows = ?, test_rows = ?,
                duration_seconds = ?, comparison_metrics = ?
            WHERE id = ? AND profile_id = ?
            """,
            (
                output["selection_metric"],
                output["selected_algorithm"],
                output["selected_version_tag"],
                output["train_rows"],
                output["test_rows"],
                output["duration_seconds"],
                json.dumps(comp),
                run_id,
                profile_id,
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM training_runs WHERE id = ?", (run_id,)).fetchone()
        return _row_to_run(row)


def fail_training_run(run_id: int, error_message: str) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE training_runs SET status = 'failed', error_message = ? WHERE id = ?",
            (error_message, run_id),
        )
        conn.commit()


# -------- Predictions & Recommendations (Profile-Scoped) --------
def insert_prediction(
    profile_id: int,
    external_customer_id: Optional[str],
    model_version_id: Optional[int],
    model_version_tag: str,
    churn_probability: float,
    predicted_label: int,
    risk_category: str,
    source: str = "single",
    input_payload: Optional[Dict[str, Any]] = None,
    customer_id: Optional[int] = None,
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO predictions (
                profile_id, customer_id, external_customer_id, model_version_id, model_version_tag,
                churn_probability, predicted_label, risk_category, source, input_payload, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                profile_id,
                customer_id,
                external_customer_id,
                model_version_id,
                model_version_tag,
                churn_probability,
                predicted_label,
                risk_category,
                source,
                json.dumps(input_payload) if input_payload else None,
                utcnow_iso(),
            ),
        )
        conn.commit()


def get_latest_recommendation(customer_id: int, profile_id: int) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM retention_recommendations WHERE customer_id = ? AND profile_id = ? ORDER BY id DESC LIMIT 1",
            (customer_id, profile_id),
        ).fetchone()
        return _row_to_recommendation(row) if row else None


def insert_recommendation(rec: Dict[str, Any]) -> Dict[str, Any]:
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO retention_recommendations (
                profile_id, customer_id, model_version_tag, churn_probability, risk_category,
                generation_mode, llm_model, risk_summary, risk_factors_explanation,
                recommendations, suggested_message, follow_up_actions, disclaimer, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec["profile_id"],
                rec["customer_id"],
                rec.get("model_version_tag"),
                rec["churn_probability"],
                rec["risk_category"],
                rec["generation_mode"],
                rec.get("llm_model"),
                rec["risk_summary"],
                rec["risk_factors_explanation"],
                json.dumps(rec["recommendations"]),
                rec["suggested_message"],
                json.dumps(rec["follow_up_actions"]),
                rec["disclaimer"],
                utcnow_iso(),
            ),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM retention_recommendations WHERE id = ?", (cur.lastrowid,)
        ).fetchone()
        return _row_to_recommendation(row)


# -------- Segments (Profile-Scoped) --------
def replace_segments(
    profile_id: int,
    dataset_id: int,
    segments: List[Dict[str, Any]],
    assignments: List[Tuple[int, int]],
) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        conn.execute("UPDATE customers SET segment_id = NULL WHERE dataset_id = ? AND profile_id = ?", (dataset_id, profile_id))
        conn.execute("DELETE FROM customer_segments WHERE dataset_id = ? AND profile_id = ?", (dataset_id, profile_id))
        now = utcnow_iso()
        cluster_to_seg_id: Dict[int, int] = {}
        for s in segments:
            cur = conn.execute(
                """
                INSERT INTO customer_segments (
                    profile_id, dataset_id, cluster_index, name, description, customer_count,
                    avg_tenure, avg_monthly_charges, actual_churn_rate,
                    avg_predicted_churn_prob, dominant_contract, dominant_internet, summary_metrics, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile_id,
                    dataset_id,
                    s["cluster_index"],
                    s["name"],
                    s["description"],
                    s["customer_count"],
                    s["avg_tenure"],
                    s["avg_monthly_charges"],
                    s.get("actual_churn_rate"),
                    s.get("avg_predicted_churn_prob"),
                    s.get("dominant_contract"),
                    s.get("dominant_internet"),
                    json.dumps(s.get("summary_metrics") or {}),
                    now,
                ),
            )
            cluster_to_seg_id[s["cluster_index"]] = int(cur.lastrowid)

        conn.executemany(
            "UPDATE customers SET segment_id = ? WHERE id = ? AND profile_id = ?",
            [(cluster_to_seg_id[cidx], cid, profile_id) for cidx, cid in assignments],
        )
        conn.commit()
        rows = conn.execute(
            "SELECT * FROM customer_segments WHERE dataset_id = ? AND profile_id = ? ORDER BY avg_predicted_churn_prob DESC",
            (dataset_id, profile_id),
        ).fetchall()
        return [_row_to_segment(r) for r in rows]


def list_segments(dataset_id: int, profile_id: int) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM customer_segments WHERE dataset_id = ? AND profile_id = ? ORDER BY avg_predicted_churn_prob DESC",
            (dataset_id, profile_id),
        ).fetchall()
        return [_row_to_segment(r) for r in rows]

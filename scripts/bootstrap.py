"""
CLI bootstrap script to initialize the SQLite database, ingest the IBM Telco dataset
(or generate synthetic fallback), train ML models, score customers, and build segments.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.pipeline_service import bootstrap_initial_data  # noqa: E402


if __name__ == "__main__":
    result = bootstrap_initial_data()
    print("Bootstrap completed:", result)

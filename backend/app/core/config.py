import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[3]  # workspace root
load_dotenv(BASE_DIR / ".env")


class Settings:
    APP_NAME: str = os.getenv("APP_NAME", "ChurnGuard AI")
    APP_ENV: str = os.getenv("APP_ENV", "development")
    APP_DEBUG: bool = os.getenv("APP_DEBUG", "false").lower() == "true"
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    ALLOWED_ORIGINS: List[str] = [
        o.strip()
        for o in os.getenv(
            "ALLOWED_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
        ).split(",")
        if o.strip()
    ]

    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    SYNTHETIC_DATA_DIR: Path = DATA_DIR / "synthetic"
    ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"
    MODELS_DIR: Path = ARTIFACTS_DIR / "models"

    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{(DATA_DIR / 'churnguard.db').as_posix()}",
    )

    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "20"))
    MAX_UPLOAD_SIZE_BYTES: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024

    # Configurable risk thresholds (0.0 to 1.0)
    RISK_THRESHOLD_MEDIUM: float = float(os.getenv("RISK_THRESHOLD_MEDIUM", "0.30"))
    RISK_THRESHOLD_HIGH: float = float(os.getenv("RISK_THRESHOLD_HIGH", "0.50"))
    RISK_THRESHOLD_CRITICAL: float = float(os.getenv("RISK_THRESHOLD_CRITICAL", "0.75"))

    # OpenAI configuration (optional; never log keys)
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "").strip()
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    OPENAI_TIMEOUT_SECONDS: int = int(os.getenv("OPENAI_TIMEOUT_SECONDS", "30"))

    def ensure_directories(self) -> None:
        for d in [
            self.DATA_DIR,
            self.RAW_DATA_DIR,
            self.PROCESSED_DATA_DIR,
            self.SYNTHETIC_DATA_DIR,
            self.ARTIFACTS_DIR,
            self.MODELS_DIR,
        ]:
            d.mkdir(parents=True, exist_ok=True)

    @property
    def openai_configured(self) -> bool:
        return bool(self.OPENAI_API_KEY) and not self.OPENAI_API_KEY.startswith("your_")

    def classify_risk(self, probability: float) -> str:
        if probability >= self.RISK_THRESHOLD_CRITICAL:
            return "Critical"
        if probability >= self.RISK_THRESHOLD_HIGH:
            return "High"
        if probability >= self.RISK_THRESHOLD_MEDIUM:
            return "Medium"
        return "Low"


settings = Settings()
settings.ensure_directories()

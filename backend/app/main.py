from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.routes import router
from .core.config import settings
from .core.logging_config import logger
from .services.pipeline_service import bootstrap_initial_data


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s (%s)...", settings.APP_NAME, settings.APP_ENV)
    try:
        info = bootstrap_initial_data()
        logger.info("Bootstrap ready: %s", info)
    except Exception as exc:
        logger.exception("Bootstrap warning (continuing startup): %s", exc)
    yield
    logger.info("Shutting down %s.", settings.APP_NAME)


app = FastAPI(
    title="ChurnGuard AI API",
    description=(
        "Enterprise AI-powered customer churn prediction, SHAP explainability, "
        "K-Means segmentation, What-If simulation, and retention intelligence API."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/")
def root():
    return {
        "name": settings.APP_NAME,
        "status": "running",
        "docs": "/docs",
        "health": "/api/health",
    }

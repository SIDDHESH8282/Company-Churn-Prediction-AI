from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import relationship
from ..database.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    filename = Column(String(255), nullable=True)
    domain = Column(String(64), default="telecom", nullable=False)  # telecom | saas | banking | ecommerce
    source_type = Column(String(64), nullable=False)  # ibm_telco_public | synthetic | uploaded_csv
    source_description = Column(Text, nullable=True)
    is_synthetic = Column(Boolean, default=False, nullable=False)
    is_active = Column(Boolean, default=False, nullable=False)
    row_count = Column(Integer, default=0, nullable=False)
    column_count = Column(Integer, default=0, nullable=False)
    duplicates_removed = Column(Integer, default=0, nullable=False)
    missing_values_handled = Column(Integer, default=0, nullable=False)
    has_churn_labels = Column(Boolean, default=True, nullable=False)
    actual_churn_rate = Column(Float, nullable=True)
    column_mapping = Column(JSON, nullable=True)
    validation_summary = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    customers = relationship("Customer", back_populates="dataset", cascade="all, delete-orphan")
    training_runs = relationship("TrainingRun", back_populates="dataset")
    segments = relationship("CustomerSegment", back_populates="dataset", cascade="all, delete-orphan")


class Customer(Base):
    __tablename__ = "customers"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    external_customer_id = Column(String(120), nullable=False, index=True)
    is_synthetic = Column(Boolean, default=False, nullable=False)

    # Canonical telecom/subscription features (indexed for fast dashboard queries)
    gender = Column(String(32), nullable=True)
    senior_citizen = Column(Integer, nullable=True)
    partner = Column(String(16), nullable=True)
    dependents = Column(String(16), nullable=True)
    tenure = Column(Float, nullable=True, index=True)
    phone_service = Column(String(32), nullable=True)
    multiple_lines = Column(String(64), nullable=True)
    internet_service = Column(String(64), nullable=True)
    online_security = Column(String(64), nullable=True)
    online_backup = Column(String(64), nullable=True)
    device_protection = Column(String(64), nullable=True)
    tech_support = Column(String(64), nullable=True)
    streaming_tv = Column(String(64), nullable=True)
    streaming_movies = Column(String(64), nullable=True)
    contract = Column(String(64), nullable=True, index=True)
    paperless_billing = Column(String(16), nullable=True)
    payment_method = Column(String(80), nullable=True, index=True)
    monthly_charges = Column(Float, nullable=True, index=True)
    total_charges = Column(Float, nullable=True)

    # Actual historical label (1 = churned, 0 = retained, None = unlabeled)
    actual_churn = Column(Integer, nullable=True, index=True)

    # Latest cached prediction metadata for fast listing/filtering
    predicted_churn_prob = Column(Float, nullable=True, index=True)
    predicted_risk_category = Column(String(32), nullable=True, index=True)
    segment_id = Column(Integer, ForeignKey("customer_segments.id", ondelete="SET NULL"), nullable=True)

    # Arbitrary extra raw features (for SaaS / banking / ecommerce extensibility)
    extra_features = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset = relationship("Dataset", back_populates="customers")
    segment = relationship("CustomerSegment", back_populates="customers")
    predictions = relationship("Prediction", back_populates="customer", cascade="all, delete-orphan")
    recommendations = relationship("RetentionRecommendation", back_populates="customer", cascade="all, delete-orphan")

    __table_args__ = (
        Index("ix_customers_dataset_ext", "dataset_id", "external_customer_id", unique=True),
    )


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, index=True)
    version_tag = Column(String(64), unique=True, nullable=False, index=True)
    algorithm = Column(String(64), nullable=False)  # logistic_regression | random_forest | xgboost
    display_name = Column(String(120), nullable=False)
    is_active = Column(Boolean, default=False, nullable=False)
    artifact_path = Column(String(500), nullable=False)
    training_run_id = Column(Integer, ForeignKey("training_runs.id", ondelete="SET NULL"), nullable=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)

    accuracy = Column(Float, nullable=False)
    precision = Column(Float, nullable=False)
    recall = Column(Float, nullable=False)
    f1_score = Column(Float, nullable=False)
    roc_auc = Column(Float, nullable=False)
    pr_auc = Column(Float, nullable=True)
    confusion_matrix = Column(JSON, nullable=False)  # [[tn, fp], [fn, tp]]
    classification_threshold = Column(Float, default=0.5, nullable=False)
    feature_names = Column(JSON, nullable=True)
    global_importance = Column(JSON, nullable=True)  # [{feature, importance, method}]
    explainer_type = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    training_run = relationship("TrainingRun", back_populates="models", foreign_keys=[training_run_id])


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    status = Column(String(32), default="completed", nullable=False)  # running | completed | failed
    selection_metric = Column(String(64), default="composite_roc_f1_recall", nullable=False)
    selected_algorithm = Column(String(64), nullable=True)
    selected_version_tag = Column(String(64), nullable=True)
    train_rows = Column(Integer, default=0, nullable=False)
    test_rows = Column(Integer, default=0, nullable=False)
    test_size = Column(Float, default=0.2, nullable=False)
    random_state = Column(Integer, default=42, nullable=False)
    is_synthetic_data = Column(Boolean, default=False, nullable=False)
    comparison_metrics = Column(JSON, nullable=True)
    error_message = Column(Text, nullable=True)
    duration_seconds = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset = relationship("Dataset", back_populates="training_runs")
    models = relationship("ModelVersion", back_populates="training_run", foreign_keys=[ModelVersion.training_run_id])


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    customer_id = Column(Integer, ForeignKey("customers.id", ondelete="CASCADE"), nullable=True, index=True)
    external_customer_id = Column(String(120), nullable=True, index=True)
    model_version_id = Column(Integer, ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True)
    model_version_tag = Column(String(64), nullable=False)
    churn_probability = Column(Float, nullable=False)
    predicted_label = Column(Integer, nullable=False)
    risk_category = Column(String(32), nullable=False)
    source = Column(String(32), default="single", nullable=False)  # batch_scoring | single | csv_batch | simulator
    input_payload = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    customer = relationship("Customer", back_populates="predictions")


class CustomerSegment(Base):
    __tablename__ = "customer_segments"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    cluster_index = Column(Integer, nullable=False)
    name = Column(String(120), nullable=False)
    description = Column(Text, nullable=False)
    customer_count = Column(Integer, default=0, nullable=False)
    avg_tenure = Column(Float, default=0.0, nullable=False)
    avg_monthly_charges = Column(Float, default=0.0, nullable=False)
    actual_churn_rate = Column(Float, nullable=True)
    avg_predicted_churn_prob = Column(Float, nullable=True)
    dominant_contract = Column(String(64), nullable=True)
    dominant_internet = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset = relationship("Dataset", back_populates="segments")
    customers = relationship("Customer", back_populates="segment")


class RetentionRecommendation(Base):
    __tablename__ = "retention_recommendations"

    id = Column(Integer, primary_key=True, index=True)
    customer_id = Column(Integer, ForeignKey("customers.id", ondelete="CASCADE"), nullable=False, index=True)
    model_version_tag = Column(String(64), nullable=True)
    churn_probability = Column(Float, nullable=False)
    risk_category = Column(String(32), nullable=False)
    generation_mode = Column(String(32), nullable=False)  # openai | deterministic_fallback
    llm_model = Column(String(64), nullable=True)
    risk_summary = Column(Text, nullable=False)
    risk_factors_explanation = Column(Text, nullable=False)
    recommendations = Column(JSON, nullable=False)  # list of strings/objects
    suggested_message = Column(Text, nullable=False)
    follow_up_actions = Column(JSON, nullable=False)
    disclaimer = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    customer = relationship("Customer", back_populates="recommendations")

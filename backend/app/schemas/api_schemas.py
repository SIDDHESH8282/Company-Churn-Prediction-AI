from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class CustomerBase(BaseModel):
    gender: Optional[str] = "Male"
    senior_citizen: Optional[int] = Field(default=0, ge=0, le=1)
    partner: Optional[str] = "No"
    dependents: Optional[str] = "No"
    tenure: Optional[float] = Field(default=12.0, ge=0, le=120)
    phone_service: Optional[str] = "Yes"
    multiple_lines: Optional[str] = "No"
    internet_service: Optional[str] = "Fiber optic"
    online_security: Optional[str] = "No"
    online_backup: Optional[str] = "No"
    device_protection: Optional[str] = "No"
    tech_support: Optional[str] = "No"
    streaming_tv: Optional[str] = "No"
    streaming_movies: Optional[str] = "No"
    contract: Optional[str] = "Month-to-month"
    paperless_billing: Optional[str] = "Yes"
    payment_method: Optional[str] = "Electronic check"
    monthly_charges: Optional[float] = Field(default=70.0, ge=0, le=2000)
    total_charges: Optional[float] = Field(default=None, ge=0, le=200000)


class CustomerPredictionInput(CustomerBase):
    external_customer_id: Optional[str] = None
    save_prediction: bool = False


class PredictionResult(BaseModel):
    customer_id: Optional[int] = None
    external_customer_id: Optional[str] = None
    churn_probability: float
    churn_probability_pct: float
    predicted_label: int
    predicted_churn: bool
    risk_category: str
    model_version_tag: str
    model_algorithm: str
    thresholds: Dict[str, float]
    timestamp: str


class BatchPredictionRequest(BaseModel):
    customers: List[CustomerPredictionInput] = Field(..., min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    count: int
    model_version_tag: str
    risk_distribution: Dict[str, int]
    predictions: List[PredictionResult]


class CustomerListItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    external_customer_id: str
    is_synthetic: bool
    gender: Optional[str]
    senior_citizen: Optional[int]
    tenure: Optional[float]
    internet_service: Optional[str]
    contract: Optional[str]
    payment_method: Optional[str]
    monthly_charges: Optional[float]
    total_charges: Optional[float]
    actual_churn: Optional[int]
    predicted_churn_prob: Optional[float]
    predicted_risk_category: Optional[str]
    segment_id: Optional[int]
    segment_name: Optional[str] = None


class CustomerDetail(CustomerBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    external_customer_id: str
    is_synthetic: bool
    actual_churn: Optional[int]
    predicted_churn_prob: Optional[float]
    predicted_risk_category: Optional[str]
    segment_id: Optional[int]
    segment_name: Optional[str] = None
    extra_features: Optional[Dict[str, Any]] = None
    created_at: datetime


class FeatureContribution(BaseModel):
    feature: str
    raw_feature: str
    value: Any
    contribution: float
    direction: str  # "increases_risk" | "decreases_risk"
    abs_contribution: float


class ExplanationResponse(BaseModel):
    customer_id: Optional[int] = None
    external_customer_id: Optional[str] = None
    model_version_tag: str
    model_algorithm: str
    explainer_type: str
    is_fallback: bool = False
    disclosure: str
    base_value: float
    churn_probability: float
    risk_category: str
    top_risk_factors: List[FeatureContribution]
    top_protective_factors: List[FeatureContribution]
    all_contributions: List[FeatureContribution]


class RetentionAdviceRequest(BaseModel):
    force_refresh: bool = False


class RetentionAdviceResponse(BaseModel):
    id: Optional[int] = None
    customer_id: int
    external_customer_id: str
    model_version_tag: Optional[str]
    churn_probability: float
    risk_category: str
    generation_mode: str  # openai | deterministic_fallback
    llm_model: Optional[str]
    risk_summary: str
    risk_factors_explanation: str
    recommendations: List[str]
    suggested_message: str
    follow_up_actions: List[str]
    disclaimer: str
    created_at: Optional[datetime] = None


class SimulatorRequest(BaseModel):
    customer_id: Optional[int] = None
    base_profile: Optional[CustomerBase] = None
    modifications: Dict[str, Any] = Field(default_factory=dict)


class SimulatorResponse(BaseModel):
    original_probability: float
    scenario_probability: float
    difference: float
    difference_pct_points: float
    original_risk_category: str
    scenario_risk_category: str
    model_version_tag: str
    applied_changes: Dict[str, Dict[str, Any]]
    disclaimer: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)


class ChatResponse(BaseModel):
    answer: str
    intent: str
    data_points: Dict[str, Any] = Field(default_factory=dict)
    suggested_followups: List[str] = Field(default_factory=list)
    source_note: str


class TrainModelsRequest(BaseModel):
    dataset_id: Optional[int] = None
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)
    random_state: int = Field(default=42, ge=0, le=99999)
    include_xgboost: bool = True


class GenerateSyntheticRequest(BaseModel):
    n_rows: int = Field(default=1500, ge=200, le=10000)
    name: str = Field(default="Synthetic Telco Cohort", max_length=150)
    activate: bool = False
    seed: int = 42


class DatasetSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    filename: Optional[str]
    domain: str
    source_type: str
    source_description: Optional[str]
    is_synthetic: bool
    is_active: bool
    row_count: int
    column_count: int
    duplicates_removed: int
    missing_values_handled: int
    has_churn_labels: bool
    actual_churn_rate: Optional[float]
    validation_summary: Optional[Dict[str, Any]]
    created_at: datetime


class SegmentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    cluster_index: int
    name: str
    description: str
    customer_count: int
    avg_tenure: float
    avg_monthly_charges: float
    actual_churn_rate: Optional[float]
    avg_predicted_churn_prob: Optional[float]
    dominant_contract: Optional[str]
    dominant_internet: Optional[str]

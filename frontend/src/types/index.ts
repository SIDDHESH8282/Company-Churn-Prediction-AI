export type RiskCategory = 'Low' | 'Medium' | 'High' | 'Critical'

export type IndustryKey = 'telecom' | 'ecommerce' | 'saas' | 'banking' | 'streaming' | 'custom'

export const INDUSTRY_OPTIONS: { key: IndustryKey; label: string }[] = [
  { key: 'telecom', label: 'Telecommunications' },
  { key: 'ecommerce', label: 'E-commerce' },
  { key: 'saas', label: 'SaaS' },
  { key: 'banking', label: 'Banking and Finance' },
  { key: 'streaming', label: 'Subscription and Streaming' },
  { key: 'custom', label: 'Custom Industry' },
]

export interface CompanyProfile {
  id: number
  name: string
  industry: IndustryKey
  industry_label: string
  description: string | null
  target_column: string | null
  id_column: string | null
  timestamp_column: string | null
  is_default: boolean
  dataset_count?: number
  model_count?: number
  active_customer_count?: number | null
  active_roc_auc?: number | null
  created_at: string
}

export interface InputSchemaField {
  name: string
  label: string
  type: 'numeric' | 'categorical'
  default: string | number
  min?: number
  max?: number
  options?: string[]
}

export interface DatasetColumnMeta {
  name: string
  dtype: string
  role: 'feature' | 'target' | 'identifier' | 'timestamp' | 'excluded'
  missing_count: number
  missing_pct: number
  unique_count: number
  sample_values: (string | number | null)[]
  exclusion_reason: string | null
}

export interface DatasetInspectionResult {
  row_count: number
  column_count: number
  duplicate_count: number
  detected_id_column: string | null
  detected_target_column: string | null
  detected_timestamp_column: string | null
  has_timestamps: boolean
  numeric_features: string[]
  categorical_features: string[]
  excluded_columns: string[]
  columns: DatasetColumnMeta[]
  has_churn_labels: boolean
  labeled_rows: number
  positive_count: number
  negative_count: number
  actual_churn_rate: number | null
  ready_for_training: boolean
  warnings: string[]
  preview_rows: Record<string, string | number | null>[]
}

export interface HealthResponse {
  status: string
  app: string
  environment: string
  database_connected: boolean
  active_profile: CompanyProfile | null
  active_dataset: string | null
  active_dataset_synthetic: boolean | null
  active_model: string | null
  xgboost_available: boolean
  shap_available: boolean
  openai_configured: boolean
  risk_thresholds: { medium: number; high: number; critical: number }
  timestamp: string
}

export interface GlobalImportanceItem {
  raw_feature: string
  feature: string
  importance: number
  importance_pct: number
  method: string
}

export interface DashboardSummary {
  has_data: boolean
  profile?: CompanyProfile | null
  dataset: {
    id: number
    name: string
    domain: string
    source_type: string
    is_synthetic: boolean
    has_churn_labels: boolean
    has_timestamps?: boolean
    target_column?: string | null
    timestamp_column?: string | null
    row_count: number
    column_count?: number
  } | null
  has_churn_trend?: boolean
  kpis: {
    total_customers: number
    actual_churn_rate: number | null
    actual_churn_count: number
    retained_count: number
    high_risk_customers: number
    critical_risk_customers: number
    medium_risk_customers: number
    low_risk_customers: number
    avg_monthly_charges: number | null
    avg_tenure: number | null
    avg_predicted_churn_rate: number | null
    model_roc_auc: number | null
    model_f1: number | null
    model_recall: number | null
  }
  charts: {
    actual_churn_distribution: { name: string; value: number }[]
    risk_distribution: { category: string; count: number }[]
    by_contract: { contract: string; customers: number; actual_churn_rate: number | null; avg_predicted_rate: number | null }[]
    by_tenure: { bucket: string; customers: number; actual_churn_rate: number | null; avg_predicted_rate: number | null }[]
    by_payment_method: { payment_method: string; customers: number; actual_churn_rate: number | null; avg_predicted_rate: number | null }[]
    by_internet_service: { internet_service: string; customers: number; actual_churn_rate: number | null; avg_predicted_rate: number | null }[]
    by_monthly_charges: { bucket: string; customers: number; actual_churn_rate: number | null; avg_predicted_rate: number | null }[]
    churn_trend?: { period: string; customers: number; actual_churn_rate: number | null; avg_predicted_rate: number | null }[]
    segments: {
      name: string
      customers: number
      avg_tenure: number
      avg_monthly_charges: number
      actual_churn_rate: number | null
      avg_predicted_rate: number | null
    }[]
    top_churn_factors: GlobalImportanceItem[]
  }
  top_high_risk_customers: {
    id: number
    external_customer_id: string
    contract: string | null
    tenure: number | null
    monthly_charges: number | null
    predicted_churn_prob: number
    predicted_risk_category: RiskCategory
    actual_churn: number | null
  }[]
  active_model: {
    version_tag: string
    display_name: string
    algorithm: string
    roc_auc: number
    explainer_type: string
    input_schema?: InputSchemaField[]
  } | null
  risk_thresholds?: { medium: number; high: number; critical: number }
  openai_configured: boolean
}

export interface CustomerListItem {
  id: number
  dataset_id: number
  external_customer_id: string
  is_synthetic: boolean
  gender: string | null
  senior_citizen: number | null
  tenure: number | null
  internet_service: string | null
  contract: string | null
  payment_method: string | null
  monthly_charges: number | null
  total_charges: number | null
  actual_churn: number | null
  predicted_churn_prob: number | null
  predicted_risk_category: RiskCategory | null
  segment_id: number | null
  segment_name: string | null
  extra_features?: Record<string, unknown> | null
}

export interface CustomerDetail extends CustomerListItem {
  partner: string | null
  dependents: string | null
  phone_service: string | null
  multiple_lines: string | null
  online_security: string | null
  online_backup: string | null
  device_protection: string | null
  tech_support: string | null
  streaming_tv: string | null
  streaming_movies: string | null
  paperless_billing: string | null
  event_timestamp?: string | null
  extra_features: Record<string, unknown> | null
  created_at: string
}

export interface CustomersResponse {
  items: CustomerListItem[]
  total: number
  page: number
  page_size: number
  total_pages: number
  dataset_is_synthetic?: boolean
}

export interface FeatureContribution {
  feature: string
  raw_feature: string
  value: string | number | null
  contribution: number
  direction: 'increases_risk' | 'decreases_risk'
  abs_contribution: number
}

export interface ExplanationResponse {
  customer_id?: number
  external_customer_id?: string
  model_version_tag: string
  model_algorithm: string
  explainer_type: string
  is_fallback: boolean
  disclosure: string
  base_value: number
  churn_probability: number
  risk_category: RiskCategory
  top_risk_factors: FeatureContribution[]
  top_protective_factors: FeatureContribution[]
  all_contributions: FeatureContribution[]
}

export interface RetentionAdviceResponse {
  id?: number
  customer_id: number
  external_customer_id: string
  industry?: string
  model_version_tag: string | null
  churn_probability: number
  risk_category: RiskCategory
  generation_mode: 'openai' | 'deterministic_fallback'
  llm_model: string | null
  risk_summary: string
  risk_factors_explanation: string
  recommendations: string[]
  suggested_message: string
  follow_up_actions: string[]
  disclaimer: string
  created_at?: string
}

export interface PredictionResult {
  customer_id?: number
  external_customer_id?: string
  churn_probability: number
  churn_probability_pct: number
  predicted_label: number
  predicted_churn: boolean
  risk_category: RiskCategory
  model_version_tag: string
  model_algorithm: string
  thresholds: { medium: number; high: number; critical: number }
  timestamp: string
}

export interface SimulatorResponse {
  original_probability: number
  scenario_probability: number
  difference: number
  difference_pct_points: number
  original_risk_category: RiskCategory
  scenario_risk_category: RiskCategory
  model_version_tag: string
  applied_changes: Record<string, { before: unknown; after: unknown }>
  disclaimer: string
}

export interface ChatResponse {
  answer: string
  intent: string
  data_points: Record<string, unknown>
  suggested_followups: string[]
  source_note: string
}

export interface DatasetSummary {
  id: number
  profile_id?: number
  name: string
  filename: string | null
  domain: string
  source_type: string
  source_description: string | null
  is_synthetic: boolean
  is_active: boolean
  row_count: number
  column_count: number
  duplicates_removed: number
  missing_values_handled: number
  has_churn_labels: boolean
  has_timestamps?: boolean
  target_column?: string | null
  id_column?: string | null
  timestamp_column?: string | null
  actual_churn_rate: number | null
  validation_summary: Record<string, unknown> | null
  training_warning?: string | null
  created_at: string
}

export interface SegmentSummary {
  id: number
  dataset_id: number
  cluster_index: number
  name: string
  description: string
  customer_count: number
  avg_tenure: number
  avg_monthly_charges: number
  actual_churn_rate: number | null
  avg_predicted_churn_prob: number | null
  dominant_contract: string | null
  dominant_internet: string | null
  summary_metrics?: Record<string, number>
}

export interface ModelMetricsItem {
  id?: number
  version_tag: string
  algorithm: string
  display_name: string
  is_active?: boolean
  accuracy: number
  precision: number
  recall: number
  f1_score: number
  roc_auc: number
  pr_auc: number | null
  selection_score?: number
  confusion_matrix: number[][]
  explainer_type: string | null
  input_schema?: InputSchemaField[]
  global_importance?: GlobalImportanceItem[]
  created_at?: string
}

export interface ModelsMetricsResponse {
  profile_id?: number
  active_model: ModelMetricsItem | null
  latest_run: {
    id: number
    dataset_id: number
    selection_metric: string
    selected_algorithm: string
    selected_version_tag: string
    train_rows: number
    test_rows: number
    test_size: number
    is_synthetic_data: boolean
    duration_seconds: number
    comparison_metrics: ModelMetricsItem[]
    created_at: string
  } | null
  history: {
    id: number
    status: string
    selected_algorithm: string
    selected_version_tag: string
    train_rows: number
    test_rows: number
    is_synthetic_data: boolean
    duration_seconds: number
    created_at: string
  }[]
  xgboost_available: boolean
  shap_available: boolean
}

import type {
  ChatResponse,
  CompanyProfile,
  CustomerDetail,
  CustomersResponse,
  DashboardSummary,
  DatasetInspectionResult,
  DatasetSummary,
  ExplanationResponse,
  HealthResponse,
  IndustryKey,
  ModelsMetricsResponse,
  PredictionResult,
  RetentionAdviceResponse,
  SegmentSummary,
  SimulatorResponse,
} from '../types'

const BASE_URL = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || ''

let currentProfileId: number | null = (() => {
  try {
    const saved = localStorage.getItem('cg-profile-id')
    return saved && /^\d+$/.test(saved) ? Number(saved) : null
  } catch {
    return null
  }
})()

function profileHeaders(extra?: HeadersInit): HeadersInit {
  const headers: Record<string, string> = {}
  if (currentProfileId !== null) {
    headers['X-Profile-Id'] = String(currentProfileId)
  }
  if (extra) {
    Object.entries(extra as Record<string, string>).forEach(([k, v]) => {
      headers[k] = v
    })
  }
  return headers
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${BASE_URL}${path}`
  const res = await fetch(url, {
    ...init,
    headers: profileHeaders(init?.headers),
  })
  if (!res.ok) {
    let detail = `Request failed (${res.status})`
    try {
      const data = await res.json()
      if (typeof data?.detail === 'string') detail = data.detail
    } catch {
      // ignore json parse error
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

function appendProfileQuery(url: string): string {
  if (currentProfileId === null) return url
  return `${url}${url.includes('?') ? '&' : '?'}profile_id=${currentProfileId}`
}

export const api = {
  setActiveProfileId: (id: number | null) => {
    currentProfileId = id
  },
  getActiveProfileId: () => currentProfileId,

  getProfiles: () => request<CompanyProfile[]>('/api/profiles'),
  createProfile: (payload: { name: string; industry: IndustryKey; description?: string }) =>
    request<CompanyProfile>('/api/profiles', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  deleteProfile: (profileId: number) =>
    request<{ deleted: boolean }>(`/api/profiles/${profileId}`, { method: 'DELETE' }),

  getHealth: () => request<HealthResponse>('/api/health'),
  getDashboardSummary: () => request<DashboardSummary>('/api/dashboard/summary'),

  getCustomers: (params: Record<string, string | number | undefined>) => {
    const qs = new URLSearchParams()
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== '' && v !== 'All') qs.set(k, String(v))
    })
    return request<CustomersResponse>(`/api/customers?${qs.toString()}`)
  },

  getCustomerExportUrl: (params: { risk_category?: string; contract?: string; search?: string }) => {
    const qs = new URLSearchParams()
    Object.entries(params).forEach(([k, v]) => {
      if (v && v !== 'All') qs.set(k, v)
    })
    return appendProfileQuery(`${BASE_URL}/api/customers/export?${qs.toString()}`)
  },

  getReportExportUrl: (format: 'json' | 'csv') =>
    appendProfileQuery(`${BASE_URL}/api/reports/export?format=${format}`),

  getCustomerDetail: (customerId: string | number) => request<CustomerDetail>(`/api/customers/${customerId}`),

  getCustomerExplanation: (customerId: string | number) =>
    request<ExplanationResponse>(`/api/customers/${customerId}/explanation`),

  generateRetentionAdvice: (customerId: string | number, forceRefresh = false) =>
    request<RetentionAdviceResponse>(`/api/customers/${customerId}/retention-advice`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ force_refresh: forceRefresh }),
    }),

  predictSingle: (payload: { external_customer_id?: string; features: Record<string, unknown>; save_prediction?: boolean }) =>
    request<PredictionResult>('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  explainAdHoc: (payload: { external_customer_id?: string; features: Record<string, unknown> }) =>
    request<ExplanationResponse>('/api/predict/explanation', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  predictBatchCsv: (file: File) => {
    const form = new FormData()
    form.append('file', file)
    return request<{
      count: number
      model_version_tag: string
      risk_distribution: Record<string, number>
      predictions: {
        external_customer_id: string
        tenure: number | string | null
        contract: string
        monthly_charges: number
        churn_probability: number
        churn_probability_pct: number
        risk_category: string
      }[]
    }>('/api/predict/batch-csv', { method: 'POST', body: form })
  },

  simulateWhatIf: (payload: {
    customer_id?: number
    base_profile?: Record<string, unknown>
    modifications: Record<string, unknown>
  }) =>
    request<SimulatorResponse>('/api/simulator/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  chat: (message: string) =>
    request<ChatResponse>('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message }),
    }),

  getSegments: () => request<SegmentSummary[]>('/api/segments'),
  recomputeSegments: (nClusters = 4) =>
    request<SegmentSummary[]>(`/api/segments/recompute?n_clusters=${nClusters}`, { method: 'POST' }),

  getModelsMetrics: () => request<ModelsMetricsResponse>('/api/models/metrics'),
  trainModels: (payload?: {
    dataset_id?: number
    target_column?: string
    id_column?: string
    timestamp_column?: string
    excluded_columns?: string[]
    test_size?: number
    include_xgboost?: boolean
  }) =>
    request<Record<string, unknown>>('/api/models/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload ?? {}),
    }),

  getDatasets: () => request<DatasetSummary[]>('/api/datasets'),
  getDatasetTemplateUrl: (industry = 'telecom') =>
    `${BASE_URL}/api/datasets/template?industry=${encodeURIComponent(industry)}`,
  activateDataset: (datasetId: number) =>
    request<DatasetSummary>(`/api/datasets/${datasetId}/activate`, { method: 'POST' }),
  inspectDatasetCsv: (formData: FormData) =>
    request<DatasetInspectionResult>('/api/datasets/inspect', {
      method: 'POST',
      body: formData,
    }),
  generateSyntheticDataset: (payload: {
    industry?: IndustryKey
    n_rows: number
    name?: string
    activate: boolean
    auto_train: boolean
    seed: number
  }) =>
    request<DatasetSummary>('/api/datasets/generate-synthetic', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  uploadDataset: (formData: FormData) =>
    request<DatasetSummary>('/api/datasets/upload', {
      method: 'POST',
      body: formData,
    }),
}

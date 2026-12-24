import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Loader2, ShieldAlert, UploadCloud } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../services/api'
import { useProfile } from '../context/ProfileContext'
import type { ExplanationResponse, InputSchemaField, PredictionResult } from '../types'
import { EmptyState, ErrorBanner, InfoCallout, LoadingState, PageHeader, RiskBadge } from '../components/UI'

export function PredictPage() {
  const { activeProfile } = useProfile()
  const [tab, setTab] = useState<'single' | 'batch'>('single')
  const [schema, setSchema] = useState<InputSchemaField[]>([])
  const [externalId, setExternalId] = useState('NEW-CUSTOMER-001')
  const [values, setValues] = useState<Record<string, string | number>>({})
  const [modelTag, setModelTag] = useState<string | null>(null)
  const [schemaLoading, setSchemaLoading] = useState(true)

  const [result, setResult] = useState<PredictionResult | null>(null)
  const [explanation, setExplanation] = useState<ExplanationResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const [batchFile, setBatchFile] = useState<File | null>(null)
  const [batchResult, setBatchResult] = useState<{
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
  } | null>(null)

  useEffect(() => {
    setSchemaLoading(true)
    api
      .getModelsMetrics()
      .then((m) => {
        const am = m.active_model
        if (!am) {
          setSchema([])
          setModelTag(null)
          return
        }
        setModelTag(am.version_tag)
        const s = am.input_schema || []
        // If legacy v1 model has empty input_schema, fall back to IBM Telco canonical fields
        const effective: InputSchemaField[] =
          s.length > 0
            ? s
            : [
                { name: 'tenure', label: 'Tenure (months)', type: 'numeric', default: 4, min: 0, max: 72 },
                { name: 'monthly_charges', label: 'Monthly Charges ($)', type: 'numeric', default: 85.5, min: 0, max: 200 },
                { name: 'total_charges', label: 'Total Charges ($)', type: 'numeric', default: 342, min: 0, max: 10000 },
                { name: 'senior_citizen', label: 'Senior Citizen (0/1)', type: 'numeric', default: 0, min: 0, max: 1 },
                { name: 'contract', label: 'Contract', type: 'categorical', default: 'Month-to-month', options: ['Month-to-month', 'One year', 'Two year'] },
                { name: 'internet_service', label: 'Internet Service', type: 'categorical', default: 'Fiber optic', options: ['Fiber optic', 'DSL', 'No'] },
                { name: 'payment_method', label: 'Payment Method', type: 'categorical', default: 'Electronic check', options: ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'] },
                { name: 'online_security', label: 'Online Security', type: 'categorical', default: 'No', options: ['No', 'Yes', 'No internet service'] },
                { name: 'tech_support', label: 'Tech Support', type: 'categorical', default: 'No', options: ['No', 'Yes', 'No internet service'] },
                { name: 'paperless_billing', label: 'Paperless Billing', type: 'categorical', default: 'Yes', options: ['Yes', 'No'] },
                { name: 'partner', label: 'Partner', type: 'categorical', default: 'No', options: ['No', 'Yes'] },
                { name: 'dependents', label: 'Dependents', type: 'categorical', default: 'No', options: ['No', 'Yes'] },
              ]
        setSchema(effective)
        const defaults: Record<string, string | number> = {}
        effective.forEach((f) => {
          defaults[f.name] = f.default
        })
        setValues(defaults)
      })
      .catch((e) => setError(e.message))
      .finally(() => setSchemaLoading(false))
  }, [activeProfile?.id])

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault()
    setLoading(true)
    setError(null)
    try {
      const payload = { external_customer_id: externalId, features: values, save_prediction: true }
      const [pred, exp] = await Promise.all([api.predictSingle(payload), api.explainAdHoc(payload)])
      setResult(pred)
      setExplanation(exp)
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Prediction failed.')
    } finally {
      setLoading(false)
    }
  }

  const handleBatch = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!batchFile) return
    setLoading(true)
    setError(null)
    try {
      setBatchResult(await api.predictBatchCsv(batchFile))
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Batch scoring failed.')
    } finally {
      setLoading(false)
    }
  }

  if (schemaLoading) return <LoadingState message="Loading active model input schema..." />

  if (!modelTag) {
    return (
      <EmptyState
        title={`No trained model in "${activeProfile?.name}" yet`}
        description="Upload a historical labeled CSV dataset (or generate an industry synthetic dataset) to run AutoML training first."
        action={<Link to="/datasets" className="btn-primary">Open Datasets & AutoML Wizard</Link>}
      />
    )
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Churn Prediction Engine"
        description={`Schema-driven scoring for "${activeProfile?.name}" using active model ${modelTag}.`}
        actions={
          <div className="inline-flex rounded-lg border border-slate-200 dark:border-slate-800 p-1 bg-white dark:bg-slate-900">
            <button onClick={() => setTab('single')} className={`px-3 py-1.5 rounded-md text-xs font-medium ${tab === 'single' ? 'bg-brand-600 text-white' : 'text-slate-600 dark:text-slate-400'}`}>
              Single Record
            </button>
            <button onClick={() => setTab('batch')} className={`px-3 py-1.5 rounded-md text-xs font-medium ${tab === 'batch' ? 'bg-brand-600 text-white' : 'text-slate-600 dark:text-slate-400'}`}>
              Batch CSV Scoring
            </button>
          </div>
        }
      />

      {error && <ErrorBanner message={error} />}

      {tab === 'single' ? (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
          <form onSubmit={handlePredict} className="card p-6 xl:col-span-7 space-y-5">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold">Dynamic Model Features ({schema.length})</h2>
              <span className="text-[11px] font-mono text-slate-400">{activeProfile?.industry_label}</span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4 text-xs">
              <div>
                <label className="block font-medium text-slate-600 dark:text-slate-400 mb-1">Customer / Account ID</label>
                <input type="text" value={externalId} onChange={(e) => setExternalId(e.target.value)} className="input-field" />
              </div>

              {schema.map((field) => (
                <div key={field.name}>
                  <label className="block font-medium text-slate-600 dark:text-slate-400 mb-1 truncate" title={field.name}>
                    {field.label}
                  </label>
                  {field.type === 'categorical' && field.options && field.options.length > 0 ? (
                    <select
                      value={String(values[field.name] ?? field.default)}
                      onChange={(e) => setValues((prev) => ({ ...prev, [field.name]: e.target.value }))}
                      className="input-field"
                    >
                      {field.options.map((opt) => (
                        <option key={opt} value={opt}>{opt}</option>
                      ))}
                    </select>
                  ) : (
                    <input
                      type="number"
                      step="any"
                      value={values[field.name] ?? field.default}
                      onChange={(e) => setValues((prev) => ({ ...prev, [field.name]: Number(e.target.value) }))}
                      className="input-field"
                    />
                  )}
                </div>
              ))}
            </div>

            <div className="pt-2 flex justify-end">
              <button type="submit" disabled={loading} className="btn-primary">
                {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <ShieldAlert className="h-4 w-4" />}
                Predict Churn Probability
              </button>
            </div>
          </form>

          <div className="card p-6 xl:col-span-5 flex flex-col gap-4">
            <h2 className="text-sm font-semibold">Live Model Output</h2>
            {!result ? (
              <div className="flex-1 flex flex-col items-center justify-center text-center py-12 text-slate-500">
                <ShieldAlert className="h-10 w-10 mb-3 opacity-30" />
                <p className="text-sm">Submit customer attributes to calculate actual model probability and feature attributions.</p>
              </div>
            ) : (
              <div className="space-y-4">
                <div className="rounded-xl bg-slate-50 dark:bg-slate-900/70 p-5 text-center border border-slate-200 dark:border-slate-800">
                  <p className="text-xs font-medium uppercase tracking-wider text-slate-500">Predicted Churn Probability</p>
                  <p className="mt-2 text-5xl font-bold tracking-tight">{result.churn_probability_pct.toFixed(1)}%</p>
                  <div className="mt-3 flex justify-center"><RiskBadge risk={result.risk_category} /></div>
                  <p className="mt-3 text-[11px] font-mono text-slate-400">Model: {result.model_version_tag}</p>
                </div>

                {explanation && (
                  <>
                    <div className="h-60">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={explanation.all_contributions.slice(0, 8)} layout="vertical" margin={{ left: 10 }}>
                          <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.15} />
                          <XAxis type="number" tick={{ fontSize: 10 }} />
                          <YAxis type="category" dataKey="feature" width={125} tick={{ fontSize: 10 }} />
                          <ReferenceLine x={0} stroke="#64748b" />
                          <Tooltip formatter={(v: number) => [`${v > 0 ? '+' : ''}${v.toFixed(4)}`, 'Contribution']} contentStyle={{ borderRadius: '0.5rem', backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '12px' }} />
                          <Bar dataKey="contribution" radius={[3, 3, 3, 3]}>
                            {explanation.all_contributions.slice(0, 8).map((c, idx) => (
                              <Cell key={idx} fill={c.contribution >= 0 ? '#f43f5e' : '#10b981'} />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                    <InfoCallout tone={explanation.is_fallback ? 'warning' : 'info'}>{explanation.disclosure}</InfoCallout>
                  </>
                )}
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className="space-y-6">
          <form onSubmit={handleBatch} className="card p-6 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold">Batch CSV Scoring</h2>
                <p className="text-xs text-slate-500">Upload a CSV matching "{activeProfile?.name}" columns to score new customers without retraining.</p>
              </div>
              <a href={api.getDatasetTemplateUrl(activeProfile?.industry || 'telecom')} download className="btn-secondary text-xs">
                Download Template CSV
              </a>
            </div>
            <label className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 dark:border-slate-700 p-8 cursor-pointer hover:border-brand-500 transition">
              <UploadCloud className="h-8 w-8 text-slate-400 mb-2" />
              <span className="text-sm font-medium">{batchFile ? batchFile.name : 'Click to choose a CSV file'}</span>
              <input type="file" accept=".csv" className="hidden" onChange={(e) => setBatchFile(e.target.files?.[0] || null)} />
            </label>
            <div className="flex justify-end">
              <button type="submit" disabled={!batchFile || loading} className="btn-primary">
                {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <ShieldAlert className="h-4 w-4" />}
                Score Uploaded CSV
              </button>
            </div>
          </form>

          {batchResult && (
            <div className="card p-6 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold">Scored {batchResult.count.toLocaleString()} records ({batchResult.model_version_tag})</h3>
                <div className="flex gap-2 text-xs">
                  {Object.entries(batchResult.risk_distribution).map(([k, v]) => (
                    <span key={k} className="rounded-md bg-slate-100 dark:bg-slate-800 px-2.5 py-1 font-medium">{k}: {v}</span>
                  ))}
                </div>
              </div>
              <div className="overflow-x-auto max-h-96">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-slate-50 dark:bg-slate-900 border-b border-slate-200 dark:border-slate-800 text-slate-500">
                    <tr>
                      <th className="py-2 px-3">Customer ID</th>
                      <th className="py-2 px-3">Plan / Segment</th>
                      <th className="py-2 px-3 text-right">Predicted Risk</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {batchResult.predictions.map((p, i) => (
                      <tr key={i}>
                        <td className="py-2 px-3 font-mono">{p.external_customer_id}</td>
                        <td className="py-2 px-3">{p.contract}</td>
                        <td className="py-2 px-3 text-right"><RiskBadge risk={p.risk_category} prob={p.churn_probability} /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

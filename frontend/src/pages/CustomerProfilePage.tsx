import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { ArrowLeft, Copy, RefreshCw, Sliders, Sparkles, Check } from 'lucide-react'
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
import type { CustomerDetail, ExplanationResponse, RetentionAdviceResponse } from '../types'
import { ErrorBanner, InfoCallout, LoadingState, PageHeader, RiskBadge } from '../components/UI'

export function CustomerProfilePage() {
  const { customerId } = useParams<{ customerId: string }>()
  const [customer, setCustomer] = useState<CustomerDetail | null>(null)
  const [explanation, setExplanation] = useState<ExplanationResponse | null>(null)
  const [advice, setAdvice] = useState<RetentionAdviceResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [adviceLoading, setAdviceLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    if (!customerId) return
    setLoading(true)
    setError(null)
    Promise.all([
      api.getCustomerDetail(customerId),
      api.getCustomerExplanation(customerId),
    ])
      .then(([cust, exp]) => {
        setCustomer(cust)
        setExplanation(exp)
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [customerId])

  const handleGenerateAdvice = async (forceRefresh = false) => {
    if (!customerId) return
    setAdviceLoading(true)
    try {
      const res = await api.generateRetentionAdvice(customerId, forceRefresh)
      setAdvice(res)
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Failed to generate advice.')
    } finally {
      setAdviceLoading(false)
    }
  }

  const copyMessage = () => {
    if (!advice?.suggested_message) return
    navigator.clipboard.writeText(advice.suggested_message)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  if (loading) return <LoadingState message="Loading customer profile and SHAP explanation..." />
  if (error) return <ErrorBanner message={error} />
  if (!customer) return <ErrorBanner message="Customer not found." />

  const chartData = (explanation?.all_contributions || []).slice(0, 12).map((c) => ({
    name: `${c.feature}`,
    value: c.contribution,
    rawValue: String(c.value ?? 'N/A'),
  }))

  const probPct = ((explanation?.churn_probability ?? customer.predicted_churn_prob ?? 0) * 100).toFixed(1)

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
        <Link to="/customers" className="inline-flex items-center gap-1 hover:text-brand-500">
          <ArrowLeft className="h-3.5 w-3.5" /> Back to Customer Explorer
        </Link>
      </div>

      <PageHeader
        title={`Customer ${customer.external_customer_id}`}
        description={`${customer.contract} · ${customer.tenure} months tenure · $${(customer.monthly_charges ?? 0).toFixed(2)}/month`}
        badge={
          <div className="flex items-center gap-2">
            <RiskBadge risk={explanation?.risk_category ?? customer.predicted_risk_category} prob={explanation?.churn_probability ?? customer.predicted_churn_prob} />
            {customer.is_synthetic && (
              <span className="rounded-full bg-amber-500/15 border border-amber-500/30 px-2 py-0.5 text-xs text-amber-700 dark:text-amber-300">
                Synthetic
              </span>
            )}
          </div>
        }
        actions={
          <>
            <Link to={`/simulator?customerId=${customer.id}`} className="btn-secondary">
              <Sliders className="h-4 w-4" /> Simulate What-If
            </Link>
            <button
              onClick={() => handleGenerateAdvice(true)}
              disabled={adviceLoading}
              className="btn-primary"
            >
              {adviceLoading ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
              {advice ? 'Refresh Retention Plan' : 'Generate Retention Plan'}
            </button>
          </>
        }
      />

      {/* Top Snapshot Cards */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <div className="card p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">Churn Probability</p>
          <p className="mt-2 text-3xl font-bold text-slate-900 dark:text-white">{probPct}%</p>
          <div className="mt-2 h-2 w-full rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
            <div
              className={`h-full rounded-full transition-all ${
                Number(probPct) >= 75
                  ? 'bg-rose-500'
                  : Number(probPct) >= 50
                  ? 'bg-orange-500'
                  : Number(probPct) >= 30
                  ? 'bg-amber-500'
                  : 'bg-emerald-500'
              }`}
              style={{ width: `${Math.min(100, Number(probPct))}%` }}
            />
          </div>
        </div>
        <div className="card p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">Monthly / Total Spend</p>
          <p className="mt-2 text-2xl font-bold text-slate-900 dark:text-white">
            ${(customer.monthly_charges ?? 0).toFixed(2)}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Total lifetime: ${(customer.total_charges ?? 0).toLocaleString(undefined, { maximumFractionDigits: 2 })}
          </p>
        </div>
        <div className="card p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">Segment & Tenure</p>
          <p className="mt-2 text-base font-bold text-slate-900 dark:text-white truncate">
            {customer.segment_name || 'Unassigned'}
          </p>
          <p className="mt-1 text-xs text-slate-500">{customer.tenure} months active</p>
        </div>
        <div className="card p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">Historical Label</p>
          <p className="mt-2 text-2xl font-bold text-slate-900 dark:text-white">
            {customer.actual_churn === 1 ? 'Churned' : customer.actual_churn === 0 ? 'Retained' : 'Unlabeled'}
          </p>
          <p className="mt-1 text-xs text-slate-500">Actual dataset outcome</p>
        </div>
      </div>

      {/* SHAP Explainability Section */}
      {explanation && (
        <div className="card p-6 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900 dark:text-white">
                Explainable AI — SHAP Feature Contributions
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Positive bars (red) push churn probability higher; negative bars (green) push it lower.
              </p>
            </div>
            <span className="rounded-md bg-slate-100 dark:bg-slate-800 px-2.5 py-1 text-xs font-mono text-slate-600 dark:text-slate-300">
              {explanation.explainer_type}
            </span>
          </div>

          <InfoCallout tone={explanation.is_fallback ? 'warning' : 'info'}>
            {explanation.disclosure}
          </InfoCallout>

          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} layout="vertical" margin={{ left: 20, right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.15} />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="name" width={145} tick={{ fontSize: 11 }} />
                <ReferenceLine x={0} stroke="#64748b" />
                <Tooltip
                  formatter={(v: number, _n, props) => [
                    `${v > 0 ? '+' : ''}${v.toFixed(4)} (value: ${props.payload.rawValue})`,
                    'SHAP Contribution',
                  ]}
                  contentStyle={{
                    borderRadius: '0.75rem',
                    border: '1px solid #334155',
                    backgroundColor: '#0f172a',
                    color: '#f8fafc',
                    fontSize: '12px',
                  }}
                />
                <Bar isAnimationActive={false} dataKey="value" radius={[4, 4, 4, 4]}>
                  {chartData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.value >= 0 ? '#f43f5e' : '#10b981'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
            <div className="rounded-lg border border-rose-500/20 bg-rose-500/5 p-4">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-rose-600 dark:text-rose-400 mb-2">
                Factors Increasing Churn Risk
              </h3>
              <ul className="space-y-1.5 text-xs">
                {explanation.top_risk_factors.length === 0 ? (
                  <li className="text-slate-500">No strong upward risk drivers detected.</li>
                ) : (
                  explanation.top_risk_factors.map((f) => (
                    <li key={f.raw_feature} className="flex items-center justify-between gap-2">
                      <span className="text-slate-700 dark:text-slate-200">
                        <strong>{f.feature}</strong>: {String(f.value)}
                      </span>
                      <span className="font-mono font-semibold text-rose-600 dark:text-rose-400">
                        +{f.contribution.toFixed(3)}
                      </span>
                    </li>
                  ))
                )}
              </ul>
            </div>

            <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 p-4">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-emerald-600 dark:text-emerald-400 mb-2">
                Factors Decreasing Churn Risk
              </h3>
              <ul className="space-y-1.5 text-xs">
                {explanation.top_protective_factors.length === 0 ? (
                  <li className="text-slate-500">No strong protective drivers detected.</li>
                ) : (
                  explanation.top_protective_factors.map((f) => (
                    <li key={f.raw_feature} className="flex items-center justify-between gap-2">
                      <span className="text-slate-700 dark:text-slate-200">
                        <strong>{f.feature}</strong>: {String(f.value)}
                      </span>
                      <span className="font-mono font-semibold text-emerald-600 dark:text-emerald-400">
                        {f.contribution.toFixed(3)}
                      </span>
                    </li>
                  ))
                )}
              </ul>
            </div>
          </div>
        </div>
      )}

      {/* AI Retention Advisor Card */}
      <div className="card p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900 dark:text-white flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-brand-500" />
              Retention Strategy & Outreach Plan
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Grounded strictly in ML probability and SHAP attributions.
            </p>
          </div>
          {advice && (
            <span
              className={`rounded-full px-2.5 py-0.5 text-xs font-medium border ${
                advice.generation_mode === 'openai'
                  ? 'bg-indigo-500/15 text-indigo-600 dark:text-indigo-300 border-indigo-500/30'
                  : 'bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/30'
              }`}
            >
              {advice.generation_mode === 'openai'
                ? `Generated via OpenAI (${advice.llm_model})`
                : 'Deterministic Rule-Based Fallback'}
            </span>
          )}
        </div>

        {!advice ? (
          <div className="rounded-lg border border-dashed border-slate-300 dark:border-slate-700 p-6 text-center">
            <p className="text-sm text-slate-600 dark:text-slate-300">
              Generate a personalized retention brief, outreach message, and follow-up checklist for this customer.
            </p>
            <button onClick={() => handleGenerateAdvice(false)} disabled={adviceLoading} className="btn-primary mt-3">
              {adviceLoading ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
              Generate Retention Plan
            </button>
          </div>
        ) : (
          <div className="space-y-4">
            <div className="rounded-lg bg-slate-50 dark:bg-slate-900/60 p-4 text-sm space-y-2">
              <p className="font-medium text-slate-900 dark:text-white">{advice.risk_summary}</p>
              <p className="text-slate-600 dark:text-slate-300">{advice.risk_factors_explanation}</p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-4">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                  Recommended Actions
                </h3>
                <ul className="space-y-2 text-sm text-slate-700 dark:text-slate-200 list-disc pl-4">
                  {advice.recommendations.map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                </ul>
              </div>

              <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-4">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                  Follow-up Checklist
                </h3>
                <ul className="space-y-2 text-sm text-slate-700 dark:text-slate-200 list-disc pl-4">
                  {advice.follow_up_actions.map((a, i) => (
                    <li key={i}>{a}</li>
                  ))}
                </ul>
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-4">
              <div className="flex items-center justify-between mb-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Suggested Communication Draft
                </h3>
                <button onClick={copyMessage} className="btn-secondary py-1 px-2.5 text-xs">
                  {copied ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : <Copy className="h-3.5 w-3.5" />}
                  {copied ? 'Copied' : 'Copy'}
                </button>
              </div>
              <pre className="whitespace-pre-wrap font-sans text-sm text-slate-700 dark:text-slate-200 leading-relaxed">
                {advice.suggested_message}
              </pre>
            </div>

            <InfoCallout tone="warning">{advice.disclaimer}</InfoCallout>
          </div>
        )}
      </div>

      {/* Full Account Attributes (supports any industry schema) */}
      <div className="card p-6">
        <h2 className="text-sm font-semibold text-slate-900 dark:text-white mb-4">
          Full Customer Attributes
        </h2>
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3 text-xs">
          {(customer.extra_features && Object.keys(customer.extra_features).length > 0
            ? Object.entries(customer.extra_features).map(([k, v]) => [k.replace(/_/g, ' '), v === null ? '—' : String(v)])
            : [
                ['Gender', customer.gender],
                ['Senior Citizen', customer.senior_citizen ? 'Yes' : 'No'],
                ['Partner', customer.partner],
                ['Dependents', customer.dependents],
                ['Phone Service', customer.phone_service],
                ['Multiple Lines', customer.multiple_lines],
                ['Internet Service', customer.internet_service],
                ['Online Security', customer.online_security],
                ['Online Backup', customer.online_backup],
                ['Device Protection', customer.device_protection],
                ['Tech Support', customer.tech_support],
                ['Streaming TV', customer.streaming_tv],
                ['Streaming Movies', customer.streaming_movies],
                ['Paperless Billing', customer.paperless_billing],
                ['Payment Method', customer.payment_method],
              ]
          ).map(([k, v]) => (
            <div key={String(k)} className="rounded-lg bg-slate-50 dark:bg-slate-900/50 p-3">
              <div className="text-slate-500 dark:text-slate-400 capitalize">{k}</div>
              <div className="mt-1 font-medium text-slate-900 dark:text-white truncate" title={String(v ?? '—')}>{v ?? '—'}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

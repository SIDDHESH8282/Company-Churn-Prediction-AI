import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Check, Copy, RefreshCw, Sparkles } from 'lucide-react'
import { api } from '../services/api'
import type { CustomerListItem, RetentionAdviceResponse } from '../types'
import { ErrorBanner, InfoCallout, LoadingState, PageHeader, RiskBadge } from '../components/UI'

export function AdvisorPage() {
  const [customers, setCustomers] = useState<CustomerListItem[]>([])
  const [selectedId, setSelectedId] = useState<number | null>(null)
  const [advice, setAdvice] = useState<RetentionAdviceResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [generating, setGenerating] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    api
      .getCustomers({ page: 1, page_size: 25, sort_by: 'predicted_churn_prob', sort_dir: 'desc' })
      .then((res) => {
        setCustomers(res.items)
        if (res.items.length > 0) setSelectedId(res.items[0].id)
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  const runAdvisor = async (id: number, force = false) => {
    setSelectedId(id)
    setGenerating(true)
    setError(null)
    try {
      const res = await api.generateRetentionAdvice(id, force)
      setAdvice(res)
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Failed to generate retention recommendation.')
    } finally {
      setGenerating(false)
    }
  }

  useEffect(() => {
    if (selectedId && !advice) {
      runAdvisor(selectedId, false)
    }
  }, [selectedId])

  const copyMsg = () => {
    if (!advice?.suggested_message) return
    navigator.clipboard.writeText(advice.suggested_message)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  if (loading) return <LoadingState message="Loading prioritized high-risk retention queue..." />

  return (
    <div className="space-y-6">
      <PageHeader
        title="AI Retention Advisor"
        description="Select a prioritized at-risk customer to generate grounded retention recommendations and outreach drafts."
      />

      {error && <ErrorBanner message={error} />}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Queue Sidebar */}
        <div className="card lg:col-span-4 overflow-hidden flex flex-col max-h-[680px]">
          <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/50">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Top At-Risk Queue (25)
            </h2>
          </div>
          <div className="divide-y divide-slate-100 dark:divide-slate-800 overflow-y-auto">
            {customers.map((c) => {
              const active = c.id === selectedId
              return (
                <button
                  key={c.id}
                  onClick={() => runAdvisor(c.id, false)}
                  className={`w-full text-left px-4 py-3 transition hover:bg-slate-50 dark:hover:bg-slate-800/50 ${
                    active ? 'bg-brand-50 dark:bg-brand-500/15 border-l-2 border-brand-500' : ''
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-semibold text-slate-900 dark:text-white">
                      {c.external_customer_id}
                    </span>
                    <RiskBadge risk={c.predicted_risk_category} prob={c.predicted_churn_prob} />
                  </div>
                  <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                    {c.contract} · {c.tenure} mo · ${(c.monthly_charges ?? 0).toFixed(2)}/mo
                  </p>
                </button>
              )
            })}
          </div>
        </div>

        {/* Advice Canvas */}
        <div className="card p-6 lg:col-span-8 space-y-5">
          {generating ? (
            <LoadingState message="Synthesizing grounded retention strategy from ML prediction + SHAP factors..." />
          ) : !advice ? (
            <div className="py-16 text-center text-slate-500 text-sm">
              Select a customer from the queue to generate advice.
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2">
                    <h2 className="text-lg font-bold text-slate-900 dark:text-white font-mono">
                      {advice.external_customer_id}
                    </h2>
                    <RiskBadge risk={advice.risk_category} prob={advice.churn_probability} />
                  </div>
                  <p className="mt-0.5 text-xs text-slate-500">
                    Model: {advice.model_version_tag} · Mode:{' '}
                    <strong>
                      {advice.generation_mode === 'openai'
                        ? `OpenAI (${advice.llm_model})`
                        : 'Deterministic Rule-Based Fallback'}
                    </strong>
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <Link to={`/customers/${advice.customer_id}`} className="btn-secondary text-xs">
                    View SHAP Profile
                  </Link>
                  <button onClick={() => runAdvisor(advice.customer_id, true)} className="btn-primary text-xs">
                    <RefreshCw className="h-3.5 w-3.5" /> Regenerate
                  </button>
                </div>
              </div>

              <div className="rounded-xl bg-slate-50 dark:bg-slate-900/60 border border-slate-200 dark:border-slate-800 p-4 space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                  <Sparkles className="h-3.5 w-3.5 text-brand-500" /> Executive Risk Summary
                </h3>
                <p className="text-sm font-medium text-slate-900 dark:text-white">{advice.risk_summary}</p>
                <p className="text-sm text-slate-600 dark:text-slate-300">{advice.risk_factors_explanation}</p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-4">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
                    Personalized Recommendations
                  </h3>
                  <ul className="space-y-2.5 text-sm text-slate-700 dark:text-slate-200">
                    {advice.recommendations.map((rec, i) => (
                      <li key={i} className="flex gap-2">
                        <span className="mt-1 h-1.5 w-1.5 rounded-full bg-brand-500 shrink-0" />
                        <span>{rec}</span>
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-4">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
                    Follow-Up Actions
                  </h3>
                  <ul className="space-y-2.5 text-sm text-slate-700 dark:text-slate-200">
                    {advice.follow_up_actions.map((act, i) => (
                      <li key={i} className="flex gap-2">
                        <span className="mt-0.5 text-xs font-bold text-emerald-500">{i + 1}.</span>
                        <span>{act}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-4">
                <div className="flex items-center justify-between mb-2">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Suggested Customer Outreach Message
                  </h3>
                  <button onClick={copyMsg} className="btn-secondary py-1 px-2.5 text-xs">
                    {copied ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : <Copy className="h-3.5 w-3.5" />}
                    {copied ? 'Copied' : 'Copy draft'}
                  </button>
                </div>
                <pre className="whitespace-pre-wrap font-sans text-sm text-slate-700 dark:text-slate-200 leading-relaxed">
                  {advice.suggested_message}
                </pre>
              </div>

              <InfoCallout tone="warning">{advice.disclaimer}</InfoCallout>
            </>
          )}
        </div>
      </div>
    </div>
  )
}

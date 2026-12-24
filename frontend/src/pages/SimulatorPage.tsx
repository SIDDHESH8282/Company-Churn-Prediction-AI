import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { ArrowDownRight, ArrowUpRight, Loader2, RotateCcw, Sliders } from 'lucide-react'
import { api } from '../services/api'
import { useProfile } from '../context/ProfileContext'
import type { CustomerDetail, CustomerListItem, InputSchemaField, SimulatorResponse } from '../types'
import { EmptyState, ErrorBanner, InfoCallout, LoadingState, PageHeader, RiskBadge } from '../components/UI'

export function SimulatorPage() {
  const { activeProfile } = useProfile()
  const [params] = useSearchParams()
  const initialCustId = params.get('customerId')

  const [customerList, setCustomerList] = useState<CustomerListItem[]>([])
  const [selectedId, setSelectedId] = useState<number | null>(initialCustId ? Number(initialCustId) : null)
  const [baseCustomer, setBaseCustomer] = useState<CustomerDetail | null>(null)
  const [schema, setSchema] = useState<InputSchemaField[]>([])
  const [mods, setMods] = useState<Record<string, string | number>>({})

  const [simResult, setSimResult] = useState<SimulatorResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    setLoading(true)
    Promise.all([
      api.getCustomers({ page: 1, page_size: 40, sort_by: 'predicted_churn_prob', sort_dir: 'desc' }),
      api.getModelsMetrics(),
    ])
      .then(([custRes, modelRes]) => {
        setCustomerList(custRes.items)
        if (!selectedId && custRes.items.length > 0) setSelectedId(custRes.items[0].id)
        const s = modelRes.active_model?.input_schema || []
        const effective: InputSchemaField[] =
          s.length > 0
            ? s
            : [
                { name: 'monthly_charges', label: 'Monthly Charges ($)', type: 'numeric', default: 70, min: 18, max: 125 },
                { name: 'tenure', label: 'Tenure (months)', type: 'numeric', default: 12, min: 1, max: 72 },
                { name: 'contract', label: 'Contract Type', type: 'categorical', default: 'Month-to-month', options: ['Month-to-month', 'One year', 'Two year'] },
                { name: 'internet_service', label: 'Internet Service', type: 'categorical', default: 'Fiber optic', options: ['Fiber optic', 'DSL', 'No'] },
                { name: 'payment_method', label: 'Payment Method', type: 'categorical', default: 'Electronic check', options: ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'] },
                { name: 'tech_support', label: 'Tech Support', type: 'categorical', default: 'No', options: ['No', 'Yes', 'No internet service'] },
              ]
        setSchema(effective.slice(0, 8))
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [activeProfile?.id])

  useEffect(() => {
    if (!selectedId) return
    api
      .getCustomerDetail(selectedId)
      .then((c) => {
        setBaseCustomer(c)
        const initMods: Record<string, string | number> = {}
        const merged = { ...(c as unknown as Record<string, unknown>), ...(c.extra_features || {}) }
        schema.forEach((f) => {
          const val = merged[f.name]
          initMods[f.name] = val !== undefined && val !== null ? (f.type === 'numeric' ? Number(val) : String(val)) : f.default
        })
        setMods(initMods)
        setSimResult(null)
      })
      .catch((e) => setError(e.message))
  }, [selectedId, schema])

  const runSimulation = async () => {
    if (!baseCustomer) return
    setRunning(true)
    setError(null)
    try {
      setSimResult(await api.simulateWhatIf({ customer_id: baseCustomer.id, modifications: mods }))
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Simulation failed.')
    } finally {
      setRunning(false)
    }
  }

  const resetInputs = () => {
    if (!baseCustomer) return
    const merged = { ...(baseCustomer as unknown as Record<string, unknown>), ...(baseCustomer.extra_features || {}) }
    const initMods: Record<string, string | number> = {}
    schema.forEach((f) => {
      const val = merged[f.name]
      initMods[f.name] = val !== undefined && val !== null ? (f.type === 'numeric' ? Number(val) : String(val)) : f.default
    })
    setMods(initMods)
    setSimResult(null)
  }

  if (loading) return <LoadingState message="Loading customer baseline profiles..." />
  if (customerList.length === 0) {
    return (
      <EmptyState
        title="No scored customers available for simulation"
        description="Upload a dataset and run AutoML training for this profile first."
        action={<Link to="/datasets" className="btn-primary">Open Datasets & AutoML Wizard</Link>}
      />
    )
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="What-if Scenario Simulator"
        description={`Adjust features dynamically for "${activeProfile?.name}" and evaluate impact through the trained AutoML pipeline.`}
      />

      <InfoCallout tone="warning">
        <strong>Hypothetical model scenarios only:</strong> Deltas reflect statistical correlations learned by this profile's ML model — they are <strong>not</strong> causal guarantees.
      </InfoCallout>

      {error && <ErrorBanner message={error} />}

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div className="card p-6 xl:col-span-7 space-y-5">
          <div>
            <label className="block text-xs font-semibold uppercase tracking-wider text-slate-500 mb-1.5">
              Baseline Customer Record
            </label>
            <select value={selectedId ?? ''} onChange={(e) => setSelectedId(Number(e.target.value))} className="input-field">
              {customerList.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.external_customer_id} — {((c.predicted_churn_prob ?? 0) * 100).toFixed(1)}% predicted risk
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2">
            {schema.map((field) => (
              <div key={field.name}>
                <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                  {field.label}
                </label>
                {field.type === 'categorical' && field.options && field.options.length > 0 ? (
                  <select
                    value={String(mods[field.name] ?? field.default)}
                    onChange={(e) => setMods((p) => ({ ...p, [field.name]: e.target.value }))}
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
                    value={mods[field.name] ?? field.default}
                    onChange={(e) => setMods((p) => ({ ...p, [field.name]: Number(e.target.value) }))}
                    className="input-field"
                  />
                )}
              </div>
            ))}
          </div>

          <div className="flex items-center justify-end gap-2 pt-3 border-t border-slate-200 dark:border-slate-800">
            <button onClick={resetInputs} className="btn-secondary"><RotateCcw className="h-4 w-4" /> Reset</button>
            <button onClick={runSimulation} disabled={running} className="btn-primary">
              {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sliders className="h-4 w-4" />}
              Run Scenario Prediction
            </button>
          </div>
        </div>

        <div className="card p-6 xl:col-span-5 flex flex-col gap-5">
          <h2 className="text-sm font-semibold">Scenario Comparison</h2>
          {!simResult ? (
            <div className="flex-1 flex flex-col items-center justify-center text-center py-12 text-slate-500 text-sm">
              <Sliders className="h-10 w-10 opacity-25 mb-3" />
              Modify attributes and click <strong>Run Scenario Prediction</strong>.
            </div>
          ) : (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-3">
                <div className="rounded-xl bg-slate-50 dark:bg-slate-900/70 border border-slate-200 dark:border-slate-800 p-4 text-center">
                  <p className="text-[11px] uppercase font-semibold text-slate-500">Original</p>
                  <p className="mt-1.5 text-3xl font-bold">{(simResult.original_probability * 100).toFixed(1)}%</p>
                  <div className="mt-2 flex justify-center"><RiskBadge risk={simResult.original_risk_category} /></div>
                </div>
                <div className="rounded-xl bg-brand-50/70 dark:bg-brand-500/10 border border-brand-300 dark:border-brand-700/60 p-4 text-center">
                  <p className="text-[11px] uppercase font-semibold text-brand-600 dark:text-brand-300">Scenario</p>
                  <p className="mt-1.5 text-3xl font-bold">{(simResult.scenario_probability * 100).toFixed(1)}%</p>
                  <div className="mt-2 flex justify-center"><RiskBadge risk={simResult.scenario_risk_category} /></div>
                </div>
              </div>
              <div className={`rounded-xl p-4 flex items-center justify-between border ${simResult.difference_pct_points <= 0 ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-700 dark:text-emerald-300' : 'bg-rose-500/10 border-rose-500/30 text-rose-700 dark:text-rose-300'}`}>
                <span className="text-xs font-semibold uppercase tracking-wider">Probability Delta</span>
                <span className="inline-flex items-center gap-1 text-xl font-bold">
                  {simResult.difference_pct_points <= 0 ? <ArrowDownRight className="h-5 w-5" /> : <ArrowUpRight className="h-5 w-5" />}
                  {simResult.difference_pct_points > 0 ? '+' : ''}{simResult.difference_pct_points.toFixed(1)} pts
                </span>
              </div>
              <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-4 space-y-2 text-xs">
                <p className="font-semibold">Applied Changes</p>
                {Object.keys(simResult.applied_changes).length === 0 ? (
                  <p className="text-slate-500">No attributes modified from baseline.</p>
                ) : (
                  Object.entries(simResult.applied_changes).map(([k, ch]) => (
                    <div key={k} className="flex justify-between gap-2">
                      <span className="font-mono text-slate-500">{k}</span>
                      <span>
                        <span className="text-slate-400 line-through">{String(ch.before)}</span> → <strong>{String(ch.after)}</strong>
                      </span>
                    </div>
                  ))
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

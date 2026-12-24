import { useEffect, useState } from 'react'
import { Award, Loader2, Play } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../services/api'
import type { ModelsMetricsResponse } from '../types'
import { ErrorBanner, InfoCallout, LoadingState, PageHeader } from '../components/UI'

export function ModelsPage() {
  const [data, setData] = useState<ModelsMetricsResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [training, setTraining] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [message, setMessage] = useState<string | null>(null)

  const load = () => {
    setLoading(true)
    setError(null)
    api
      .getModelsMetrics()
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }

  useEffect(() => {
    load()
  }, [])

  const handleRetrain = async () => {
    setTraining(true)
    setError(null)
    setMessage(null)
    try {
      const res = await api.trainModels({ test_size: 0.2, include_xgboost: true })
      setMessage(
        `Retraining complete! Champion model: ${String(res.selected_version_tag)} (${String(res.duration_seconds)}s).`
      )
      load()
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Model retraining failed.')
    } finally {
      setTraining(false)
    }
  }

  if (loading) return <LoadingState message="Loading ML model metrics and SHAP global importance..." />
  if (error && !data) return <ErrorBanner message={error} onRetry={load} />

  const active = data?.active_model
  const comparison = data?.latest_run?.comparison_metrics || []
  const cm = active?.confusion_matrix || [[0, 0], [0, 0]]

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Performance & Versioning"
        description="Compare Logistic Regression, Random Forest, and XGBoost on stratified leak-free validation splits."
        actions={
          <button onClick={handleRetrain} disabled={training} className="btn-primary">
            {training ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            {training ? 'Training Models...' : 'Retrain All Models'}
          </button>
        }
      />

      {error && <ErrorBanner message={error} />}
      {message && <InfoCallout tone="success">{message}</InfoCallout>}

      {active ? (
        <div className="card p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div className="rounded-lg bg-emerald-500/15 p-2 text-emerald-600 dark:text-emerald-400">
                <Award className="h-5 w-5" />
              </div>
              <div>
                <h2 className="text-base font-bold">{active.display_name} (Active Champion)</h2>
                <p className="text-xs font-mono text-slate-500">
                  {active.version_tag} · Explainer: {active.explainer_type}
                </p>
              </div>
            </div>
            <div className="text-xs text-slate-500">
              Selection Criterion: <code>{data?.latest_run?.selection_metric}</code>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
            {[
              ['ROC-AUC', active.roc_auc.toFixed(4)],
              ['F1-Score', active.f1_score.toFixed(4)],
              ['Recall (Churn)', active.recall.toFixed(4)],
              ['Precision', active.precision.toFixed(4)],
              ['Accuracy', active.accuracy.toFixed(4)],
            ].map(([label, val]) => (
              <div key={label} className="rounded-lg bg-slate-50 dark:bg-slate-900/60 p-3.5 text-center border border-slate-200 dark:border-slate-800">
                <div className="text-[11px] uppercase font-medium text-slate-500">{label}</div>
                <div className="mt-1 text-xl font-bold text-slate-900 dark:text-white">{val}</div>
              </div>
            ))}
          </div>
        </div>
      ) : (
        <div className="card p-6 text-center text-sm text-slate-500">
          No trained AutoML model exists for this profile yet. Upload a labeled historical CSV dataset on the <strong>Datasets & Setup</strong> page or click <strong>Retrain All Models</strong> if a labeled dataset is already active.
        </div>
      )}

      {/* Comparison Table & Chart */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div className="card p-6 xl:col-span-7">
          <h2 className="text-sm font-semibold mb-1">Algorithm Validation Comparison</h2>
          <p className="text-xs text-slate-500 mb-4">
            Evaluated on {data?.latest_run?.test_rows?.toLocaleString()} held-out test records
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparison}>
                <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.15} />
                <XAxis dataKey="display_name" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                <Tooltip
                  contentStyle={{ borderRadius: '0.75rem', backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '12px' }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar isAnimationActive={false} dataKey="roc_auc" name="ROC-AUC" fill="#6366f1" radius={[4, 4, 0, 0]} />
                <Bar isAnimationActive={false} dataKey="f1_score" name="F1-Score" fill="#10b981" radius={[4, 4, 0, 0]} />
                <Bar isAnimationActive={false} dataKey="recall" name="Recall" fill="#f97316" radius={[4, 4, 0, 0]} />
                <Bar isAnimationActive={false} dataKey="precision" name="Precision" fill="#38bdf8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Confusion Matrix */}
        <div className="card p-6 xl:col-span-5 flex flex-col justify-between">
          <div>
            <h2 className="text-sm font-semibold mb-1">Confusion Matrix (Active Model)</h2>
            <p className="text-xs text-slate-500 mb-4">
              Held-out test set counts at threshold 0.50
            </p>
            <div className="grid grid-cols-3 gap-2 text-center text-xs">
              <div />
              <div className="font-semibold text-slate-500 pb-1">Pred Retained</div>
              <div className="font-semibold text-slate-500 pb-1">Pred Churned</div>

              <div className="flex items-center justify-end pr-2 font-semibold text-slate-500">Actual Retained</div>
              <div className="rounded-xl bg-emerald-500/15 border border-emerald-500/30 p-5">
                <div className="text-2xl font-bold text-emerald-700 dark:text-emerald-300">{cm[0]?.[0] ?? 0}</div>
                <div className="text-[10px] uppercase mt-1 text-emerald-600/80 dark:text-emerald-400/80">True Negative</div>
              </div>
              <div className="rounded-xl bg-amber-500/15 border border-amber-500/30 p-5">
                <div className="text-2xl font-bold text-amber-700 dark:text-amber-300">{cm[0]?.[1] ?? 0}</div>
                <div className="text-[10px] uppercase mt-1 text-amber-600/80 dark:text-amber-400/80">False Positive</div>
              </div>

              <div className="flex items-center justify-end pr-2 font-semibold text-slate-500">Actual Churned</div>
              <div className="rounded-xl bg-rose-500/15 border border-rose-500/30 p-5">
                <div className="text-2xl font-bold text-rose-700 dark:text-rose-300">{cm[1]?.[0] ?? 0}</div>
                <div className="text-[10px] uppercase mt-1 text-rose-600/80 dark:text-rose-400/80">False Negative</div>
              </div>
              <div className="rounded-xl bg-indigo-500/15 border border-indigo-500/30 p-5">
                <div className="text-2xl font-bold text-indigo-700 dark:text-indigo-300">{cm[1]?.[1] ?? 0}</div>
                <div className="text-[10px] uppercase mt-1 text-indigo-600/80 dark:text-indigo-400/80">True Positive</div>
              </div>
            </div>
          </div>
          <p className="mt-4 text-[11px] text-slate-500">
            XGBoost available: <strong>{data?.xgboost_available ? 'Yes' : 'No'}</strong> · SHAP available:{' '}
            <strong>{data?.shap_available ? 'Yes' : 'Fallback'}</strong>
          </p>
        </div>
      </div>

      {/* Global Feature Importance */}
      {active?.global_importance && active.global_importance.length > 0 && (
        <div className="card p-6">
          <h2 className="text-sm font-semibold mb-1">Global Feature Importance</h2>
          <p className="text-xs text-slate-500 mb-4">
            Computed via {active.explainer_type} across held-out validation samples
          </p>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={active.global_importance.slice(0, 12)} layout="vertical" margin={{ left: 25 }}>
                <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.15} />
                <XAxis type="number" unit="%" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={145} tick={{ fontSize: 11 }} />
                <Tooltip
                  formatter={(v: number) => [`${v}%`, 'Relative Importance']}
                  contentStyle={{ borderRadius: '0.75rem', backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '12px' }}
                />
                <Bar isAnimationActive={false} dataKey="importance_pct" fill="#6366f1" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  )
}

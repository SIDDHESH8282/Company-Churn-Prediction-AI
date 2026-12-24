import { useEffect, useState } from 'react'
import { RefreshCw } from 'lucide-react'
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
import type { SegmentSummary } from '../types'
import { EmptyState, ErrorBanner, LoadingState, PageHeader } from '../components/UI'

export function SegmentsPage() {
  const [segments, setSegments] = useState<SegmentSummary[]>([])
  const [nClusters, setNClusters] = useState(4)
  const [loading, setLoading] = useState(true)
  const [recomputing, setRecomputing] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const load = () => {
    setLoading(true)
    setError(null)
    api
      .getSegments()
      .then(setSegments)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }

  useEffect(() => {
    load()
  }, [])

  const recompute = async () => {
    setRecomputing(true)
    setError(null)
    try {
      const updated = await api.recomputeSegments(nClusters)
      setSegments(updated)
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Segmentation failed.')
    } finally {
      setRecomputing(false)
    }
  }

  if (loading) return <LoadingState message="Loading K-Means customer segments..." />

  const chartData = segments.map((s) => ({
    name: s.name.length > 22 ? s.name.slice(0, 22) + '…' : s.name,
    actual: s.actual_churn_rate !== null ? Number((s.actual_churn_rate * 100).toFixed(1)) : 0,
    predicted: s.avg_predicted_churn_prob !== null ? Number((s.avg_predicted_churn_prob * 100).toFixed(1)) : 0,
    customers: s.customer_count,
  }))

  return (
    <div className="space-y-6">
      <PageHeader
        title="Customer Segmentation"
        description="Unsupervised K-Means clustering on tenure, monthly spend, lifetime value, and contract commitment."
        actions={
          <>
            <select
              value={nClusters}
              onChange={(e) => setNClusters(Number(e.target.value))}
              className="input-field w-32 py-1.5 text-xs"
            >
              {[2, 3, 4, 5, 6].map((k) => (
                <option key={k} value={k}>
                  {k} Clusters
                </option>
              ))}
            </select>
            <button onClick={recompute} disabled={recomputing} className="btn-primary text-xs">
              <RefreshCw className={`h-3.5 w-3.5 ${recomputing ? 'animate-spin' : ''}`} />
              Re-run K-Means
            </button>
          </>
        }
      />

      {error && <ErrorBanner message={error} onRetry={load} />}

      {segments.length === 0 ? (
        <EmptyState
          title="No segments computed"
          description="Click Re-run K-Means above to cluster your active customer dataset."
        />
      ) : (
        <>
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
            {segments.map((s) => (
              <div key={s.id} className="card p-5 space-y-3">
                <div className="flex items-start justify-between gap-2">
                  <span className="rounded-md bg-brand-500/10 px-2 py-0.5 text-[11px] font-semibold text-brand-600 dark:text-brand-300">
                    Cluster #{s.cluster_index + 1}
                  </span>
                  <span className="text-xs font-medium text-slate-500">
                    {s.customer_count.toLocaleString()} customers
                  </span>
                </div>
                <h3 className="text-sm font-bold text-slate-900 dark:text-white leading-snug">
                  {s.name}
                </h3>
                <p className="text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
                  {s.description}
                </p>
                <div className="grid grid-cols-2 gap-2 pt-2 border-t border-slate-200 dark:border-slate-800 text-xs">
                  <div>
                    <div className="text-slate-400">Avg Tenure</div>
                    <div className="font-semibold">{s.avg_tenure} mo</div>
                  </div>
                  <div>
                    <div className="text-slate-400">Avg Spend</div>
                    <div className="font-semibold">${s.avg_monthly_charges.toFixed(2)}</div>
                  </div>
                  <div>
                    <div className="text-slate-400">Actual Churn</div>
                    <div className="font-semibold text-rose-600 dark:text-rose-400">
                      {s.actual_churn_rate !== null ? `${(s.actual_churn_rate * 100).toFixed(1)}%` : 'N/A'}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-400">Pred Risk</div>
                    <div className="font-semibold text-brand-600 dark:text-brand-400">
                      {s.avg_predicted_churn_prob !== null ? `${(s.avg_predicted_churn_prob * 100).toFixed(1)}%` : 'N/A'}
                    </div>
                  </div>
                </div>
              </div>
            ))}
          </div>

          <div className="card p-6">
            <h2 className="text-sm font-semibold mb-1">
              Actual vs Predicted Churn Rate by Segment (%)
            </h2>
            <p className="text-xs text-slate-500 mb-4">
              Validates cluster risk alignment with historical outcomes
            </p>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.15} />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                  <YAxis unit="%" tick={{ fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{
                      borderRadius: '0.75rem',
                      border: '1px solid #334155',
                      backgroundColor: '#0f172a',
                      color: '#f8fafc',
                      fontSize: '12px',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Bar isAnimationActive={false} dataKey="actual" name="Actual Churn %" fill="#f43f5e" radius={[4, 4, 0, 0]} />
                  <Bar isAnimationActive={false} dataKey="predicted" name="Avg Predicted %" fill="#6366f1" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </>
      )}
    </div>
  )
}

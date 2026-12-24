import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  AlertOctagon,
  AlertTriangle,
  ArrowRight,
  Award,
  DollarSign,
  Download,
  TrendingDown,
  Users,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../services/api'
import { useProfile } from '../context/ProfileContext'
import type { DashboardSummary } from '../types'
import {
  EmptyState,
  ErrorBanner,
  InfoCallout,
  KpiCard,
  LoadingState,
  PageHeader,
  RiskBadge,
} from '../components/UI'

const RISK_COLORS: Record<string, string> = {
  Low: '#10b981',
  Medium: '#f59e0b',
  High: '#f97316',
  Critical: '#f43f5e',
}

const ACTUAL_COLORS = ['#10b981', '#f43f5e']

export function OverviewPage() {
  const { activeProfile } = useProfile()
  const [data, setData] = useState<DashboardSummary | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const load = () => {
    setLoading(true)
    setError(null)
    api
      .getDashboardSummary()
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }

  useEffect(() => {
    load()
  }, [activeProfile?.id])

  if (loading) return <LoadingState message="Computing live churn metrics for active profile..." />
  if (error) return <ErrorBanner message={error} onRetry={load} />
  if (!data || !data.has_data) {
    return (
      <EmptyState
        title={`No dataset loaded for "${activeProfile?.name || 'this profile'}" yet`}
        description="Upload a historical customer CSV or generate a clearly labeled industry-specific synthetic cohort to train AutoML models automatically."
        action={
          <Link to="/datasets" className="btn-primary">
            Open Datasets & AutoML Wizard
          </Link>
        }
      />
    )
  }

  const { kpis, charts, dataset, active_model, top_high_risk_customers, has_churn_trend } = data

  return (
    <div className="space-y-6">
      <PageHeader
        title={`${activeProfile?.name || 'ChurnGuard AI'} — Overview`}
        description={`${activeProfile?.industry_label || dataset?.domain} · Dataset: ${dataset?.name} (${kpis.total_customers.toLocaleString()} customers).`}
        badge={
          dataset?.is_synthetic ? (
            <span className="rounded-full bg-amber-500/15 border border-amber-500/30 px-2.5 py-0.5 text-xs font-medium text-amber-700 dark:text-amber-300">
              Synthetic Data
            </span>
          ) : (
            <span className="rounded-full bg-emerald-500/15 border border-emerald-500/30 px-2.5 py-0.5 text-xs font-medium text-emerald-700 dark:text-emerald-300">
              Real Data
            </span>
          )
        }
        actions={
          <>
            <a href={api.getReportExportUrl('csv')} download className="btn-secondary text-xs">
              <Download className="h-3.5 w-3.5" /> Report CSV
            </a>
            <a href={api.getReportExportUrl('json')} download className="btn-secondary text-xs">
              <Download className="h-3.5 w-3.5" /> Report JSON
            </a>
            <Link to="/advisor" className="btn-primary text-xs">
              Retention Advisor
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </>
        }
      />

      {!active_model && (
        <InfoCallout tone="warning">
          No trained AutoML model is active for this profile yet. Upload a labeled historical CSV or train on the active dataset in{' '}
          <Link to="/datasets" className="underline font-semibold">Datasets & Setup</Link>.
        </InfoCallout>
      )}

      {/* KPI Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-4">
        <KpiCard
          label="Total Customers"
          value={kpis.total_customers.toLocaleString()}
          sublabel={kpis.avg_tenure !== null ? `Avg tenure/activity: ${kpis.avg_tenure}` : `${dataset?.column_count ?? 0} raw columns`}
          icon={<Users className="h-5 w-5" />}
          accent="indigo"
        />
        <KpiCard
          label="Actual Churn Rate"
          value={kpis.actual_churn_rate !== null ? `${kpis.actual_churn_rate}%` : 'Unlabeled'}
          sublabel={
            kpis.actual_churn_rate !== null
              ? `${kpis.actual_churn_count.toLocaleString()} churned · ${kpis.retained_count.toLocaleString()} retained`
              : 'No historical churn labels mapped'
          }
          icon={<TrendingDown className="h-5 w-5" />}
          accent="amber"
        />
        <KpiCard
          label="High-Risk Customers"
          value={kpis.high_risk_customers.toLocaleString()}
          sublabel="Predicted probability 50%–74%"
          icon={<AlertTriangle className="h-5 w-5" />}
          accent="orange"
        />
        <KpiCard
          label="Critical-Risk Customers"
          value={kpis.critical_risk_customers.toLocaleString()}
          sublabel="Predicted probability 75%–100%"
          icon={<AlertOctagon className="h-5 w-5" />}
          accent="rose"
        />
        <KpiCard
          label="Avg Value / Spend"
          value={kpis.avg_monthly_charges !== null ? `$${kpis.avg_monthly_charges.toFixed(2)}` : (kpis.avg_predicted_churn_rate !== null ? `${kpis.avg_predicted_churn_rate}% avg risk` : '—')}
          sublabel={
            kpis.avg_predicted_churn_rate !== null
              ? `Avg predicted churn: ${kpis.avg_predicted_churn_rate}%`
              : 'Awaiting model scoring'
          }
          icon={<DollarSign className="h-5 w-5" />}
          accent="sky"
        />
        <KpiCard
          label="Model ROC-AUC"
          value={kpis.model_roc_auc !== null ? kpis.model_roc_auc.toFixed(4) : 'N/A'}
          sublabel={
            active_model
              ? `${active_model.display_name} · F1: ${kpis.model_f1?.toFixed(3) ?? '—'} · Recall: ${kpis.model_recall?.toFixed(3) ?? '—'}`
              : 'Train an AutoML model'
          }
          icon={<Award className="h-5 w-5" />}
          accent="emerald"
        />
      </div>

      {/* Genuine Churn Trend Over Time (ONLY when real timestamps exist!) */}
      {has_churn_trend && charts.churn_trend && charts.churn_trend.length >= 2 ? (
        <div className="card p-5">
          <div className="mb-4">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              Historical Churn Trend Over Time (Genuine Timestamps: <code>{dataset?.timestamp_column}</code>)
            </h2>
            <p className="text-xs text-slate-500">Monthly actual churn rate vs average predicted probability</p>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={charts.churn_trend}>
                <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.15} />
                <XAxis dataKey="period" tick={{ fontSize: 11 }} />
                <YAxis unit="%" tick={{ fontSize: 11 }} />
                <Tooltip
                  contentStyle={{ borderRadius: '0.75rem', backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '12px' }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Line type="monotone" dataKey="actual_churn_rate" name="Actual Churn %" stroke="#f43f5e" strokeWidth={2.5} dot={{ r: 3 }} />
                <Line type="monotone" dataKey="avg_predicted_rate" name="Avg Predicted %" stroke="#6366f1" strokeWidth={2.5} dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      ) : (
        <InfoCallout tone="info">
          <strong>Time-Series Trend Unavailable:</strong> The active dataset does not include a mapped timestamp/date column. ChurnGuard only displays historical trend charts when genuine timestamps are present.
        </InfoCallout>
      )}

      {/* Actual vs Predicted Risk */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="card p-5">
          <div className="mb-4">
            <h2 className="text-sm font-semibold">Actual Historical Churn Distribution</h2>
            <p className="text-xs text-slate-500">Ground-truth labels ({dataset?.target_column || 'unlabeled'})</p>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie isAnimationActive={false} data={charts.actual_churn_distribution} dataKey="value" nameKey="name" cx="50%" cy="50%" innerRadius={62} outerRadius={92} paddingAngle={4}>
                  {charts.actual_churn_distribution.map((_, idx) => (
                    <Cell key={idx} fill={ACTUAL_COLORS[idx % ACTUAL_COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip formatter={(v: number) => v.toLocaleString()} contentStyle={{ borderRadius: '0.75rem', backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '12px' }} />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card p-5">
          <div className="mb-4">
            <h2 className="text-sm font-semibold">Predicted Churn Risk Distribution</h2>
            <p className="text-xs text-slate-500">Low 0–29%, Med 30–49%, High 50–74%, Critical 75%+</p>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={charts.risk_distribution}>
                <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.15} />
                <XAxis dataKey="category" tick={{ fontSize: 12 }} />
                <YAxis tick={{ fontSize: 12 }} />
                <Tooltip formatter={(v: number) => [v.toLocaleString(), 'Customers']} contentStyle={{ borderRadius: '0.75rem', backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '12px' }} />
                <Bar isAnimationActive={false} dataKey="count" radius={[6, 6, 0, 0]}>
                  {charts.risk_distribution.map((entry) => (
                    <Cell key={entry.category} fill={RISK_COLORS[entry.category] || '#6366f1'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Contract & Tenure Breakdown (shown automatically whenever dataset has those columns) */}
      {(charts.by_contract.length > 0 || charts.by_tenure.length > 0) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {charts.by_contract.length > 0 && (
            <div className="card p-5">
              <h2 className="text-sm font-semibold mb-1">Churn Rate by Contract Type (%)</h2>
              <p className="text-xs text-slate-500 mb-4">Historical actual rate vs predicted probability</p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={charts.by_contract}>
                    <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.15} />
                    <XAxis dataKey="contract" tick={{ fontSize: 12 }} />
                    <YAxis unit="%" tick={{ fontSize: 12 }} />
                    <Tooltip contentStyle={{ borderRadius: '0.75rem', backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '12px' }} />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    <Bar isAnimationActive={false} dataKey="actual_churn_rate" name="Actual Churn %" fill="#f43f5e" radius={[4, 4, 0, 0]} />
                    <Bar isAnimationActive={false} dataKey="avg_predicted_rate" name="Avg Predicted %" fill="#6366f1" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {charts.by_tenure.length > 0 && (
            <div className="card p-5">
              <h2 className="text-sm font-semibold mb-1">Churn Rate by Tenure / Activity Band (%)</h2>
              <p className="text-xs text-slate-500 mb-4">Customer retention curve across lifecycle stages</p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={charts.by_tenure}>
                    <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.15} />
                    <XAxis dataKey="bucket" tick={{ fontSize: 11 }} />
                    <YAxis unit="%" tick={{ fontSize: 12 }} />
                    <Tooltip contentStyle={{ borderRadius: '0.75rem', backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '12px' }} />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    <Bar isAnimationActive={false} dataKey="actual_churn_rate" name="Actual Churn %" fill="#f97316" radius={[4, 4, 0, 0]} />
                    <Bar isAnimationActive={false} dataKey="avg_predicted_rate" name="Avg Predicted %" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Top Churn Factors & Watchlist */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="card p-5">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold">Top Global Churn Drivers</h2>
              <p className="text-xs text-slate-500">Attribution method: {active_model?.explainer_type || 'none'}</p>
            </div>
            <Link to="/models" className="text-xs font-medium text-brand-600 dark:text-brand-400 hover:underline">
              AutoML metrics →
            </Link>
          </div>
          <div className="h-72">
            {charts.top_churn_factors.length === 0 ? (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">Train an AutoML model to inspect feature drivers.</div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={charts.top_churn_factors.slice(0, 8)} layout="vertical" margin={{ left: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.15} />
                  <XAxis type="number" unit="%" tick={{ fontSize: 11 }} />
                  <YAxis type="category" dataKey="feature" width={140} tick={{ fontSize: 11 }} />
                  <Tooltip formatter={(v: number) => [`${v}%`, 'Importance Share']} contentStyle={{ borderRadius: '0.75rem', backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '12px' }} />
                  <Bar isAnimationActive={false} dataKey="importance_pct" fill="#6366f1" radius={[0, 6, 6, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>

        <div className="card p-5">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold">Highest-Risk Customer Watchlist</h2>
              <p className="text-xs text-slate-500">Prioritized accounts in {activeProfile?.name}</p>
            </div>
            <Link to="/customers" className="text-xs font-medium text-brand-600 dark:text-brand-400 hover:underline">
              Explore all →
            </Link>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="pb-2 font-medium">Customer ID</th>
                  <th className="pb-2 font-medium">Actual</th>
                  <th className="pb-2 font-medium text-right">Predicted Risk</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {top_high_risk_customers.length === 0 ? (
                  <tr><td colSpan={3} className="py-8 text-center text-slate-500">No predictions scored yet.</td></tr>
                ) : (
                  top_high_risk_customers.map((c) => (
                    <tr key={c.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                      <td className="py-2.5 font-mono font-semibold">
                        <Link to={`/customers/${c.id}`} className="text-brand-600 dark:text-brand-400 hover:underline">
                          {c.external_customer_id}
                        </Link>
                      </td>
                      <td className="py-2.5 text-slate-500">
                        {c.actual_churn === 1 ? 'Churned' : c.actual_churn === 0 ? 'Retained' : '—'}
                      </td>
                      <td className="py-2.5 text-right">
                        <RiskBadge risk={c.predicted_risk_category} prob={c.predicted_churn_prob} />
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Segments preview */}
      {charts.segments.length > 0 && (
        <div className="card p-5">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold">K-Means Customer Segments</h2>
            <Link to="/segments" className="text-xs font-medium text-brand-600 dark:text-brand-400 hover:underline">
              View segments →
            </Link>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            {charts.segments.map((seg) => (
              <div key={seg.name} className="rounded-lg border border-slate-200/70 dark:border-slate-800 p-3">
                <p className="text-xs font-semibold truncate">{seg.name}</p>
                <p className="text-[11px] text-slate-500 mt-0.5">{seg.customers.toLocaleString()} customers</p>
                <p className="text-sm font-bold text-brand-600 dark:text-brand-400 mt-1">
                  {seg.avg_predicted_rate !== null ? `${seg.avg_predicted_rate}%` : '—'} <span className="text-[10px] font-normal text-slate-400">pred risk</span>
                </p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

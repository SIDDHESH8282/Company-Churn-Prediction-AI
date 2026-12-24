import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { ChevronLeft, ChevronRight, Download, Search, ArrowUpDown } from 'lucide-react'
import { api } from '../services/api'
import type { CustomersResponse } from '../types'
import { ErrorBanner, LoadingState, PageHeader, RiskBadge } from '../components/UI'

export function CustomersPage() {
  const [data, setData] = useState<CustomersResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const [page, setPage] = useState(1)
  const [search, setSearch] = useState('')
  const [searchInput, setSearchInput] = useState('')
  const [riskFilter, setRiskFilter] = useState('All')
  const [contractFilter, setContractFilter] = useState('All')
  const [internetFilter, setInternetFilter] = useState('All')
  const [sortBy, setSortBy] = useState('predicted_churn_prob')
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc')

  const load = () => {
    setLoading(true)
    setError(null)
    api
      .getCustomers({
        page,
        page_size: 20,
        search,
        risk_category: riskFilter,
        contract: contractFilter,
        internet_service: internetFilter,
        sort_by: sortBy,
        sort_dir: sortDir,
      })
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }

  useEffect(() => {
    load()
  }, [page, search, riskFilter, contractFilter, internetFilter, sortBy, sortDir])

  const handleSearch = (e: React.FormEvent) => {
    e.preventDefault()
    setPage(1)
    setSearch(searchInput)
  }

  const toggleSort = (col: string) => {
    if (sortBy === col) {
      setSortDir((d) => (d === 'desc' ? 'asc' : 'desc'))
    } else {
      setSortBy(col)
      setSortDir('desc')
    }
    setPage(1)
  }

  const exportUrl = api.getCustomerExportUrl({
    risk_category: riskFilter,
    contract: contractFilter,
    search,
  })

  return (
    <div className="space-y-6">
      <PageHeader
        title="Customer Explorer"
        description="Search, filter, sort, and inspect predicted churn risk across your customer base."
        actions={
          <a href={exportUrl} download className="btn-secondary">
            <Download className="h-4 w-4" />
            Export CSV
          </a>
        }
      />

      {/* Filter Bar */}
      <div className="card p-4">
        <div className="grid grid-cols-1 md:grid-cols-12 gap-3">
          <form onSubmit={handleSearch} className="md:col-span-5 flex gap-2">
            <div className="relative flex-1">
              <Search className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                placeholder="Search customer ID, contract, payment method..."
                value={searchInput}
                onChange={(e) => setSearchInput(e.target.value)}
                className="input-field pl-9"
              />
            </div>
            <button type="submit" className="btn-primary px-3.5">
              Search
            </button>
          </form>

          <select
            value={riskFilter}
            onChange={(e) => {
              setRiskFilter(e.target.value)
              setPage(1)
            }}
            className="input-field md:col-span-2"
          >
            <option value="All">All Risk Tiers</option>
            <option value="Critical">Critical (75%+)</option>
            <option value="High">High (50–74%)</option>
            <option value="Medium">Medium (30–49%)</option>
            <option value="Low">Low (0–29%)</option>
          </select>

          <select
            value={contractFilter}
            onChange={(e) => {
              setContractFilter(e.target.value)
              setPage(1)
            }}
            className="input-field md:col-span-3"
          >
            <option value="All">All Contracts</option>
            <option value="Month-to-month">Month-to-month</option>
            <option value="One year">One year</option>
            <option value="Two year">Two year</option>
          </select>

          <select
            value={internetFilter}
            onChange={(e) => {
              setInternetFilter(e.target.value)
              setPage(1)
            }}
            className="input-field md:col-span-2"
          >
            <option value="All">All Internet</option>
            <option value="Fiber optic">Fiber optic</option>
            <option value="DSL">DSL</option>
            <option value="No">No internet</option>
          </select>
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={load} />}

      {loading ? (
        <LoadingState message="Querying customer records..." />
      ) : (
        <div className="card overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/50 text-xs uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  <th className="px-4 py-3 font-medium">
                    <button onClick={() => toggleSort('external_customer_id')} className="inline-flex items-center gap-1 hover:text-slate-900 dark:hover:text-white">
                      Customer ID <ArrowUpDown className="h-3 w-3" />
                    </button>
                  </th>
                  <th className="px-4 py-3 font-medium">Contract</th>
                  <th className="px-4 py-3 font-medium">
                    <button onClick={() => toggleSort('tenure')} className="inline-flex items-center gap-1 hover:text-slate-900 dark:hover:text-white">
                      Tenure <ArrowUpDown className="h-3 w-3" />
                    </button>
                  </th>
                  <th className="px-4 py-3 font-medium">Internet</th>
                  <th className="px-4 py-3 font-medium">
                    <button onClick={() => toggleSort('monthly_charges')} className="inline-flex items-center gap-1 hover:text-slate-900 dark:hover:text-white">
                      Monthly <ArrowUpDown className="h-3 w-3" />
                    </button>
                  </th>
                  <th className="px-4 py-3 font-medium">Actual</th>
                  <th className="px-4 py-3 font-medium">
                    <button onClick={() => toggleSort('predicted_churn_prob')} className="inline-flex items-center gap-1 hover:text-slate-900 dark:hover:text-white">
                      Predicted Risk <ArrowUpDown className="h-3 w-3" />
                    </button>
                  </th>
                  <th className="px-4 py-3 font-medium text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {data?.items.length === 0 ? (
                  <tr>
                    <td colSpan={8} className="px-4 py-10 text-center text-sm text-slate-500">
                      No customers matched your filter criteria.
                    </td>
                  </tr>
                ) : (
                  data?.items.map((c) => (
                    <tr
                      key={c.id}
                      className="hover:bg-slate-50/80 dark:hover:bg-slate-800/40 transition"
                    >
                      <td className="px-4 py-3 font-mono text-xs font-semibold">
                        <Link
                          to={`/customers/${c.id}`}
                          className="text-brand-600 dark:text-brand-400 hover:underline"
                        >
                          {c.external_customer_id}
                        </Link>
                      </td>
                      <td className="px-4 py-3 text-slate-700 dark:text-slate-300">{c.contract}</td>
                      <td className="px-4 py-3 text-slate-700 dark:text-slate-300">{c.tenure} mo</td>
                      <td className="px-4 py-3 text-slate-700 dark:text-slate-300">{c.internet_service}</td>
                      <td className="px-4 py-3 font-medium text-slate-900 dark:text-white">
                        ${(c.monthly_charges ?? 0).toFixed(2)}
                      </td>
                      <td className="px-4 py-3">
                        {c.actual_churn === 1 ? (
                          <span className="inline-flex rounded-full bg-rose-500/15 px-2 py-0.5 text-xs font-medium text-rose-700 dark:text-rose-300">
                            Churned
                          </span>
                        ) : c.actual_churn === 0 ? (
                          <span className="inline-flex rounded-full bg-slate-200/80 dark:bg-slate-800 px-2 py-0.5 text-xs font-medium text-slate-600 dark:text-slate-300">
                            Retained
                          </span>
                        ) : (
                          <span className="text-xs text-slate-400">—</span>
                        )}
                      </td>
                      <td className="px-4 py-3">
                        <RiskBadge risk={c.predicted_risk_category} prob={c.predicted_churn_prob} />
                      </td>
                      <td className="px-4 py-3 text-right">
                        <Link
                          to={`/customers/${c.id}`}
                          className="text-xs font-medium text-brand-600 dark:text-brand-400 hover:underline"
                        >
                          Inspect →
                        </Link>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>

          {/* Pagination */}
          {data && (
            <div className="flex flex-col sm:flex-row items-center justify-between gap-3 border-t border-slate-200 dark:border-slate-800 px-4 py-3 text-xs text-slate-500 dark:text-slate-400">
              <div>
                Showing{' '}
                <strong className="text-slate-700 dark:text-slate-200">
                  {data.total === 0 ? 0 : (data.page - 1) * data.page_size + 1}–
                  {Math.min(data.page * data.page_size, data.total)}
                </strong>{' '}
                of <strong className="text-slate-700 dark:text-slate-200">{data.total.toLocaleString()}</strong> customers
              </div>
              <div className="flex items-center gap-2">
                <button
                  disabled={page <= 1}
                  onClick={() => setPage((p) => p - 1)}
                  className="btn-secondary py-1.5 px-2.5 text-xs"
                >
                  <ChevronLeft className="h-3.5 w-3.5" /> Prev
                </button>
                <span className="font-medium text-slate-700 dark:text-slate-200">
                  Page {data.page} of {data.total_pages}
                </span>
                <button
                  disabled={page >= data.total_pages}
                  onClick={() => setPage((p) => p + 1)}
                  className="btn-secondary py-1.5 px-2.5 text-xs"
                >
                  Next <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

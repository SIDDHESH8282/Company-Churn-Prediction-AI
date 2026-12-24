import { useEffect, useState, type ReactNode } from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import {
  Activity,
  BarChart3,
  Bot,
  Building2,
  Database,
  LayoutDashboard,
  Layers,
  Menu,
  Moon,
  Plus,
  ShieldAlert,
  Sliders,
  Sparkles,
  Sun,
  Users,
  X,
} from 'lucide-react'
import { api } from '../services/api'
import { useProfile } from '../context/ProfileContext'
import { INDUSTRY_OPTIONS, type HealthResponse, type IndustryKey } from '../types'

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard },
  { to: '/customers', label: 'Customer Explorer', icon: Users },
  { to: '/predict', label: 'Churn Prediction', icon: ShieldAlert },
  { to: '/advisor', label: 'AI Retention Advisor', icon: Sparkles },
  { to: '/segments', label: 'Segmentation', icon: Layers },
  { to: '/analytics', label: 'Analytics & Chat', icon: BarChart3 },
  { to: '/simulator', label: 'What-if Simulator', icon: Sliders },
  { to: '/models', label: 'AutoML & Models', icon: Activity },
  { to: '/datasets', label: 'Datasets & Setup', icon: Database },
]

export function DashboardLayout({ children }: { children: ReactNode }) {
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [showCreateModal, setShowCreateModal] = useState(false)
  const [newName, setNewName] = useState('')
  const [newIndustry, setNewIndustry] = useState<IndustryKey>('saas')
  const [newDesc, setNewDesc] = useState('')
  const [creating, setCreating] = useState(false)
  const [createErr, setCreateErr] = useState<string | null>(null)

  const [dark, setDark] = useState(() => {
    const saved = localStorage.getItem('cg-theme')
    if (saved) return saved === 'dark'
    return window.matchMedia('(prefers-color-scheme: dark)').matches
  })
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const location = useLocation()
  const { profiles, activeProfile, activeProfileId, selectProfile, refreshProfiles, profileVersion } = useProfile()

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    localStorage.setItem('cg-theme', dark ? 'dark' : 'light')
  }, [dark])

  useEffect(() => {
    setSidebarOpen(false)
  }, [location.pathname])

  useEffect(() => {
    api.getHealth().then(setHealth).catch(() => setHealth(null))
  }, [location.pathname, profileVersion])

  const handleCreateProfile = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!newName.trim()) return
    setCreating(true)
    setCreateErr(null)
    try {
      const created = await api.createProfile({
        name: newName.trim(),
        industry: newIndustry,
        description: newDesc.trim() || undefined,
      })
      await refreshProfiles(created.id)
      setNewName('')
      setNewDesc('')
      setShowCreateModal(false)
    } catch (err: unknown) {
      setCreateErr(err instanceof Error ? err.message : 'Failed to create profile.')
    } finally {
      setCreating(false)
    }
  }

  return (
    <div className="min-h-screen flex bg-slate-50 dark:bg-[#060a14] text-slate-900 dark:text-slate-100">
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-950/60 backdrop-blur-sm lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed lg:sticky top-0 left-0 z-40 h-screen w-64 shrink-0 flex flex-col border-r border-slate-200/80 dark:border-slate-800/80 bg-white dark:bg-[#0a101d] transition-transform duration-200 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'
        }`}
      >
        <div className="flex h-16 items-center justify-between px-5 border-b border-slate-200/80 dark:border-slate-800/80">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-brand-500 to-indigo-700 text-white shadow-sm">
              <ShieldAlert className="h-4 w-4" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight">ChurnGuard AI</div>
              <div className="text-[10px] font-medium uppercase tracking-wider text-slate-400">
                Multi-Industry AutoML
              </div>
            </div>
          </div>
          <button
            onClick={() => setSidebarOpen(false)}
            className="lg:hidden rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Company / Product Profile Switcher */}
        <div className="px-3 pt-3 pb-2 border-b border-slate-200/70 dark:border-slate-800/70 space-y-2">
          <div className="flex items-center justify-between px-1">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1">
              <Building2 className="h-3 w-3" /> Active Profile
            </span>
            <button
              onClick={() => setShowCreateModal(true)}
              className="inline-flex items-center gap-0.5 text-[11px] font-medium text-brand-600 dark:text-brand-400 hover:underline"
              title="Create new company or product profile"
            >
              <Plus className="h-3 w-3" /> New
            </button>
          </div>
          <select
            value={activeProfileId ?? ''}
            onChange={(e) => selectProfile(Number(e.target.value))}
            className="input-field py-1.5 text-xs font-medium"
          >
            {profiles.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name} ({p.industry_label})
              </option>
            ))}
          </select>
          {activeProfile && (
            <div className="px-1 text-[10px] text-slate-500 flex items-center justify-between">
              <span className="truncate">{activeProfile.industry_label}</span>
              <span>{activeProfile.dataset_count ?? 0} dataset{(activeProfile.dataset_count ?? 0) === 1 ? '' : 's'}</span>
            </div>
          )}
        </div>

        {/* Navigation */}
        <nav className="flex-1 overflow-y-auto px-3 py-3 space-y-1">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition ${
                  isActive
                    ? 'bg-brand-50 text-brand-700 dark:bg-brand-500/15 dark:text-brand-300'
                    : 'text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800/60 hover:text-slate-900 dark:hover:text-slate-100'
                }`
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="border-t border-slate-200/80 dark:border-slate-800/80 p-4 space-y-2 text-xs">
          <div className="flex items-center justify-between">
            <span className="text-slate-500 dark:text-slate-400">API Engine</span>
            <span className="inline-flex items-center gap-1.5 font-medium text-emerald-600 dark:text-emerald-400">
              <span
                className={`h-1.5 w-1.5 rounded-full ${health?.status === 'ok' ? 'bg-emerald-500' : 'bg-rose-500'}`}
              />
              {health?.status === 'ok' ? 'Connected' : 'Offline'}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-slate-500 dark:text-slate-400">Advisor Mode</span>
            <span className="font-medium text-slate-700 dark:text-slate-300">
              {health?.openai_configured ? 'OpenAI Live' : 'Fallback'}
            </span>
          </div>
          {health?.active_dataset_synthetic && (
            <div className="rounded-md bg-amber-500/10 border border-amber-500/30 px-2 py-1 text-[11px] font-medium text-amber-700 dark:text-amber-300">
              Synthetic Dataset Active
            </div>
          )}
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 min-w-0 flex flex-col">
        <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-4 border-b border-slate-200/80 dark:border-slate-800/80 bg-white/80 dark:bg-[#060a14]/80 backdrop-blur-md px-4 sm:px-6 lg:px-8">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setSidebarOpen(true)}
              className="lg:hidden rounded-lg p-2 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="hidden sm:flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400 truncate">
              <Building2 className="h-3.5 w-3.5 shrink-0 text-brand-500" />
              <span className="font-semibold text-slate-800 dark:text-slate-200 truncate">
                {activeProfile?.name || 'Workspace'}
              </span>
              <span>•</span>
              <span className="truncate">{health?.active_dataset || 'No dataset yet'}</span>
              {health?.active_model && (
                <>
                  <span>•</span>
                  <span className="font-mono text-[11px] truncate">{health.active_model}</span>
                </>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => setShowCreateModal(true)}
              className="btn-secondary text-xs py-1.5 px-3 hidden md:inline-flex"
            >
              <Plus className="h-3.5 w-3.5" />
              New Profile
            </button>
            <NavLink to="/analytics" className="btn-secondary text-xs py-1.5 px-3 hidden sm:inline-flex">
              <Bot className="h-3.5 w-3.5 text-brand-500" />
              Ask Assistant
            </NavLink>
            <button
              onClick={() => setDark((d) => !d)}
              className="rounded-lg border border-slate-200 dark:border-slate-700 p-2 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 transition"
              title={dark ? 'Switch to light theme' : 'Switch to dark theme'}
            >
              {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        <main key={profileVersion} className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1440px] w-full mx-auto">
          {children}
        </main>
      </div>

      {/* Create Profile Modal */}
      {showCreateModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 backdrop-blur-sm p-4">
          <form onSubmit={handleCreateProfile} className="card w-full max-w-md p-6 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-base font-bold">Create Company / Product Profile</h2>
              <button
                type="button"
                onClick={() => setShowCreateModal(false)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="text-xs text-slate-500">
              Each profile maintains strictly isolated datasets, preprocessing configs, trained AutoML models, predictions, and analytics.
            </p>
            {createErr && (
              <div className="rounded-lg bg-rose-500/10 border border-rose-500/30 p-2.5 text-xs text-rose-700 dark:text-rose-300">
                {createErr}
              </div>
            )}
            <div className="space-y-3 text-xs">
              <div>
                <label className="block font-medium text-slate-600 dark:text-slate-300 mb-1">Company / Product Name</label>
                <input
                  type="text"
                  required
                  placeholder="e.g. Acme SaaS Cloud, ShopFlow Retail"
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  className="input-field"
                />
              </div>
              <div>
                <label className="block font-medium text-slate-600 dark:text-slate-300 mb-1">Industry</label>
                <select
                  value={newIndustry}
                  onChange={(e) => setNewIndustry(e.target.value as IndustryKey)}
                  className="input-field"
                >
                  {INDUSTRY_OPTIONS.map((opt) => (
                    <option key={opt.key} value={opt.key}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block font-medium text-slate-600 dark:text-slate-300 mb-1">Description (optional)</label>
                <input
                  type="text"
                  placeholder="Brief workspace note"
                  value={newDesc}
                  onChange={(e) => setNewDesc(e.target.value)}
                  className="input-field"
                />
              </div>
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button type="button" onClick={() => setShowCreateModal(false)} className="btn-secondary text-xs">
                Cancel
              </button>
              <button type="submit" disabled={creating || !newName.trim()} className="btn-primary text-xs">
                {creating ? 'Creating...' : 'Create Isolated Profile'}
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  )
}

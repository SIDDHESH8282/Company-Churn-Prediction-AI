import type { ReactNode } from 'react'
import { AlertTriangle, CheckCircle2, Info, Loader2 } from 'lucide-react'
import type { RiskCategory } from '../types'

export function RiskBadge({ risk, prob }: { risk?: RiskCategory | string | null; prob?: number | null }) {
  const r = (risk || 'Low') as string
  const styles: Record<string, string> = {
    Critical: 'bg-rose-500/15 text-rose-700 dark:text-rose-300 border-rose-500/30',
    High: 'bg-orange-500/15 text-orange-700 dark:text-orange-300 border-orange-500/30',
    Medium: 'bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/30',
    Low: 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30',
  }
  const dots: Record<string, string> = {
    Critical: 'bg-rose-500',
    High: 'bg-orange-500',
    Medium: 'bg-amber-500',
    Low: 'bg-emerald-500',
  }
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${styles[r] || styles.Low}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${dots[r] || dots.Low}`} />
      {r}
      {prob !== undefined && prob !== null ? ` · ${(prob * 100).toFixed(1)}%` : ''}
    </span>
  )
}

export function KpiCard({
  label,
  value,
  sublabel,
  icon,
  accent = 'indigo',
}: {
  label: string
  value: string | number
  sublabel?: string
  icon: ReactNode
  accent?: 'indigo' | 'rose' | 'orange' | 'emerald' | 'sky' | 'amber'
}) {
  const accentMap: Record<string, string> = {
    indigo: 'bg-indigo-500/10 text-indigo-600 dark:text-indigo-400',
    rose: 'bg-rose-500/10 text-rose-600 dark:text-rose-400',
    orange: 'bg-orange-500/10 text-orange-600 dark:text-orange-400',
    emerald: 'bg-emerald-500/10 text-emerald-600 dark:text-emerald-400',
    sky: 'bg-sky-500/10 text-sky-600 dark:text-sky-400',
    amber: 'bg-amber-500/10 text-amber-600 dark:text-amber-400',
  }
  return (
    <div className="card p-5 transition hover:border-brand-300 dark:hover:border-brand-700/60">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
            {label}
          </p>
          <p className="mt-2 text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            {value}
          </p>
          {sublabel && (
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">{sublabel}</p>
          )}
        </div>
        <div className={`rounded-lg p-2.5 ${accentMap[accent]}`}>{icon}</div>
      </div>
    </div>
  )
}

export function PageHeader({
  title,
  description,
  actions,
  badge,
}: {
  title: string
  description: string
  actions?: ReactNode
  badge?: ReactNode
}) {
  return (
    <div className="mb-6 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
      <div>
        <div className="flex items-center gap-2.5">
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            {title}
          </h1>
          {badge}
        </div>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">{description}</p>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  )
}

export function LoadingState({ message = 'Loading real-time intelligence...' }: { message?: string }) {
  return (
    <div className="card flex flex-col items-center justify-center gap-3 p-12 text-center">
      <Loader2 className="h-7 w-7 animate-spin text-brand-600 dark:text-brand-400" />
      <p className="text-sm font-medium text-slate-600 dark:text-slate-300">{message}</p>
    </div>
  )
}

export function ErrorBanner({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 flex items-start justify-between gap-3">
      <div className="flex items-start gap-2.5">
        <AlertTriangle className="h-5 w-5 text-rose-600 dark:text-rose-400 shrink-0 mt-0.5" />
        <p className="text-sm text-rose-800 dark:text-rose-200">{message}</p>
      </div>
      {onRetry && (
        <button onClick={onRetry} className="btn-secondary text-xs py-1 px-2.5">
          Retry
        </button>
      )}
    </div>
  )
}

export function InfoCallout({
  tone = 'info',
  children,
}: {
  tone?: 'info' | 'warning' | 'success'
  children: ReactNode
}) {
  const styles = {
    info: 'border-sky-500/30 bg-sky-500/10 text-sky-900 dark:text-sky-200',
    warning: 'border-amber-500/30 bg-amber-500/10 text-amber-900 dark:text-amber-200',
    success: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-900 dark:text-emerald-200',
  }
  const icons = {
    info: <Info className="h-4 w-4 shrink-0 mt-0.5 text-sky-600 dark:text-sky-400" />,
    warning: <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />,
    success: <CheckCircle2 className="h-4 w-4 shrink-0 mt-0.5 text-emerald-600 dark:text-emerald-400" />,
  }
  return (
    <div className={`flex items-start gap-2.5 rounded-lg border px-3.5 py-2.5 text-xs ${styles[tone]}`}>
      {icons[tone]}
      <div className="leading-relaxed">{children}</div>
    </div>
  )
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string
  description: string
  action?: ReactNode
}) {
  return (
    <div className="card flex flex-col items-center justify-center p-12 text-center">
      <p className="text-base font-semibold text-slate-900 dark:text-white">{title}</p>
      <p className="mt-1.5 max-w-md text-sm text-slate-500 dark:text-slate-400">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  )
}

export function SimpleMarkdown({ text }: { text: string }) {
  const lines = text.split('\n')
  return (
    <div className="space-y-1.5 text-sm leading-relaxed">
      {lines.map((line, i) => {
        if (!line.trim()) return <div key={i} className="h-1" />
        const parts = line.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g)
        return (
          <p key={i} className={line.trim().startsWith('-') ? 'pl-3' : ''}>
            {parts.map((part, idx) => {
              if (part.startsWith('**') && part.endsWith('**')) {
                return (
                  <strong key={idx} className="font-semibold text-slate-900 dark:text-white">
                    {part.slice(2, -2)}
                  </strong>
                )
              }
              if (part.startsWith('`') && part.endsWith('`')) {
                return (
                  <code
                    key={idx}
                    className="rounded bg-slate-100 dark:bg-slate-800 px-1.5 py-0.5 text-xs font-mono"
                  >
                    {part.slice(1, -1)}
                  </code>
                )
              }
              if (part.startsWith('*') && part.endsWith('*')) {
                return (
                  <em key={idx} className="italic text-slate-500 dark:text-slate-400">
                    {part.slice(1, -1)}
                  </em>
                )
              }
              return <span key={idx}>{part}</span>
            })}
          </p>
        )
      })}
    </div>
  )
}

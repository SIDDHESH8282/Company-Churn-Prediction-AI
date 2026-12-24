import { useEffect, useRef, useState } from 'react'
import { Bot, Send, User } from 'lucide-react'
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
import type { DashboardSummary } from '../types'
import { ErrorBanner, InfoCallout, LoadingState, PageHeader, SimpleMarkdown } from '../components/UI'

interface ChatMessage {
  role: 'user' | 'assistant'
  text: string
  source?: string
  followups?: string[]
}

const STARTER_PROMPTS = [
  'How many customers are at high or critical risk?',
  'What is the overall actual churn rate?',
  'Which contract type has the highest churn?',
  'Which customers have the highest predicted churn?',
  'What are the most important churn factors?',
  'Which customer segments need attention?',
]

export function AnalyticsPage() {
  const [summary, setSummary] = useState<DashboardSummary | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      role: 'assistant',
      text: "Hello! I'm the **ChurnGuard Analytics Assistant**. Ask me questions about your live customer database, actual vs. predicted churn, contract breakdowns, segments, or model drivers. All answers are computed via safe read-only database queries — never invented.",
      followups: STARTER_PROMPTS.slice(0, 4),
    },
  ])
  const [input, setInput] = useState('')
  const [sending, setSending] = useState(false)
  const endRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    api
      .getDashboardSummary()
      .then(setSummary)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const sendMessage = async (text: string) => {
    const trimmed = text.trim()
    if (!trimmed || sending) return
    setMessages((prev) => [...prev, { role: 'user', text: trimmed }])
    setInput('')
    setSending(true)
    try {
      const res = await api.chat(trimmed)
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          text: res.answer,
          source: res.source_note,
          followups: res.suggested_followups,
        },
      ])
    } catch (e: unknown) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          text: `Sorry, I encountered an error querying the analytics engine: ${e instanceof Error ? e.message : 'Unknown error'}`,
        },
      ])
    } finally {
      setSending(false)
    }
  }

  if (loading) return <LoadingState message="Loading behavioral churn analytics..." />
  if (error) return <ErrorBanner message={error} />

  return (
    <div className="space-y-6">
      <PageHeader
        title="Behavioral Analytics & AI Assistant"
        description="Explore churn patterns across billing and service cohorts, or query your live data in natural language."
      />

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        {/* Safe Analytics Assistant Chatbot */}
        <div className="card xl:col-span-6 flex flex-col h-[640px] overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div className="rounded-lg bg-brand-500/15 p-1.5 text-brand-600 dark:text-brand-400">
                <Bot className="h-4 w-4" />
              </div>
              <div>
                <h2 className="text-sm font-semibold">AI Customer Analytics Assistant</h2>
                <p className="text-[11px] text-slate-500">Safe parameterized ORM queries · Actual vs predicted labeled</p>
              </div>
            </div>
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            {messages.map((m, i) => (
              <div key={i} className={`flex gap-3 ${m.role === 'user' ? 'justify-end' : ''}`}>
                {m.role === 'assistant' && (
                  <div className="h-7 w-7 rounded-full bg-brand-600 text-white flex items-center justify-center shrink-0 mt-0.5">
                    <Bot className="h-3.5 w-3.5" />
                  </div>
                )}
                <div
                  className={`max-w-[85%] rounded-2xl px-4 py-3 ${
                    m.role === 'user'
                      ? 'bg-brand-600 text-white text-sm'
                      : 'bg-slate-100 dark:bg-slate-900 border border-slate-200/70 dark:border-slate-800 text-slate-800 dark:text-slate-100'
                  }`}
                >
                  {m.role === 'assistant' ? <SimpleMarkdown text={m.text} /> : <p>{m.text}</p>}
                  {m.source && (
                    <p className="mt-2 pt-2 border-t border-slate-200/60 dark:border-slate-800 text-[10px] text-slate-500">
                      {m.source}
                    </p>
                  )}
                  {m.followups && m.followups.length > 0 && (
                    <div className="mt-2.5 flex flex-wrap gap-1.5">
                      {m.followups.map((f) => (
                        <button
                          key={f}
                          onClick={() => sendMessage(f)}
                          className="rounded-full border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 px-2.5 py-1 text-[11px] font-medium text-slate-700 dark:text-slate-200 hover:border-brand-500 transition"
                        >
                          {f}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
                {m.role === 'user' && (
                  <div className="h-7 w-7 rounded-full bg-slate-200 dark:bg-slate-700 flex items-center justify-center shrink-0 mt-0.5">
                    <User className="h-3.5 w-3.5" />
                  </div>
                )}
              </div>
            ))}
            <div ref={endRef} />
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault()
              sendMessage(input)
            }}
            className="border-t border-slate-200 dark:border-slate-800 p-3 flex gap-2"
          >
            <input
              type="text"
              placeholder="Ask about high-risk customers, contracts, churn factors..."
              value={input}
              onChange={(e) => setInput(e.target.value)}
              className="input-field"
              disabled={sending}
            />
            <button type="submit" disabled={sending || !input.trim()} className="btn-primary px-3.5">
              <Send className="h-4 w-4" />
            </button>
          </form>
        </div>

        {/* Supplementary Behavioral Charts */}
        <div className="xl:col-span-6 space-y-6">
          <div className="card p-5">
            <h2 className="text-sm font-semibold mb-1">Churn Rate by Internet Service (%)</h2>
            <p className="text-xs text-slate-500 mb-4">Historical churn vs average model probability</p>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summary?.charts.by_internet_service || []}>
                  <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.15} />
                  <XAxis dataKey="internet_service" tick={{ fontSize: 12 }} />
                  <YAxis unit="%" tick={{ fontSize: 12 }} />
                  <Tooltip
                    contentStyle={{ borderRadius: '0.75rem', backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '12px' }}
                  />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Bar dataKey="actual_churn_rate" name="Actual Churn %" fill="#f43f5e" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="avg_predicted_rate" name="Avg Predicted %" fill="#6366f1" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="card p-5">
            <h2 className="text-sm font-semibold mb-1">Churn Rate by Monthly Charges Band (%)</h2>
            <p className="text-xs text-slate-500 mb-4">Price sensitivity across billing tiers</p>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summary?.charts.by_monthly_charges || []}>
                  <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.15} />
                  <XAxis dataKey="bucket" tick={{ fontSize: 12 }} />
                  <YAxis unit="%" tick={{ fontSize: 12 }} />
                  <Tooltip
                    contentStyle={{ borderRadius: '0.75rem', backgroundColor: '#0f172a', border: '1px solid #334155', fontSize: '12px' }}
                  />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Bar dataKey="actual_churn_rate" name="Actual Churn %" fill="#f97316" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="avg_predicted_rate" name="Avg Predicted %" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <InfoCallout tone="info">
            Security note: The Analytics Assistant maps natural-language questions to predefined, read-only SQLAlchemy
            aggregations. Arbitrary user SQL is never executed.
          </InfoCallout>
        </div>
      </div>
    </div>
  )
}

import { useEffect, useState } from 'react'
import { CheckCircle2, Download, Loader2, Search, Sparkles, UploadCloud, AlertTriangle, Play } from 'lucide-react'
import { api } from '../services/api'
import { useProfile } from '../context/ProfileContext'
import { INDUSTRY_OPTIONS, type DatasetInspectionResult, type DatasetSummary, type IndustryKey } from '../types'
import { ErrorBanner, InfoCallout, LoadingState, PageHeader } from '../components/UI'

export function DatasetsPage() {
  const { activeProfile, refreshProfiles } = useProfile()
  const [datasets, setDatasets] = useState<DatasetSummary[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const [file, setFile] = useState<File | null>(null)
  const [name, setName] = useState('')
  const [industry, setIndustry] = useState<IndustryKey>(activeProfile?.industry ?? 'custom')
  const [isSynthetic, setIsSynthetic] = useState(false)
  const [autoTrain, setAutoTrain] = useState(true)

  // Auto-inspection wizard state
  const [inspection, setInspection] = useState<DatasetInspectionResult | null>(null)
  const [inspecting, setInspecting] = useState(false)
  const [targetCol, setTargetCol] = useState('')
  const [idCol, setIdCol] = useState('')
  const [tsCol, setTsCol] = useState('')
  const [excludedCols, setExcludedCols] = useState<string[]>([])

  const [uploading, setUploading] = useState(false)
  const [generating, setGenerating] = useState(false)

  const load = () => {
    setLoading(true)
    setError(null)
    api
      .getDatasets()
      .then(setDatasets)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }

  useEffect(() => {
    setIndustry(activeProfile?.industry ?? 'custom')
    load()
  }, [activeProfile?.id])

  const runInspection = async (selectedFile: File, overrides?: { target?: string; id?: string; ts?: string }) => {
    setInspecting(true)
    setError(null)
    try {
      const form = new FormData()
      form.append('file', selectedFile)
      if (overrides?.target) form.append('target_column', overrides.target)
      if (overrides?.id) form.append('id_column', overrides.id)
      if (overrides?.ts) form.append('timestamp_column', overrides.ts)
      const res = await api.inspectDatasetCsv(form)
      setInspection(res)
      setTargetCol(res.detected_target_column || '')
      setIdCol(res.detected_id_column || '')
      setTsCol(res.detected_timestamp_column || '')
      setExcludedCols(res.excluded_columns || [])
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to inspect CSV.')
      setInspection(null)
    } finally {
      setInspecting(false)
    }
  }

  const handleFilePick = (f: File | null) => {
    setFile(f)
    setInspection(null)
    setNotice(null)
    if (f) {
      if (!name.trim()) setName(f.name.replace(/\.csv$/i, ''))
      runInspection(f)
    }
  }

  const handleUploadAndTrain = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!file) return
    setUploading(true)
    setError(null)
    setNotice(null)
    try {
      const form = new FormData()
      form.append('file', file)
      if (name.trim()) form.append('name', name.trim())
      form.append('domain', industry)
      form.append('is_synthetic', String(isSynthetic))
      form.append('activate', 'true')
      form.append('auto_train', String(autoTrain && Boolean(inspection?.ready_for_training)))
      if (targetCol) form.append('target_column', targetCol)
      if (idCol) form.append('id_column', idCol)
      if (tsCol) form.append('timestamp_column', tsCol)
      if (excludedCols.length > 0) form.append('excluded_columns_json', JSON.stringify(excludedCols))

      const ds = await api.uploadDataset(form)
      await refreshProfiles(activeProfile?.id)
      if (ds.training_warning) {
        setNotice(`Dataset "${ds.name}" stored (${ds.row_count.toLocaleString()} rows). AutoML note: ${ds.training_warning}`)
      } else {
        setNotice(
          `Dataset "${ds.name}" ingested (${ds.row_count.toLocaleString()} clean rows)` +
            (autoTrain && inspection?.ready_for_training ? ' and AutoML models trained & activated!' : '.')
        )
      }
      setFile(null)
      setName('')
      setInspection(null)
      load()
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Upload failed.')
    } finally {
      setUploading(false)
    }
  }

  const handleGenerateSynthetic = async () => {
    setGenerating(true)
    setError(null)
    setNotice(null)
    try {
      const indLabel = INDUSTRY_OPTIONS.find((i) => i.key === industry)?.label || industry
      const ds = await api.generateSyntheticDataset({
        industry,
        n_rows: 1000,
        name: `Synthetic ${indLabel} Demo`,
        activate: true,
        auto_train: true,
        seed: Math.floor(Math.random() * 10000),
      })
      await refreshProfiles(activeProfile?.id)
      setNotice(`Generated clearly labeled synthetic ${indLabel} dataset "${ds.name}" (${ds.row_count.toLocaleString()} rows) and ran AutoML training!`)
      load()
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Synthetic generation failed.')
    } finally {
      setGenerating(false)
    }
  }

  const handleActivate = async (id: number) => {
    setError(null)
    setNotice(null)
    try {
      const ds = await api.activateDataset(id)
      await refreshProfiles(activeProfile?.id)
      setNotice(`Activated dataset "${ds.name}" in profile "${activeProfile?.name}".`)
      load()
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Activation failed.')
    }
  }

  const toggleExclude = (colName: string) => {
    setExcludedCols((prev) =>
      prev.includes(colName) ? prev.filter((c) => c !== colName) : [...prev, colName]
    )
  }

  if (loading) return <LoadingState message="Loading profile datasets..." />

  return (
    <div className="space-y-6">
      <PageHeader
        title="Universal Dataset & AutoML Wizard"
        description={`Manage isolated datasets for "${activeProfile?.name}" (${activeProfile?.industry_label}). Upload any historical CSV and let ChurnGuard automatically inspect, clean, map, and train models.`}
        actions={
          <>
            <a href={api.getDatasetTemplateUrl(industry)} download className="btn-secondary text-xs">
              <Download className="h-3.5 w-3.5" /> {industry.toUpperCase()} Template CSV
            </a>
            <button onClick={handleGenerateSynthetic} disabled={generating} className="btn-primary text-xs">
              {generating ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
              Generate Synthetic {INDUSTRY_OPTIONS.find((i) => i.key === industry)?.label} + AutoML
            </button>
          </>
        }
      />

      {error && <ErrorBanner message={error} />}
      {notice && <InfoCallout tone="success">{notice}</InfoCallout>}

      {/* Step 1: Upload & Auto-Inspect */}
      <form onSubmit={handleUploadAndTrain} className="card p-6 space-y-5">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
          <div>
            <label className="block font-medium text-slate-600 dark:text-slate-400 mb-1">Dataset Name</label>
            <input
              type="text"
              placeholder="e.g. Historical Q4 Churn Export"
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="input-field"
            />
          </div>
          <div>
            <label className="block font-medium text-slate-600 dark:text-slate-400 mb-1">Industry Schema</label>
            <select value={industry} onChange={(e) => setIndustry(e.target.value as IndustryKey)} className="input-field">
              {INDUSTRY_OPTIONS.map((opt) => (
                <option key={opt.key} value={opt.key}>{opt.label}</option>
              ))}
            </select>
          </div>
          <div className="flex flex-col justify-end gap-1.5 pb-1">
            <label className="inline-flex items-center gap-2 cursor-pointer text-slate-700 dark:text-slate-300">
              <input
                type="checkbox"
                checked={autoTrain}
                onChange={(e) => setAutoTrain(e.target.checked)}
                className="rounded accent-brand-600"
              />
              Run AutoML training immediately
            </label>
            <label className="inline-flex items-center gap-2 cursor-pointer text-slate-700 dark:text-slate-300">
              <input
                type="checkbox"
                checked={isSynthetic}
                onChange={(e) => setIsSynthetic(e.target.checked)}
                className="rounded accent-brand-600"
              />
              Mark as synthetic data
            </label>
          </div>
        </div>

        <label className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 dark:border-slate-700 p-6 cursor-pointer hover:border-brand-500 transition">
          <UploadCloud className="h-7 w-7 text-slate-400 mb-1.5" />
          <span className="text-sm font-medium text-slate-700 dark:text-slate-200">
            {file ? `${file.name} (${(file.size / 1024).toFixed(1)} KB)` : 'Select any historical CSV file (max 20 MB)'}
          </span>
          <span className="text-[11px] text-slate-400 mt-0.5">
            Automatically detects column types, missingness, ID, target churn label & timestamps
          </span>
          <input type="file" accept=".csv" className="hidden" onChange={(e) => handleFilePick(e.target.files?.[0] || null)} />
        </label>

        {inspecting && (
          <div className="flex items-center gap-2 text-xs text-brand-600 dark:text-brand-400">
            <Loader2 className="h-4 w-4 animate-spin" /> Inspecting CSV columns, data types, and churn label quality...
          </div>
        )}

        {/* Step 2: Inspection & Mapping Preview */}
        {inspection && (
          <div className="space-y-4 border-t border-slate-200 dark:border-slate-800 pt-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold flex items-center gap-1.5">
                <Search className="h-4 w-4 text-brand-500" /> Auto-Inspection Summary
              </h3>
              <span
                className={`rounded-full px-2.5 py-0.5 text-xs font-semibold border ${
                  inspection.ready_for_training
                    ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30'
                    : 'bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/30'
                }`}
              >
                {inspection.ready_for_training ? 'Ready for Supervised AutoML' : 'Not Ready for AutoML Training'}
              </span>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div className="rounded-lg bg-slate-50 dark:bg-slate-900/60 p-3">
                <div className="text-slate-400">Rows / Columns</div>
                <div className="font-bold text-sm">{inspection.row_count.toLocaleString()} × {inspection.column_count}</div>
              </div>
              <div className="rounded-lg bg-slate-50 dark:bg-slate-900/60 p-3">
                <div className="text-slate-400">Labeled Records</div>
                <div className="font-bold text-sm">{inspection.labeled_rows.toLocaleString()} ({inspection.positive_count} churned)</div>
              </div>
              <div className="rounded-lg bg-slate-50 dark:bg-slate-900/60 p-3">
                <div className="text-slate-400">Historical Churn Rate</div>
                <div className="font-bold text-sm">
                  {inspection.actual_churn_rate !== null ? `${(inspection.actual_churn_rate * 100).toFixed(1)}%` : 'Unlabeled'}
                </div>
              </div>
              <div className="rounded-lg bg-slate-50 dark:bg-slate-900/60 p-3">
                <div className="text-slate-400">Duplicates Found</div>
                <div className="font-bold text-sm">{inspection.duplicate_count}</div>
              </div>
            </div>

            {inspection.warnings.length > 0 && (
              <div className="space-y-1.5">
                {inspection.warnings.map((w, i) => (
                  <div key={i} className="flex items-start gap-2 rounded-lg bg-amber-500/10 border border-amber-500/30 px-3 py-2 text-xs text-amber-800 dark:text-amber-200">
                    <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                    <span>{w}</span>
                  </div>
                ))}
              </div>
            )}

            {/* Column Role Overrides */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
              <div>
                <label className="block font-medium text-slate-600 dark:text-slate-400 mb-1">Churn Target Column</label>
                <select
                  value={targetCol}
                  onChange={(e) => {
                    setTargetCol(e.target.value)
                    if (file) runInspection(file, { target: e.target.value, id: idCol, ts: tsCol })
                  }}
                  className="input-field"
                >
                  <option value="">(None / Unlabeled Scoring Only)</option>
                  {inspection.columns.map((c) => (
                    <option key={c.name} value={c.name}>{c.name} ({c.dtype})</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block font-medium text-slate-600 dark:text-slate-400 mb-1">Customer ID Column</label>
                <select value={idCol} onChange={(e) => setIdCol(e.target.value)} className="input-field">
                  <option value="">(Auto-generate IDs)</option>
                  {inspection.columns.map((c) => (
                    <option key={c.name} value={c.name}>{c.name}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block font-medium text-slate-600 dark:text-slate-400 mb-1">Timestamp Column (for Trends)</label>
                <select value={tsCol} onChange={(e) => setTsCol(e.target.value)} className="input-field">
                  <option value="">(None — No Trend Chart)</option>
                  {inspection.columns.map((c) => (
                    <option key={c.name} value={c.name}>{c.name}</option>
                  ))}
                </select>
              </div>
            </div>

            {/* Column Schema & Exclude Toggles */}
            <div className="overflow-x-auto max-h-56 border border-slate-200 dark:border-slate-800 rounded-lg">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-slate-50 dark:bg-slate-900 border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <tr>
                    <th className="py-2 px-3">Use</th>
                    <th className="py-2 px-3">Column</th>
                    <th className="py-2 px-3">Type</th>
                    <th className="py-2 px-3">Missing</th>
                    <th className="py-2 px-3">Unique</th>
                    <th className="py-2 px-3">Role / Note</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {inspection.columns.map((c) => {
                    const isSpecial = c.name === targetCol || c.name === idCol || c.name === tsCol
                    const excluded = excludedCols.includes(c.name)
                    return (
                      <tr key={c.name}>
                        <td className="py-1.5 px-3">
                          <input
                            type="checkbox"
                            disabled={isSpecial}
                            checked={!excluded && !isSpecial}
                            onChange={() => toggleExclude(c.name)}
                            className="accent-brand-600"
                          />
                        </td>
                        <td className="py-1.5 px-3 font-mono font-medium">{c.name}</td>
                        <td className="py-1.5 px-3">{c.dtype}</td>
                        <td className="py-1.5 px-3">{c.missing_pct}%</td>
                        <td className="py-1.5 px-3">{c.unique_count}</td>
                        <td className="py-1.5 px-3 text-slate-500">
                          {c.name === targetCol ? 'Target' : c.name === idCol ? 'Identifier' : c.name === tsCol ? 'Timestamp' : c.exclusion_reason || 'Feature'}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}

        <div className="flex justify-end">
          <button type="submit" disabled={!file || uploading} className="btn-primary">
            {uploading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            {autoTrain && inspection?.ready_for_training ? 'Ingest & Train AutoML Models' : 'Ingest & Clean Dataset'}
          </button>
        </div>
      </form>

      {/* Registered Datasets for Active Profile */}
      <div className="card overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800">
          <h2 className="text-sm font-semibold">Datasets in "{activeProfile?.name}"</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/50 text-slate-500">
                <th className="px-4 py-3 font-medium">Dataset</th>
                <th className="px-4 py-3 font-medium">Provenance</th>
                <th className="px-4 py-3 font-medium">Target / ID</th>
                <th className="px-4 py-3 font-medium">Rows</th>
                <th className="px-4 py-3 font-medium">Churn Rate</th>
                <th className="px-4 py-3 font-medium text-right">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {datasets.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-4 py-10 text-center text-slate-500">
                    No datasets uploaded yet for this profile. Upload a CSV or generate a clearly labeled synthetic cohort above.
                  </td>
                </tr>
              ) : (
                datasets.map((ds) => (
                  <tr key={ds.id}>
                    <td className="px-4 py-3">
                      <div className="font-semibold text-slate-900 dark:text-white">{ds.name}</div>
                      <div className="text-slate-500 capitalize">{ds.domain} · {ds.filename || ds.source_type}</div>
                    </td>
                    <td className="px-4 py-3">
                      {ds.is_synthetic ? (
                        <span className="rounded-full bg-amber-500/15 border border-amber-500/30 px-2 py-0.5 text-[11px] font-medium text-amber-700 dark:text-amber-300">
                          Synthetic
                        </span>
                      ) : (
                        <span className="rounded-full bg-emerald-500/15 border border-emerald-500/30 px-2 py-0.5 text-[11px] font-medium text-emerald-700 dark:text-emerald-300">
                          Real Data
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-3 font-mono text-[11px] text-slate-500">
                      {ds.target_column || '—'} / {ds.id_column || 'auto'}
                    </td>
                    <td className="px-4 py-3 font-medium">{ds.row_count.toLocaleString()}</td>
                    <td className="px-4 py-3">
                      {ds.actual_churn_rate !== null ? `${(ds.actual_churn_rate * 100).toFixed(1)}%` : 'Unlabeled'}
                    </td>
                    <td className="px-4 py-3 text-right">
                      {ds.is_active ? (
                        <span className="inline-flex items-center gap-1 font-semibold text-emerald-600 dark:text-emerald-400">
                          <CheckCircle2 className="h-3.5 w-3.5" /> Active
                        </span>
                      ) : (
                        <button onClick={() => handleActivate(ds.id)} className="btn-secondary py-1 px-2.5 text-xs">
                          Activate
                        </button>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}

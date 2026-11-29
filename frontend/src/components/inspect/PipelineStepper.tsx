import { Check, Circle, Loader2, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import type { ProductMode, Status, TimingsMs } from '@/api/types'
import { formatMs } from '@/lib/utils'
import { cn } from '@/lib/utils'

const REFERENCE_STEPS: Array<{ label: string; key: keyof TimingsMs | null }> = [
  { label: 'Preprocess', key: 'preprocess' },
  { label: 'Copper map', key: null },
  { label: 'Match product', key: 'match' },
  { label: 'Align', key: 'align' },
  { label: 'Tile comparison', key: 'compare' },
  { label: 'Classify', key: 'classify' },
  { label: 'Report', key: null },
]

const ANOMALY_STEPS: Array<{ label: string; key: keyof TimingsMs | null }> = [
  { label: 'Preprocess', key: 'preprocess' },
  { label: 'Feature extraction', key: null },
  { label: 'Anomaly scoring', key: 'compare' },
  { label: 'Localise', key: 'classify' },
  { label: 'Report', key: null },
]

const MS_PER_STEP = 650 // purely cosmetic pacing for the "animate while waiting" progress illusion

/** Ticks up while `running` is true, so the stepper can visibly progress
 * through steps before the real result (and its real timings_ms) arrives.
 * Resets to 0 whenever a new run starts. */
function useElapsedMs(running: boolean): number {
  const [elapsed, setElapsed] = useState(0)
  const startRef = useRef<number | null>(null)

  useEffect(() => {
    if (!running) {
      startRef.current = null
      setElapsed(0)
      return
    }
    startRef.current = performance.now()
    const id = window.setInterval(() => {
      setElapsed(performance.now() - (startRef.current ?? performance.now()))
    }, 100)
    return () => window.clearInterval(id)
  }, [running])

  return elapsed
}

export function PipelineStepper({
  mode,
  running,
  timings,
  status = null,
  compact = false,
}: {
  mode: ProductMode
  running: boolean
  timings: TimingsMs | null
  status?: Status | null
  compact?: boolean
}) {
  const steps = mode === 'reference' ? REFERENCE_STEPS : ANOMALY_STEPS
  const errored = status === 'ERROR'
  const done = !running && timings !== null && !errored
  const elapsedMs = useElapsedMs(running)
  // Cosmetic only — never used to claim a step is actually finished.
  const activeIndex = running ? Math.min(steps.length - 1, Math.floor(elapsedMs / MS_PER_STEP)) : -1

  // The backend can only fail an inspection before or during product
  // matching (a bad upload fails before `preprocess` ever completes; every
  // other ERROR — unknown/disconnected product, or no match found — fails
  // at "Match product", even though match_ms can be nonzero there too, if
  // time was spent attempting a match that didn't pan out). Everything
  // before the failed step completed; nothing after it ever ran.
  const matchStepIndex = steps.findIndex((s) => s.key === 'match')
  const failIndex = errored && timings ? (timings.preprocess > 0 ? matchStepIndex : 0) : -1

  function stepIcon(i: number) {
    if (errored) {
      if (i < failIndex) return <Check className="h-3 w-3" />
      if (i === failIndex) return <X className="h-3 w-3" />
      return i + 1
    }
    if (done) return <Check className="h-3 w-3" />
    if (running && i < activeIndex) return <Circle className="h-2.5 w-2.5 fill-current" />
    if (running && i === activeIndex) return <Loader2 className="h-3 w-3 animate-spin" />
    return i + 1
  }

  function stepStyle(i: number) {
    if (errored) {
      if (i < failIndex) return 'border-pass bg-pass/10 text-pass'
      if (i === failIndex) return 'border-reject bg-reject/10 text-reject'
      return 'border-border text-muted'
    }
    if (done) return 'border-pass bg-pass/10 text-pass'
    if (running && i <= activeIndex) return 'border-brand/40 bg-brand/5 text-brand'
    return 'border-border text-muted'
  }

  if (compact) {
    return (
      <div className="flex items-center gap-3 overflow-x-auto rounded-[8px] border border-border bg-surface px-3 py-2">
        <div className="flex items-center gap-1.5">
          {steps.map((step, i) => (
            <span
              key={step.label}
              title={step.label}
              className={cn('flex h-5 w-5 shrink-0 items-center justify-center rounded-full border text-[10px]', stepStyle(i))}
            >
              {stepIcon(i)}
            </span>
          ))}
        </div>
        <span className="text-xs text-muted">
          {running ? `Running… ${formatMs(elapsedMs)}` : errored ? 'Failed' : 'Pipeline'}
        </span>
        {(done || (errored && timings)) && (
          <span className={cn('ml-auto whitespace-nowrap font-mono text-xs font-medium', errored ? 'text-reject' : 'text-text')}>
            Total {formatMs(timings!.total)}
          </span>
        )}
      </div>
    )
  }

  return (
    <div className="flex flex-col gap-1">
      <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">Pipeline</p>
      {steps.map((step, i) => (
        <div key={step.label} className="flex items-center gap-2 py-1.5 text-sm">
          <span className={cn('flex h-5 w-5 shrink-0 items-center justify-center rounded-full border text-[10px]', stepStyle(i))}>
            {stepIcon(i)}
          </span>
          <span className={cn('flex-1', done || (errored && i <= failIndex) || (running && i <= activeIndex) ? 'text-text' : 'text-muted')}>
            {step.label}
          </span>
          {((done && step.key) || (errored && i < failIndex && step.key)) && (
            <span className="font-mono text-xs text-muted">{formatMs(timings![step.key as keyof TimingsMs])}</span>
          )}
        </div>
      ))}
      {running && (
        <div className="mt-2 flex items-center justify-between border-t border-border pt-2 text-sm font-medium text-muted">
          <span>Running…</span>
          <span className="font-mono">{formatMs(elapsedMs)}</span>
        </div>
      )}
      {done && (
        <div className="mt-2 flex items-center justify-between border-t border-border pt-2 text-sm font-medium">
          <span>Total</span>
          <span className="font-mono">{formatMs(timings.total)}</span>
        </div>
      )}
      {errored && timings && (
        <div className="mt-2 flex items-center justify-between border-t border-border pt-2 text-sm font-medium text-reject">
          <span>Failed — total</span>
          <span className="font-mono">{formatMs(timings.total)}</span>
        </div>
      )}
    </div>
  )
}

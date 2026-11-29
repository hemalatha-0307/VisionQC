import type { AnomalyInfo } from '@/api/types'

export function AnomalyGauge({ anomaly }: { anomaly: AnomalyInfo }) {
  // The anomaly score is a raw PatchCore patch-distance (not a 0-1
  // probability), so the bar is scaled relative to 2x the threshold —
  // the threshold always sits at the midpoint, which stays meaningful
  // whatever the underlying distance scale happens to be.
  const scale = Math.max(anomaly.threshold * 2, 1e-6)
  const pct = Math.min(100, (anomaly.score / scale) * 100)
  const thresholdPct = 50
  const over = anomaly.score >= anomaly.threshold

  return (
    <div className="rounded-[8px] border border-border bg-bg p-3">
      <div className="mb-1 flex items-center justify-between text-xs text-muted">
        <span>Anomaly score</span>
        <span className="font-mono">
          {anomaly.score.toFixed(3)} / threshold {anomaly.threshold.toFixed(3)}
        </span>
      </div>
      <div className="relative h-2 rounded-full bg-border">
        <div
          className="absolute h-2 rounded-full"
          style={{ width: `${pct}%`, backgroundColor: over ? '#B91C1C' : '#15803D' }}
        />
        <div className="absolute top-0 h-2 w-0.5 bg-text" style={{ left: `${thresholdPct}%` }} aria-hidden />
      </div>
      <p className="mt-1 text-[10px] text-muted">{over ? 'Above threshold — rejected' : 'Below threshold — passed'}</p>
    </div>
  )
}

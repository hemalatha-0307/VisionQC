export function LotSummaryBar({
  total,
  passed,
  rejected,
  errors,
}: {
  total: number
  passed: number
  rejected: number
  errors: number
}) {
  const done = passed + rejected + errors
  const yieldPct = done > 0 ? (passed / done) * 100 : 0

  return (
    <div className="flex items-center gap-6 rounded-[8px] border border-border bg-surface p-4 text-sm">
      <div>
        <p className="text-xs text-muted">Processed</p>
        <p className="font-mono font-semibold">{done} / {total}</p>
      </div>
      <div>
        <p className="text-xs text-muted">Passed</p>
        <p className="font-mono font-semibold text-pass">{passed}</p>
      </div>
      <div>
        <p className="text-xs text-muted">Rejected</p>
        <p className="font-mono font-semibold text-reject">{rejected}</p>
      </div>
      <div>
        <p className="text-xs text-muted">Errors</p>
        <p className="font-mono font-semibold text-warn">{errors}</p>
      </div>
      <div>
        <p className="text-xs text-muted">Yield</p>
        <p className="font-mono font-semibold">{yieldPct.toFixed(1)}%</p>
      </div>
    </div>
  )
}

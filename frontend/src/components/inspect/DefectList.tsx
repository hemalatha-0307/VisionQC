import { useMemo, useState } from 'react'
import type { Defect, Severity } from '@/api/types'
import { Badge } from '@/components/ui/badge'
import { DEFECT_COLORS } from '@/constants/colors'
import { cn, titleCase } from '@/lib/utils'

const SEVERITIES: Severity[] = ['critical', 'major', 'minor']

function severityBadgeVariant(s: Severity) {
  return s
}

export function DefectList({
  defects,
  selectedId,
  hoveredId,
  onHover,
  onSelect,
}: {
  defects: Defect[]
  selectedId: number | null
  hoveredId: number | null
  onHover: (id: number | null) => void
  onSelect: (id: number) => void
}) {
  const [severityFilter, setSeverityFilter] = useState<Severity | null>(null)

  const severityCounts = useMemo(() => {
    const counts: Record<Severity, number> = { critical: 0, major: 0, minor: 0 }
    for (const d of defects) counts[d.severity]++
    return counts
  }, [defects])

  const filtered = useMemo(
    () => (severityFilter ? defects.filter((d) => d.severity === severityFilter) : defects),
    [defects, severityFilter],
  )

  return (
    <div className="flex min-h-0 flex-col gap-2">
      <div className="flex items-center gap-1">
        {SEVERITIES.map((s) => (
          <button
            key={s}
            type="button"
            onClick={() => setSeverityFilter(severityFilter === s ? null : s)}
            className={cn(
              'rounded-full border px-2 py-0.5 text-[11px] capitalize transition-colors',
              severityFilter === s ? 'border-brand text-brand' : 'border-border text-muted hover:text-text',
            )}
          >
            {s} {severityCounts[s]}
          </button>
        ))}
      </div>

      <div
        role="listbox"
        aria-label="Defects"
        className="flex min-h-[180px] max-h-[calc(100vh-420px)] flex-col gap-1 overflow-y-auto"
      >
        {filtered.map((d) => {
          const active = d.id === selectedId
          return (
            <div
              key={d.id}
              role="option"
              aria-selected={active}
              tabIndex={0}
              onMouseEnter={() => onHover(d.id)}
              onMouseLeave={() => onHover(null)}
              onClick={() => onSelect(d.id)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') onSelect(d.id)
              }}
              className={cn(
                'flex shrink-0 cursor-pointer flex-col gap-0.5 rounded-[8px] border px-2 py-1.5 text-xs transition-colors',
                active ? 'border-brand bg-brand/5' : 'border-border',
                d.id === hoveredId && !active && 'bg-bg',
              )}
            >
              <div className="flex items-center gap-2">
                <span
                  className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[10px] font-semibold text-white"
                  style={{ backgroundColor: DEFECT_COLORS[d.type] }}
                >
                  {d.id}
                </span>
                <span className="min-w-0 flex-1 truncate font-medium text-text">{titleCase(d.type)}</span>
                <Badge variant={severityBadgeVariant(d.severity)} className="shrink-0">
                  {d.severity}
                </Badge>
              </div>
              <div className="whitespace-nowrap pl-7 font-mono text-[11px] text-muted">
                x {d.center_mm[0].toFixed(1)}, y {d.center_mm[1].toFixed(1)} mm · {d.area_mm2.toFixed(2)} mm² ·{' '}
                {(d.confidence * 100).toFixed(0)}%
              </div>
            </div>
          )
        })}
        {filtered.length === 0 && <p className="py-4 text-center text-xs text-muted">No defects match this filter.</p>}
      </div>
    </div>
  )
}

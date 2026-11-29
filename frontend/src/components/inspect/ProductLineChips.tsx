import type { ProductLine } from '@/api/types'
import { LINE_COLORS, LINE_LABELS } from '@/constants/colors'
import { cn } from '@/lib/utils'

const LINES: ProductLine[] = ['pcb', 'label', 'object']

export function ProductLineChips({
  value,
  onChange,
}: {
  value: ProductLine | null
  onChange: (line: ProductLine | null) => void
}) {
  return (
    <div className="flex items-center gap-2" role="group" aria-label="Filter by product line">
      {LINES.map((line) => {
        const active = value === line
        return (
          <button
            key={line}
            type="button"
            onClick={() => onChange(active ? null : line)}
            className={cn(
              'flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition-colors',
              active ? 'border-transparent text-white' : 'border-border text-muted hover:text-text',
            )}
            style={active ? { backgroundColor: LINE_COLORS[line] } : undefined}
            aria-pressed={active}
          >
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: active ? '#fff' : LINE_COLORS[line] }}
              aria-hidden
            />
            {LINE_LABELS[line]}
          </button>
        )
      })}
    </div>
  )
}

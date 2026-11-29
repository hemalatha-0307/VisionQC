import type { Summary } from '@/api/types'
import { DEFECT_COLORS } from '@/constants/colors'
import { titleCase } from '@/lib/utils'

export function SummaryChips({ summary }: { summary: Summary }) {
  if (Object.keys(summary.by_type).length === 0) return null

  return (
    <div className="flex flex-wrap gap-1.5">
      {Object.entries(summary.by_type).map(([type, count]) => (
        <span
          key={type}
          className="flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px]"
          style={{ borderColor: DEFECT_COLORS[type as keyof typeof DEFECT_COLORS] }}
        >
          <span
            className="h-1.5 w-1.5 rounded-full"
            style={{ backgroundColor: DEFECT_COLORS[type as keyof typeof DEFECT_COLORS] }}
          />
          {titleCase(type)} · {count}
        </span>
      ))}
    </div>
  )
}

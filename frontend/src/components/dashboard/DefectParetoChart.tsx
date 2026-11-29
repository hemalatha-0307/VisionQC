import {
  Bar,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { DefectParetoEntry } from '@/api/types'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import { DEFECT_COLORS } from '@/constants/colors'
import { titleCase } from '@/lib/utils'

export function DefectParetoChart({ data }: { data: DefectParetoEntry[] }) {
  const total = data.reduce((sum, d) => sum + d.count, 0)
  let cumulative = 0
  const rows = data.map((d) => {
    cumulative += d.count
    return { ...d, label: titleCase(d.type), cumulativePct: total > 0 ? (cumulative / total) * 100 : 0 }
  })

  return (
    <Card>
      <CardHeader>
        <CardTitle>Defect Pareto</CardTitle>
      </CardHeader>
      <CardContent className="h-72">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={rows} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border)" vertical={false} />
            <XAxis dataKey="label" tick={{ fontSize: 11 }} interval={0} angle={-20} textAnchor="end" height={60} />
            <YAxis yAxisId="left" tick={{ fontSize: 11 }} />
            <YAxis yAxisId="right" orientation="right" domain={[0, 100]} tick={{ fontSize: 11 }} />
            <Tooltip />
            <Bar yAxisId="left" dataKey="count" radius={[4, 4, 0, 0]}>
              {rows.map((r) => (
                <Cell key={r.type} fill={DEFECT_COLORS[r.type as keyof typeof DEFECT_COLORS]} />
              ))}
            </Bar>
            <Line yAxisId="right" type="monotone" dataKey="cumulativePct" stroke="#0F172A" strokeWidth={2} dot={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </CardContent>
    </Card>
  )
}

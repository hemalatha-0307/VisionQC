import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { ProductLine } from '@/api/types'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { LINE_COLORS, LINE_LABELS } from '@/constants/colors'

export function YieldByLineChart({ data }: { data: Record<ProductLine, number> }) {
  const rows = (Object.keys(data) as ProductLine[]).map((line) => ({
    line,
    label: LINE_LABELS[line],
    yield: data[line],
  }))

  return (
    <Card>
      <CardHeader>
        <CardTitle>Yield by product line</CardTitle>
      </CardHeader>
      <CardContent className="h-56">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border)" vertical={false} />
            <XAxis dataKey="label" tick={{ fontSize: 12 }} />
            <YAxis domain={[0, 100]} tick={{ fontSize: 12 }} />
            <Tooltip formatter={(v) => `${Number(v).toFixed(1)}%`} />
            <Bar dataKey="yield" radius={[4, 4, 0, 0]}>
              {rows.map((r) => (
                <Cell key={r.line} fill={LINE_COLORS[r.line]} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </CardContent>
    </Card>
  )
}

import type { ReactNode } from 'react'
import { Card, CardContent } from '@/components/ui/card'

export function KpiCard({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <Card>
      <CardContent className="flex flex-col gap-1">
        <span className="text-xs text-muted">{label}</span>
        <span className="font-mono text-2xl font-semibold text-text">{value}</span>
        {hint && <span className="text-xs text-muted">{hint}</span>}
      </CardContent>
    </Card>
  )
}

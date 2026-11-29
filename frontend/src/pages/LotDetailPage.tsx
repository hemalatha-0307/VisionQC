import { useQuery } from '@tanstack/react-query'
import { Link, useParams } from 'react-router-dom'
import { USE_MOCK } from '@/api/client'
import { getLot } from '@/api/lots'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { formatDate } from '@/lib/utils'

function statusVariant(status: string) {
  if (status === 'PASS') return 'pass'
  if (status === 'REJECT') return 'reject'
  return 'warn'
}

export default function LotDetailPage() {
  const { lotId } = useParams()
  const { data, isLoading, isError } = useQuery({
    queryKey: ['lot', lotId],
    queryFn: () => getLot(lotId!),
    enabled: !!lotId,
  })

  if (isLoading) return <Skeleton className="h-64 w-full" />
  if (isError || !data) {
    return (
      <div className="flex flex-col items-center gap-2 py-16 text-center">
        <p className="text-sm text-muted">Lot not found.</p>
        <Button asChild variant="secondary">
          <Link to="/lots">Back to lots</Link>
        </Button>
      </div>
    )
  }

  const { summary: lot, inspections } = data

  return (
    <div className="flex flex-col gap-4">
      <Link to="/lots" className="text-xs text-muted hover:text-text">
        ← Back to lots
      </Link>
      <Card>
        <CardHeader>
          <CardTitle>{lot.name}</CardTitle>
          <p className="font-mono text-[10px] text-muted">{lot.id}</p>
        </CardHeader>
        <CardContent className="grid grid-cols-2 gap-4 text-sm sm:grid-cols-4">
          <div>
            <p className="text-xs text-muted">Product</p>
            <p>{lot.product}</p>
          </div>
          <div>
            <p className="text-xs text-muted">Created</p>
            <p className="font-mono text-xs">{formatDate(lot.created_at)}</p>
          </div>
          <div>
            <p className="text-xs text-muted">Total</p>
            <p className="font-mono">{lot.total}</p>
          </div>
          <div>
            <p className="text-xs text-muted">Yield</p>
            <p className="font-mono">{lot.yield_pct.toFixed(1)}%</p>
          </div>
        </CardContent>
        <CardContent className="flex gap-2 pt-0">
          <Badge variant="pass">{lot.passed} passed</Badge>
          <Badge variant="reject">{lot.rejected} rejected</Badge>
          <Badge variant="warn">{lot.errors} errors</Badge>
        </CardContent>
        {!USE_MOCK && (
          <CardContent className="pt-0">
            <Button variant="outline" size="sm" onClick={() => window.open(`/api/lots/${lot.id}/report.csv`, '_blank')}>
              Export CSV
            </Button>
          </CardContent>
        )}
      </Card>

      {inspections.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Boards in this lot</CardTitle>
          </CardHeader>
          <CardContent className="p-0">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border text-left text-xs text-muted">
                  <th className="px-4 py-2">Time</th>
                  <th className="px-4 py-2">Status</th>
                  <th className="px-4 py-2">Defects</th>
                  <th className="px-4 py-2 text-right"> </th>
                </tr>
              </thead>
              <tbody>
                {inspections.map((insp) => (
                  <tr key={insp.id} className="border-b border-border last:border-0">
                    <td className="px-4 py-2 font-mono text-xs">{formatDate(insp.created_at)}</td>
                    <td className="px-4 py-2">
                      <Badge variant={statusVariant(insp.status)}>{insp.status}</Badge>
                    </td>
                    <td className="px-4 py-2 font-mono">{insp.summary.total}</td>
                    <td className="px-4 py-2 text-right">
                      <Link to={`/inspect/${insp.id}`} className="text-xs text-brand hover:underline">
                        Open
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>
      )}

      <Button asChild className="w-fit">
        <Link to="/inspect">Open a board in the Inspect workspace</Link>
      </Button>
    </div>
  )
}

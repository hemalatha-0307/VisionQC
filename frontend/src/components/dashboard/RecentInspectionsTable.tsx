import { Link } from 'react-router-dom'
import type { RecentInspection } from '@/api/types'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { formatDate } from '@/lib/utils'

function statusVariant(status: RecentInspection['status']) {
  if (status === 'PASS') return 'pass'
  if (status === 'REJECT') return 'reject'
  return 'warn'
}

export function RecentInspectionsTable({ rows }: { rows: RecentInspection[] }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Recent inspections</CardTitle>
      </CardHeader>
      <CardContent className="p-0">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-border text-left text-xs text-muted">
              <th className="px-4 py-2">Time</th>
              <th className="px-4 py-2">Product</th>
              <th className="px-4 py-2">Lot</th>
              <th className="px-4 py-2">Status</th>
              <th className="px-4 py-2 text-right"> </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id} className="border-b border-border last:border-0">
                <td className="px-4 py-2 font-mono text-xs">{formatDate(r.created_at)}</td>
                <td className="px-4 py-2">{r.product}</td>
                <td className="px-4 py-2">
                  {r.lot_id ? (
                    <Link to={`/lots/${r.lot_id}`} className="text-xs text-brand hover:underline">
                      {r.lot_name ?? r.lot_id}
                    </Link>
                  ) : (
                    <span className="text-xs text-muted">—</span>
                  )}
                </td>
                <td className="px-4 py-2">
                  <Badge variant={statusVariant(r.status)}>{r.status}</Badge>
                </td>
                <td className="px-4 py-2 text-right">
                  <Link to={`/inspect/${r.id}`} className="text-xs text-brand hover:underline">
                    Open
                  </Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </CardContent>
    </Card>
  )
}

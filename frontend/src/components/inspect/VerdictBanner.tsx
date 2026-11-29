import { useQuery } from '@tanstack/react-query'
import { AlertTriangle } from 'lucide-react'
import { Link } from 'react-router-dom'
import { getLot } from '@/api/lots'
import type { InspectionResult } from '@/api/types'
import { Badge } from '@/components/ui/badge'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { STATUS_COLORS } from '@/constants/colors'
import { formatMs } from '@/lib/utils'

function LotLink({ lotId }: { lotId: string }) {
  const { data } = useQuery({ queryKey: ['lot', lotId], queryFn: () => getLot(lotId) })
  return (
    <Link to={`/lots/${lotId}`} className="text-xs font-medium text-brand hover:underline">
      Lot: {data?.summary.name ?? lotId}
    </Link>
  )
}

export function VerdictBanner({ result }: { result: InspectionResult }) {
  if (result.status === 'ERROR') {
    return (
      <div
        className="flex flex-col gap-2 rounded-[8px] border p-4"
        style={{ borderColor: STATUS_COLORS.ERROR, backgroundColor: `${STATUS_COLORS.ERROR}0d` }}
      >
        <div className="flex items-center gap-2">
          <AlertTriangle className="h-5 w-5 shrink-0" style={{ color: STATUS_COLORS.ERROR }} />
          <span className="text-lg font-bold" style={{ color: STATUS_COLORS.ERROR }}>
            ERROR
          </span>
        </div>
        <p className="text-sm text-text">{result.message ?? 'The inspection could not be completed.'}</p>
        <Link to="/products" className="text-xs font-medium text-brand hover:underline">
          See the product library →
        </Link>
      </div>
    )
  }

  const criticalCount = result.summary.by_severity.critical ?? 0
  const variant = result.status === 'PASS' ? 'pass' : 'reject'

  return (
    <div
      className="flex flex-col gap-1.5 rounded-[8px] border p-3"
      style={{ borderColor: STATUS_COLORS[result.status], backgroundColor: `${STATUS_COLORS[result.status]}0d` }}
    >
      <div className="flex items-center justify-between">
        <span className="text-base font-bold" style={{ color: STATUS_COLORS[result.status] }}>
          {result.status}
        </span>
        <Badge variant={variant}>{result.summary.total} defect{result.summary.total === 1 ? '' : 's'}</Badge>
      </div>
      {result.message && <p className="text-xs text-muted">{result.message}</p>}
      <dl className="grid grid-cols-2 gap-x-3 gap-y-1 text-xs">
        <div>
          <dt className="text-muted">Critical</dt>
          <dd className="font-mono font-semibold text-text">{criticalCount}</dd>
        </div>
        <div>
          <dt className="text-muted">Total time</dt>
          <dd className="font-mono text-text">{formatMs(result.timings_ms.total)}</dd>
        </div>
        <div className="min-w-0">
          <dt className="text-muted">Product</dt>
          {result.product?.name ? (
            <Tooltip>
              <TooltipTrigger asChild>
                <dd tabIndex={0} className="truncate text-text">
                  {result.product.name}
                </dd>
              </TooltipTrigger>
              <TooltipContent>{result.product.name}</TooltipContent>
            </Tooltip>
          ) : (
            <dd className="text-text">—</dd>
          )}
        </div>
        <div>
          <dt className="text-muted">Inspection ID</dt>
          <dd className="truncate font-mono text-text">{result.id.slice(0, 8)}</dd>
        </div>
      </dl>
      {result.lot_id && <LotLink lotId={result.lot_id} />}
    </div>
  )
}

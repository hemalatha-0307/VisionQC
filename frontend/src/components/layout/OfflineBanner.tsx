import { AlertTriangle, RefreshCw } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { useHealth } from '@/hooks/useHealth'

export function OfflineBanner() {
  const { data: health, refetch, isFetching } = useHealth()

  if (!health || health.status === 'ok') return null

  return (
    <div className="no-print flex items-center justify-between gap-3 border-b border-warn/30 bg-warn/10 px-6 py-2 text-sm text-warn">
      <div className="flex items-center gap-2">
        <AlertTriangle className="h-4 w-4 shrink-0" />
        <span>Can&apos;t reach the VisionQC engine. Start the backend and retry.</span>
      </div>
      <Button variant="outline" size="sm" onClick={() => refetch()} disabled={isFetching}>
        <RefreshCw className={isFetching ? 'h-3.5 w-3.5 animate-spin' : 'h-3.5 w-3.5'} />
        Retry
      </Button>
    </div>
  )
}

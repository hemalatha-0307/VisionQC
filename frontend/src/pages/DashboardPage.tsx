import { useQuery } from '@tanstack/react-query'
import { getDashboardStats } from '@/api/dashboard'
import { DefectParetoChart } from '@/components/dashboard/DefectParetoChart'
import { KpiCard } from '@/components/dashboard/KpiCard'
import { RecentInspectionsTable } from '@/components/dashboard/RecentInspectionsTable'
import { YieldByLineChart } from '@/components/dashboard/YieldByLineChart'
import { Skeleton } from '@/components/ui/skeleton'
import { useReviewQueue } from '@/hooks/useReviewQueue'

export default function DashboardPage() {
  const { data, isLoading, isError } = useQuery({ queryKey: ['dashboard'], queryFn: getDashboardStats })
  const { data: queue } = useReviewQueue()

  if (isLoading || !data) {
    return (
      <div className="grid grid-cols-4 gap-4">
        {Array.from({ length: 4 }).map((_, i) => (
          <Skeleton key={i} className="h-24" />
        ))}
      </div>
    )
  }

  if (isError) {
    return <p className="text-sm text-reject">Couldn't load dashboard data. Is the engine online?</p>
  }

  const lineYields = Object.values(data.yield_by_line)
  const overallYield = lineYields.length > 0 ? lineYields.reduce((a, b) => a + b, 0) / lineYields.length : 0

  return (
    <div className="flex flex-col gap-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard label="Inspections today" value={data.inspections_today} />
        <KpiCard label="Overall yield" value={`${overallYield.toFixed(1)}%`} />
        <KpiCard label="Pending reviews" value={queue?.length ?? 0} />
        <KpiCard label="Product lines live" value="1 / 3" hint="PCB active · labels & 3D coming soon" />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <DefectParetoChart data={data.defect_pareto} />
        <YieldByLineChart data={data.yield_by_line} />
      </div>

      <RecentInspectionsTable rows={data.recent} />
    </div>
  )
}

import {
  CircuitBoard,
  ClipboardCheck,
  Gauge,
  Layers,
  LayoutDashboard,
  PanelLeftClose,
  PanelLeftOpen,
  PackageSearch,
  ShieldCheck,
} from 'lucide-react'
import { NavLink } from 'react-router-dom'
import { Badge } from '@/components/ui/badge'
import { useHealth } from '@/hooks/useHealth'
import { useReviewQueue } from '@/hooks/useReviewQueue'
import { cn } from '@/lib/utils'

const APP_VERSION = '0.1.0'

const NAV_ITEMS: Array<{
  to: string
  label: string
  icon: typeof LayoutDashboard
  badge?: boolean
}> = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/inspect', label: 'Inspect', icon: CircuitBoard },
  { to: '/lots', label: 'Lots', icon: Layers },
  { to: '/review', label: 'Review', icon: ClipboardCheck, badge: true },
  { to: '/products', label: 'Products', icon: PackageSearch },
  { to: '/validation', label: 'Validation', icon: Gauge },
]

export function Sidebar({
  collapsed,
  onToggle,
}: {
  collapsed: boolean
  onToggle: () => void
}) {
  const { data: health } = useHealth()
  const { data: queue } = useReviewQueue()
  const pendingCount = queue?.length ?? 0

  return (
    <aside
      className={cn(
        'flex h-full flex-col border-r border-border bg-surface transition-all',
        collapsed ? 'w-16' : 'w-60',
      )}
    >
      <div className="flex items-center gap-2 px-4 py-4">
        <ShieldCheck className="h-6 w-6 shrink-0 text-brand" aria-hidden />
        {!collapsed && <span className="text-base font-semibold tracking-tight text-text">VisionQC</span>}
      </div>

      <nav className="flex-1 space-y-1 px-2" aria-label="Main navigation">
        {NAV_ITEMS.map(({ to, label, icon: Icon, badge }) => (
          <NavLink
            key={to}
            to={to}
            className={({ isActive }) =>
              cn(
                'flex items-center gap-3 rounded-[8px] px-3 py-2 text-sm font-medium transition-colors',
                isActive ? 'bg-brand/10 text-brand' : 'text-muted hover:bg-bg hover:text-text',
              )
            }
            end={to === '/'}
          >
            <Icon className="h-4 w-4 shrink-0" aria-hidden />
            {!collapsed && <span className="flex-1">{label}</span>}
            {!collapsed && badge && pendingCount > 0 && (
              <Badge variant="reject" className="mono-num">
                {pendingCount}
              </Badge>
            )}
          </NavLink>
        ))}
      </nav>

      <button
        type="button"
        onClick={onToggle}
        aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        className="flex items-center gap-2 px-4 py-2 text-xs text-muted hover:text-text"
      >
        {collapsed ? <PanelLeftOpen className="h-4 w-4" /> : <PanelLeftClose className="h-4 w-4" />}
        {!collapsed && 'Collapse'}
      </button>

      <div className="flex items-center gap-2 border-t border-border px-4 py-3 text-xs text-muted">
        <span
          className={cn(
            'h-2 w-2 rounded-full',
            health?.status === 'ok' ? 'bg-pass' : 'bg-reject',
          )}
          aria-hidden
        />
        {!collapsed && (
          <span className="font-mono">
            {health?.status === 'ok' ? 'Engine online' : 'Engine offline'} · v{APP_VERSION}
          </span>
        )}
      </div>
    </aside>
  )
}

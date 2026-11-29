import { Moon, Sun } from 'lucide-react'
import { Fragment } from 'react'
import { useLocation } from 'react-router-dom'
import { Switch } from '@/components/ui/switch'
import { useTheme } from '@/hooks/useTheme'

const TITLES: Record<string, string> = {
  '/': 'Dashboard',
  '/inspect': 'Inspect',
  '/lots': 'Lots',
  '/review': 'Review',
  '/products': 'Products',
  '/validation': 'Validation',
}

function breadcrumbFor(pathname: string): string[] {
  if (pathname === '/') return ['Dashboard']
  const parts = pathname.split('/').filter(Boolean)
  return ['VisionQC', ...parts.map((p) => p[0].toUpperCase() + p.slice(1))]
}

export function Topbar() {
  const { pathname } = useLocation()
  const { theme, toggle } = useTheme()
  const title = TITLES[pathname] ?? 'VisionQC'
  const crumbs = breadcrumbFor(pathname)

  return (
    <header className="flex items-center justify-between border-b border-border bg-surface px-6 py-3">
      <div>
        <h1 className="text-lg font-semibold text-text">{title}</h1>
        <div className="flex items-center gap-1 text-xs text-muted">
          {crumbs.map((c, i) => (
            <Fragment key={c + i}>
              {i > 0 && <span>/</span>}
              <span>{c}</span>
            </Fragment>
          ))}
        </div>
      </div>
      <div className="flex items-center gap-2">
        <Sun className="h-4 w-4 text-muted" aria-hidden />
        <Switch checked={theme === 'dark'} onCheckedChange={toggle} aria-label="Toggle dark mode" />
        <Moon className="h-4 w-4 text-muted" aria-hidden />
      </div>
    </header>
  )
}

import { useState } from 'react'
import { Outlet } from 'react-router-dom'
import { OfflineBanner } from './OfflineBanner'
import { Sidebar } from './Sidebar'
import { Topbar } from './Topbar'

export function AppLayout() {
  const [collapsed, setCollapsed] = useState(false)

  return (
    <div className="flex h-screen w-full overflow-hidden bg-bg print:h-auto print:overflow-visible">
      <div className="no-print">
        <Sidebar collapsed={collapsed} onToggle={() => setCollapsed((c) => !c)} />
      </div>
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="no-print">
          <Topbar />
          <OfflineBanner />
        </div>
        <main className="flex-1 overflow-y-auto overflow-x-hidden p-6 print:overflow-visible print:p-0">
          <Outlet />
        </main>
      </div>
    </div>
  )
}

import { Download, Printer } from 'lucide-react'
import type { InspectionResult } from '@/api/types'
import { Button } from '@/components/ui/button'

function downloadBlob(filename: string, content: string, type: string) {
  const blob = new Blob([content], { type })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}

function toCsv(result: InspectionResult): string {
  const header = ['id', 'type', 'severity', 'x1', 'y1', 'x2', 'y2', 'center_mm_x', 'center_mm_y', 'area_mm2', 'confidence', 'review']
  const rows = result.defects.map((d) => [
    d.id,
    d.type,
    d.severity,
    d.box[0],
    d.box[1],
    d.box[2],
    d.box[3],
    d.center_mm[0],
    d.center_mm[1],
    d.area_mm2,
    d.confidence,
    d.review,
  ])
  return [header, ...rows].map((r) => r.join(',')).join('\n')
}

export function ExportMenu({ result }: { result: InspectionResult }) {
  return (
    <div className="flex shrink-0 flex-wrap gap-2 border-t border-border pt-3">
      <Button
        variant="outline"
        size="sm"
        onClick={() => downloadBlob(`${result.id}.json`, JSON.stringify(result, null, 2), 'application/json')}
      >
        <Download className="h-4 w-4" /> Export JSON
      </Button>
      <Button variant="outline" size="sm" onClick={() => downloadBlob(`${result.id}.csv`, toCsv(result), 'text/csv')}>
        <Download className="h-4 w-4" /> Export CSV
      </Button>
      <Button variant="outline" size="sm" onClick={() => window.print()}>
        <Printer className="h-4 w-4" /> Print report
      </Button>
    </div>
  )
}

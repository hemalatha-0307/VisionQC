import type { InspectionResult } from '@/api/types'
import { formatDate, titleCase } from '@/lib/utils'

export function PrintReport({ result }: { result: InspectionResult }) {
  return (
    <div className="hidden print:block print:p-8">
      <h1 className="text-xl font-bold">VisionQC Inspection Report</h1>
      <p className="font-mono text-xs">{result.id}</p>
      <dl className="mt-4 grid grid-cols-2 gap-2 text-sm">
        <div><dt className="text-muted">Product</dt><dd>{result.product?.name ?? '—'}</dd></div>
        <div><dt className="text-muted">Timestamp</dt><dd>{formatDate(result.created_at)}</dd></div>
        <div><dt className="text-muted">Verdict</dt><dd>{result.status}</dd></div>
        <div><dt className="text-muted">Defects</dt><dd>{result.summary.total}</dd></div>
      </dl>
      <img src={result.images.annotated} alt="Annotated result" className="mt-4 w-full" />
      <table className="mt-4 w-full border-collapse text-sm">
        <thead>
          <tr className="border-b border-black text-left">
            <th className="py-1">#</th>
            <th>Type</th>
            <th>Severity</th>
            <th>Location (mm)</th>
            <th>Area (mm²)</th>
            <th>Review</th>
          </tr>
        </thead>
        <tbody>
          {result.defects.map((d) => (
            <tr key={d.id} className="border-b border-black/20">
              <td className="py-1">{d.id}</td>
              <td>{titleCase(d.type)}</td>
              <td>{d.severity}</td>
              <td>{d.center_mm[0].toFixed(1)}, {d.center_mm[1].toFixed(1)}</td>
              <td>{d.area_mm2.toFixed(2)}</td>
              <td>{d.review}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

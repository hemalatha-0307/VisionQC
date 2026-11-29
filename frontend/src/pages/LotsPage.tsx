import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback, useMemo, useState } from 'react'
import { useDropzone } from 'react-dropzone'
import { Link } from 'react-router-dom'
import { USE_MOCK } from '@/api/client'
import { getLots, productShortCode, runLot } from '@/api/lots'
import { getProducts } from '@/api/products'
import type { InspectionResult, LotSummary } from '@/api/types'
import { LotSummaryBar } from '@/components/lots/LotSummaryBar'
import { ThumbnailGrid, type LotItem } from '@/components/lots/ThumbnailGrid'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Skeleton } from '@/components/ui/skeleton'
import { formatDate } from '@/lib/utils'

async function downloadLotCsv(lot: LotSummary) {
  if (!USE_MOCK) {
    window.open(`/api/lots/${lot.id}/report.csv`, '_blank')
    return
  }
  const rows = [
    ['id', 'name', 'product', 'created_at', 'total', 'passed', 'rejected', 'errors', 'yield_pct'],
    [lot.id, lot.name, lot.product, lot.created_at, lot.total, lot.passed, lot.rejected, lot.errors, lot.yield_pct.toFixed(1)],
  ]
  const csv = rows.map((r) => r.join(',')).join('\n')
  const blob = new Blob([csv], { type: 'text/csv' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `${lot.id}.csv`
  a.click()
  URL.revokeObjectURL(url)
}

export default function LotsPage() {
  const queryClient = useQueryClient()
  const { data: products } = useQuery({ queryKey: ['products'], queryFn: getProducts })
  const { data: lots, isLoading } = useQuery({ queryKey: ['lots'], queryFn: getLots })

  const [productId, setProductId] = useState<string>('')
  const [lotName, setLotName] = useState('')
  const [items, setItems] = useState<LotItem[] | null>(null)
  const [results, setResults] = useState<Record<string, InspectionResult>>({})
  const [running, setRunning] = useState(false)

  const autoNamePreview = useMemo(() => {
    if (!productId) return ''
    const code = productShortCode(productId)
    const existing = lots?.filter((l) => l.name.startsWith(`LOT-${code}-`)).length ?? 0
    return `LOT-${code}-${String(existing + 1).padStart(3, '0')}`
  }, [productId, lots])

  const onDrop = useCallback(
    async (accepted: File[]) => {
      const product = products?.find((p) => p.id === productId)
      if (!product || accepted.length === 0) return

      const pending: LotItem[] = accepted.map((f) => ({
        id: URL.createObjectURL(f),
        previewUrl: URL.createObjectURL(f),
        status: 'pending',
      }))
      setItems(pending)
      setResults({})
      setRunning(true)

      await runLot({
        product,
        files: accepted,
        name: lotName,
        onItem: (index, result) => {
          setItems((prev) => {
            if (!prev) return prev
            const next = [...prev]
            next[index] = { ...next[index], id: result.id, status: result.status }
            return next
          })
          setResults((prev) => ({ ...prev, [result.id]: result }))
        },
      })
      setRunning(false)
      setLotName('')
      queryClient.invalidateQueries({ queryKey: ['lots'] })
    },
    [products, productId, lotName, queryClient],
  )

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/*': [] },
    disabled: !productId || running,
  })

  const summary = items
    ? {
        total: items.length,
        passed: items.filter((i) => i.status === 'PASS').length,
        rejected: items.filter((i) => i.status === 'REJECT').length,
        errors: items.filter((i) => i.status === 'ERROR').length,
      }
    : null

  return (
    <div className="flex flex-col gap-6">
      <Card>
        <CardHeader>
          <CardTitle>New lot</CardTitle>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          <div className="flex flex-wrap items-center gap-3">
            <Select value={productId} onValueChange={setProductId}>
              <SelectTrigger className="w-64">
                <SelectValue placeholder="Choose a product" />
              </SelectTrigger>
              <SelectContent>
                {products?.map((p) => (
                  <SelectItem key={p.id} value={p.id}>
                    {p.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <Input
              value={lotName}
              onChange={(e) => setLotName(e.target.value)}
              placeholder={autoNamePreview || 'Lot name (optional)'}
              className="w-56"
              aria-label="Lot name"
            />
          </div>

          <div
            {...getRootProps()}
            className={`flex cursor-pointer flex-col items-center justify-center gap-1 rounded-[8px] border-2 border-dashed p-8 text-center text-sm ${
              isDragActive ? 'border-brand bg-brand/5' : 'border-border'
            } ${!productId ? 'opacity-50' : ''}`}
          >
            <input {...getInputProps()} />
            <p className="font-medium text-text">Drop many images to run as a lot</p>
            <p className="text-xs text-muted">{productId ? 'Processed one by one' : 'Choose a product first'}</p>
          </div>

          {items && summary && (
            <>
              <LotSummaryBar total={summary.total} passed={summary.passed} rejected={summary.rejected} errors={summary.errors} />
              <ThumbnailGrid items={items} onOpen={(id) => window.open(`/inspect/${id}`, '_self')} />
            </>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Lot history</CardTitle>
        </CardHeader>
        <CardContent className="p-0">
          {isLoading ? (
            <div className="p-4"><Skeleton className="h-32 w-full" /></div>
          ) : (
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border text-left text-xs text-muted">
                  <th className="px-4 py-2">Lot</th>
                  <th className="px-4 py-2">Product</th>
                  <th className="px-4 py-2">Date</th>
                  <th className="px-4 py-2">Total</th>
                  <th className="px-4 py-2">Yield</th>
                  <th className="px-4 py-2 text-right"> </th>
                </tr>
              </thead>
              <tbody>
                {lots?.map((lot) => (
                  <tr key={lot.id} className="border-b border-border last:border-0">
                    <td className="px-4 py-2">
                      <Link to={`/lots/${lot.id}`} className="font-medium text-brand hover:underline">
                        {lot.name}
                      </Link>
                      <div className="font-mono text-[10px] text-muted">{lot.id}</div>
                    </td>
                    <td className="px-4 py-2">{lot.product}</td>
                    <td className="px-4 py-2 font-mono text-xs">{formatDate(lot.created_at)}</td>
                    <td className="px-4 py-2 font-mono">{lot.total}</td>
                    <td className="px-4 py-2 font-mono">{lot.yield_pct.toFixed(1)}%</td>
                    <td className="px-4 py-2 text-right">
                      <Button variant="ghost" size="sm" onClick={() => downloadLotCsv(lot)}>
                        Export CSV
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </CardContent>
      </Card>
    </div>
  )
}

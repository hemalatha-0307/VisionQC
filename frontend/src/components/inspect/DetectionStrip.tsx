import { AlertTriangle, CheckCircle2 } from 'lucide-react'
import { useState } from 'react'
import { isLineConnected } from '@/api/products'
import type { Product } from '@/api/types'
import { Button } from '@/components/ui/button'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { LINE_LABELS } from '@/constants/colors'

export function DetectionStrip({
  product,
  products,
  confidence,
  manual,
  onChangeProduct,
  onRun,
  running,
}: {
  product: Product
  products: Product[]
  confidence: number
  manual: boolean
  onChangeProduct: (productId: string) => void
  onRun: () => void
  running: boolean
}) {
  const [changing, setChanging] = useState(false)
  const connected = isLineConnected(product.line)

  return (
    <div className="flex flex-col gap-3 rounded-[8px] border border-border bg-surface p-4 sm:flex-row sm:items-center sm:justify-between">
      <div className="flex items-center gap-3">
        <CheckCircle2 className="h-5 w-5 text-brand" aria-hidden />
        <div>
          {changing ? (
            <Select
              value={product.id}
              onValueChange={(v) => {
                onChangeProduct(v)
                setChanging(false)
              }}
            >
              <SelectTrigger className="w-64">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {products.map((p) => (
                  <SelectItem key={p.id} value={p.id}>
                    {p.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          ) : (
            <>
              <p className="text-sm font-medium text-text">
                Detected: {product.name} · {product.mode} mode
              </p>
              <p className="font-mono text-xs text-muted">
                {manual ? 'Manually selected' : `Confidence ${(confidence * 100).toFixed(0)}%`} ·{' '}
                {LINE_LABELS[product.line]}
              </p>
            </>
          )}
        </div>
      </div>

      <div className="flex items-center gap-3">
        {!changing && (
          <button
            type="button"
            onClick={() => setChanging(true)}
            className="text-xs font-medium text-brand hover:underline"
          >
            Change
          </button>
        )}
        {connected ? (
          <Button onClick={onRun} disabled={running}>
            {running ? 'Running…' : 'Run inspection'}
          </Button>
        ) : null}
      </div>

      {!connected && (
        <div className="flex w-full items-start gap-2 rounded-[8px] border border-warn/30 bg-warn/10 p-3 text-sm text-warn sm:basis-full">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
          <div>
            <p className="font-medium">This product line isn't connected yet.</p>
            <p className="text-xs">
              When wired up, it will run {product.mode === 'anomaly' ? 'anomaly scoring against a learned model' : 'a golden-image comparison'} and
              report {product.defect_types.join(', ')} defects, the same way the PCB line does today.
            </p>
          </div>
        </div>
      )}
    </div>
  )
}

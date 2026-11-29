import { useMutation, useQuery } from '@tanstack/react-query'
import { useEffect, useMemo, useState } from 'react'
import { useParams, useSearchParams } from 'react-router-dom'
import { getProducts } from '@/api/products'
import { getInspection, identifyProduct, runInspection } from '@/api/inspections'
import type { InspectionResult, Product, ProductLine } from '@/api/types'
import { DefectDetailDrawer } from '@/components/inspect/DefectDetailDrawer'
import { DefectList } from '@/components/inspect/DefectList'
import { DetectionStrip } from '@/components/inspect/DetectionStrip'
import { DropZone } from '@/components/inspect/DropZone'
import { EmptyState } from '@/components/inspect/EmptyState'
import { ExportMenu } from '@/components/inspect/ExportMenu'
import { ImageViewer } from '@/components/inspect/ImageViewer'
import { PipelineStepper } from '@/components/inspect/PipelineStepper'
import { PrintReport } from '@/components/inspect/PrintReport'
import { ProductLineChips } from '@/components/inspect/ProductLineChips'
import { SummaryChips } from '@/components/inspect/SummaryChips'
import { VerdictBanner } from '@/components/inspect/VerdictBanner'
import { AnomalyGauge } from '@/components/inspect/AnomalyGauge'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Skeleton } from '@/components/ui/skeleton'
import { sampleUrlToFile, type SampleFile } from '@/constants/samples'
import { cn } from '@/lib/utils'

const MAX_FILE_BYTES = 25 * 1024 * 1024 // matches the backend's limit

function ManualProductPicker({ products, onPick }: { products: Product[]; onPick: (id: string) => void }) {
  return (
    <Select onValueChange={onPick}>
      <SelectTrigger className="w-64">
        <SelectValue placeholder="Choose a product…" />
      </SelectTrigger>
      <SelectContent>
        {products.map((p) => (
          <SelectItem key={p.id} value={p.id}>
            {p.name}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

export default function InspectPage() {
  const { inspectionId } = useParams()
  const [searchParams, setSearchParams] = useSearchParams()
  const { data: products, isLoading: productsLoading } = useQuery({
    queryKey: ['products'],
    queryFn: getProducts,
  })

  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [lineHint, setLineHint] = useState<ProductLine | null>(null)
  const [productOverrideId, setProductOverrideId] = useState<string | null>(null)
  const [result, setResult] = useState<InspectionResult | null>(null)
  const [selectedDefectId, setSelectedDefectId] = useState<number | null>(null)
  const [hoveredDefectId, setHoveredDefectId] = useState<number | null>(null)
  const [fileError, setFileError] = useState<string | null>(null)
  const [viewerExpanded, setViewerExpanded] = useState(false)
  // Bumped on every accepted file so the identify query key changes and a
  // new upload can never show a previous upload's (or a guessed) detection.
  const [uploadSeq, setUploadSeq] = useState(0)

  useEffect(() => {
    if (!products) return
    const requested = searchParams.get('product')
    if (!requested) return
    const match = products.find((p) => p.id === requested)
    if (match) {
      setProductOverrideId(match.id)
      setLineHint(match.line)
    }
    const next = new URLSearchParams(searchParams)
    next.delete('product')
    setSearchParams(next, { replace: true })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [products])

  // Real backend auto-detection (same match_auto the /inspect endpoint uses
  // when no product_id is given) — only runs when the user hasn't manually
  // picked a product, and refetches for every new upload via uploadSeq.
  const identifyQuery = useQuery({
    queryKey: ['identify', uploadSeq],
    queryFn: () => identifyProduct(file as File),
    enabled: !!file && !productOverrideId,
  })

  const detection = useMemo(() => {
    if (!products || products.length === 0) return null
    if (productOverrideId) {
      const p = products.find((x) => x.id === productOverrideId)
      if (p) return { product: p, confidence: 1, manual: true }
      return null
    }
    const identified = identifyQuery.data
    if (!identified?.matched || !identified.product) return null
    const p = products.find((x) => x.id === identified.product!.id)
    if (!p) return null
    return { product: p, confidence: identified.product.match_confidence ?? 0, manual: false }
  }, [products, productOverrideId, identifyQuery.data])

  const mutation = useMutation({
    mutationFn: (product: Product) => runInspection({ product, file }),
    onSuccess: (data) => setResult(data),
  })

  function acceptFile(f: File, opts?: { productId?: string }) {
    if (f.size > MAX_FILE_BYTES) {
      setFileError('That file is too large (max 25 MB). Choose a smaller photo.')
      return
    }
    if (!f.type.startsWith('image/')) {
      setFileError('That file does not look like an image.')
      return
    }
    setFileError(null)
    setFile(f)
    setPreviewUrl(URL.createObjectURL(f))
    // A new upload always gets a fresh detection: clear any override left
    // over from a previous file unless this new file comes with its own
    // (e.g. a sample card that names its product), and bump uploadSeq so
    // the identify query can't reuse a previous file's cached result.
    setProductOverrideId(opts?.productId ?? null)
    setUploadSeq((n) => n + 1)
    setResult(null)
    setSelectedDefectId(null)
  }

  async function acceptSample(sample: SampleFile) {
    const f = await sampleUrlToFile(sample.path)
    acceptFile(f, { productId: sample.productId })
  }

  function reset() {
    setFile(null)
    setPreviewUrl(null)
    setResult(null)
    setSelectedDefectId(null)
    setProductOverrideId(null)
    setViewerExpanded(false)
  }

  useEffect(() => {
    if (!inspectionId) return
    getInspection(inspectionId).then(setResult)
  }, [inspectionId])

  const defects = result?.defects ?? []
  const selectedDefect = defects.find((d) => d.id === selectedDefectId) ?? null

  useEffect(() => {
    if (!result) return
    function onKeyDown(e: KeyboardEvent) {
      if (defects.length === 0) return
      const idx = defects.findIndex((d) => d.id === selectedDefectId)
      if (e.key === 'ArrowDown') {
        e.preventDefault()
        const next = defects[Math.min(defects.length - 1, idx + 1)] ?? defects[0]
        setSelectedDefectId(next.id)
      } else if (e.key === 'ArrowUp') {
        e.preventDefault()
        const prev = defects[Math.max(0, idx - 1)] ?? defects[0]
        setSelectedDefectId(prev.id)
      } else if (e.key === 'Escape') {
        if (viewerExpanded) setViewerExpanded(false)
        else setSelectedDefectId(null)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [result, defects, selectedDefectId, viewerExpanded])

  if (productsLoading || !products) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-40 w-full" />
        <Skeleton className="h-10 w-1/2" />
      </div>
    )
  }

  return (
    <div className="flex h-full min-h-0 flex-col gap-4 overflow-x-hidden">
      {!file && (
        <>
          <div className="flex flex-col gap-4">
            {productOverrideId && (
              <div className="flex items-center justify-between rounded-[8px] border border-brand/30 bg-brand/5 px-3 py-2 text-sm">
                <span>
                  Product preselected: <strong>{products.find((p) => p.id === productOverrideId)?.name}</strong>
                </span>
                <button
                  type="button"
                  onClick={() => setProductOverrideId(null)}
                  className="text-xs text-muted hover:text-text"
                >
                  Clear
                </button>
              </div>
            )}
            <DropZone onFile={acceptFile} />
            <div className="flex items-center justify-between">
              <ProductLineChips value={lineHint} onChange={setLineHint} />
            </div>
            {fileError && (
              <p role="alert" className="rounded-[8px] border border-warn/30 bg-warn/10 p-3 text-sm text-warn">
                {fileError}
              </p>
            )}
          </div>
          <EmptyState onSample={acceptSample} />
        </>
      )}

      {inspectionId && !result && (
        <div className="space-y-2">
          <Skeleton className="h-10 w-1/2" />
          <Skeleton className="h-96 w-full" />
        </div>
      )}

      {file && !productOverrideId && identifyQuery.isLoading && (
        <div className="flex items-center gap-2 rounded-[8px] border border-border bg-surface p-4 text-sm text-muted no-print">
          <Skeleton className="h-5 w-5 rounded-full" />
          Identifying product…
        </div>
      )}

      {file && !productOverrideId && identifyQuery.isError && (
        <div className="flex flex-col gap-2 rounded-[8px] border border-warn/30 bg-warn/10 p-4 text-sm no-print">
          <p className="text-warn">Could not reach the identify endpoint. Pick a product manually to continue.</p>
          <ManualProductPicker products={products} onPick={setProductOverrideId} />
        </div>
      )}

      {file && !productOverrideId && identifyQuery.isSuccess && !identifyQuery.data.matched && (
        <div className="flex flex-col gap-2 rounded-[8px] border border-warn/30 bg-warn/10 p-4 text-sm no-print">
          <p className="text-warn">This photo didn't match any known product. Pick one manually, or try a clearer photo.</p>
          <ManualProductPicker products={products} onPick={setProductOverrideId} />
        </div>
      )}

      {file && detection && (
        <div className="flex flex-col gap-4 no-print">
          <DetectionStrip
            product={detection.product}
            products={products}
            confidence={detection.confidence}
            manual={detection.manual}
            onChangeProduct={(id) => setProductOverrideId(id)}
            onRun={() => mutation.mutate(detection.product)}
            running={mutation.isPending}
          />
          <button type="button" onClick={reset} className="self-start text-xs text-muted hover:text-text">
            ← Start over
          </button>
          {mutation.isError && (
            <p role="alert" className="rounded-[8px] border border-warn/30 bg-warn/10 p-3 text-sm text-warn">
              {mutation.error instanceof Error ? mutation.error.message : 'The inspection request failed.'}
            </p>
          )}
        </div>
      )}

      {((file && detection) || (inspectionId && result)) && (mutation.isPending || result) && (
        <div
          className={cn(
            'no-print flex-1 overflow-x-hidden',
            viewerExpanded
              ? 'flex min-h-0'
              : 'grid items-start grid-cols-1 gap-4 min-[1024px]:grid-cols-[minmax(0,1fr)_380px] min-[1440px]:grid-cols-[240px_minmax(0,1fr)_380px]',
          )}
        >
          {!viewerExpanded && (
            <div className="hidden min-h-0 min-w-0 flex-col overflow-y-auto rounded-[8px] border border-border bg-surface p-4 min-[1440px]:flex">
              <PipelineStepper
                mode={result?.product?.mode ?? detection?.product.mode ?? 'reference'}
                running={mutation.isPending}
                timings={result?.timings_ms ?? null}
                status={result?.status ?? null}
              />
            </div>
          )}

          <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-3">
            {!viewerExpanded && (
              <div className="min-[1440px]:hidden">
                <PipelineStepper
                  compact
                  mode={result?.product?.mode ?? detection?.product.mode ?? 'reference'}
                  running={mutation.isPending}
                  timings={result?.timings_ms ?? null}
                  status={result?.status ?? null}
                />
              </div>
            )}
            <div
              className={cn(
                'min-h-0 flex-1 rounded-[8px] border border-border bg-surface p-3',
                !viewerExpanded && 'min-h-[60vh]',
              )}
            >
              {result ? (
                <ImageViewer
                  images={result.images}
                  imageSize={result.image_size}
                  defects={defects}
                  mode={result.product?.mode ?? 'reference'}
                  selectedId={selectedDefectId}
                  hoveredId={hoveredDefectId}
                  onHover={setHoveredDefectId}
                  onSelect={setSelectedDefectId}
                  expanded={viewerExpanded}
                  onToggleExpand={() => setViewerExpanded((v) => !v)}
                />
              ) : (
                <div className="flex h-full items-center justify-center">
                  {previewUrl && <img src={previewUrl} alt="Uploaded preview" className="max-h-full max-w-full rounded-[8px]" />}
                </div>
              )}
            </div>
          </div>

          {!viewerExpanded && (
            <div className="flex min-w-0 flex-col gap-3">
              {result ? (
                <>
                  <VerdictBanner result={result} />
                  {result.anomaly && <AnomalyGauge anomaly={result.anomaly} />}
                  <SummaryChips summary={result.summary} />
                  <DefectList
                    defects={defects}
                    selectedId={selectedDefectId}
                    hoveredId={hoveredDefectId}
                    onHover={setHoveredDefectId}
                    onSelect={setSelectedDefectId}
                  />
                  <ExportMenu result={result} />
                </>
              ) : (
                <div className="space-y-2">
                  <Skeleton className="h-24 w-full" />
                  <Skeleton className="h-6 w-full" />
                  <Skeleton className="h-6 w-full" />
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {result && selectedDefect && (
        <DefectDetailDrawer
          defect={selectedDefect}
          inspectionId={result.id}
          crop={result.images.crops[String(selectedDefect.id)]}
          onClose={() => setSelectedDefectId(null)}
          onReview={(review) => {
            setResult({
              ...result,
              defects: result.defects.map((d) => (d.id === selectedDefect.id ? { ...d, review } : d)),
            })
          }}
        />
      )}

      {result && <PrintReport result={result} />}
    </div>
  )
}
